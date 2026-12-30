"""A learned inverse for constructive Boolean interventions.

Shared neural factors propagate target information to both ports of an
unknown gate input. Maximize jointly over hidden control assignments and
state orientation. Train a distribution over programs, allowing multiple
correct answers. No ground truth, feasibility mask, or written program
output is a network input. The exact circuit evaluator remains independent.
"""
from patch_data import (Path,sha,raw,cpu,require,np,Counter,defaultdict,pack,unpack,pair,
                argparse,lru_cache,boot,Effects,FIXED,gen,reverse_state,
                digest,resource,json)
import patch_data
import torch
import torch.nn.functional as F
from torch import nn
from safetensors.torch import save_file
from safetensors import safe_open
from collections import OrderedDict

MODES=('formal','program','witness','blind','unconditional','linear','permute','inverse')


def code():return sha(Path(__file__).read_bytes()+patch_data.code().encode())


BITS=np.arange(8,dtype=np.uint16)
LUT=((np.arange(256)[:,None]>>BITS)&1).astype(np.uint8)


def goal(v):
    a,b=pair(v)
    c,d=reverse_state((a,b))
    return (LUT[[a,c]]<<6)|(LUT[[b,d]]<<7)


def inputs(e,edit):
    """Encode observations, never the outcomes of a proposed change."""
    i=edit[:,0].astype(np.int32)
    t=edit[:,1].astype(np.int32)
    def dual(x):return LUT[x&255]|(LUT[x>>8]<<1)
    old=dual(e.before)
    shared=old[None]|(dual(e.diff)<<2)|(LUT[e.source]<<4)
    tap=e.wires[t//2]^((t&1)*255).astype(np.uint8)[:,None]
    return shared[i]|(LUT[tap]<<5)


def consequences(e,edit):
    # Labels only. Compute them using an independent simulation of
    # the switched circuit with the programming bit asserted.
    from intervention import switch,truth
    out=np.empty((len(edit),len(e.before)),np.uint16)
    for j,(hole,lit) in enumerate(edit.tolist()):
        k=pack(switch(e.program,e.sites[hole],lit))
        q=truth(k)
        require(np.array_equal(q[:len(e.before)],e.before),'changed inactive branch')
        out[j]=q[len(e.before):]
    return out


def fast_labels(e,edit):
    # Tensorized intervention rollout. Audit against consequences()
    # whenever a training schedule requests the slower simulator.
    pieces=[]
    for j in np.unique(edit[:,0]):
        x=edit[edit[:,0]==j]
        pieces.append(e.changed(j,x[:,1].tolist()))
    return np.concatenate(pieces)


class Cases:
    def __init__(self,file):
        arrays,meta,self.keys=patch_data.load(file)
        self.digest=digest(file)
        self.folds=meta['split']
        self.edits=arrays['edits']
        self.labels=arrays['labels']
        self.groups=defaultdict(list)
        self.index={}
        self.weights=np.zeros(len(self.keys),float)
        for i,fold in enumerate(self.folds):
            a,b=arrays['edits'][:,0].searchsorted([i,i+1])
            l,r=arrays['labels'][:,0].searchsorted([i,i+1])
            self.index[i]=(a,b,l,r)
            z=self.labels[l:r,1]
            if len(z):
                self.groups[fold].append(i)
                self.weights[i]=np.sqrt(len(np.unique(z)))
        self.fit_ids=self.groups[0]
        self.dist=self.weights[self.fit_ids]/self.weights[self.fit_ids].sum()
        self.cache=OrderedDict()

    def rows(self,i):
        a,b,l,r=self.index[i]
        return self.edits[a:b,1:],self.labels[l:r,1:]

    def episode(self,i):
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        edits,pairs=self.rows(i)
        e=Effects(self.keys[i])
        require((edits[1:,0]>=edits[:-1,0]).all(),'edit order')
        before=inputs(e,edits)
        after=fast_labels(e,edits)
        targets=defaultdict(list)
        for label,action in pairs.tolist():targets[label].append(action)
        record=(before,after,dict(targets))
        self.cache[i]=record
        if len(self.cache)>256:self.cache.popitem(last=False)
        return record

    def draw(self,rng,n,k):
        i=int(rng.choice(self.fit_ids,p=self.dist))
        features,values,solves=self.episode(i)
        targets=rng.choice(list(solves),n)
        indices=rng.integers(len(features),size=(n,k))
        for j,h in enumerate(targets):indices[j,0]=rng.choice(solves[h])
        return features,values,solves,targets,indices

    def audit(self,fold,n,seed=1131):
        rng=np.random.default_rng(seed)
        require(fold in (1,2),'test fold')
        ids=rng.permutation(self.groups[fold])
        candidates=[]
        for i in ids:
            _,rows=self.rows(i)
            for j,h in enumerate(rng.permutation(np.unique(rows[:,0]))):
                candidates.append((j,rng.random(),int(i),int(h)))
        return [(i,h) for _,_,i,h in sorted(candidates)[:n]]


class Inverse(nn.Module):
    def __init__(self,mode,d=48):
        super().__init__()
        require(mode in MODES,'unknown model')
        self.mode=mode
        self.spec=dict(mode=mode,d=d)
        self.node=nn.Sequential(nn.Linear(8,d),nn.SiLU(),nn.Linear(d,d),nn.SiLU(),nn.Linear(d,1))
        if mode=='linear':self.node=nn.Linear(8,1)
        x=2*torch.from_numpy(LUT.copy()).float()-1
        if mode=='blind':x[:,2:4]=0.
        if mode=='unconditional':x[:,6:]=0.
        self.register_buffer('bits',x,persistent=False)

    def forward(self):
        # All local combinations are cheap to evaluate in one call.
        # This is an MLP with shared parameters, not a learned target ID.
        return self.node(self.bits).flatten()

    def factor(self,observations):
        logits=self()
        return F.logsigmoid(logits)[observations].sum(-1)

    def rank(self,observations):
        return self.factor(observations).flatten(-2).amax(-1)


def batch(a,rng,data):
    signals,values,solves,targets,idx=data.draw(rng,a.batch,a.choices)
    aux=np.stack([goal(int(h)) for h in targets])
    obs=signals[idx][:,:,None,:,:]|aux[:,None,:,None,:]
    output=values[idx][:,:,None,:]
    mismatch=((LUT[output&255]!=(aux[:,None,:,None,:]>>6&1))|
             (LUT[output>>8]!=(aux[:,None,:,None,:]>>7)))
    valid=~mismatch.any(axis=-1)
    positive=valid.any(axis=(-2,-1))
    require(positive[:,0].all(),'missing certificate')
    known=np.array([[v in solves[t] for v in ix] for t,ix in zip(targets,idx,strict=True)])
    require(np.array_equal(known,positive),'rollout mismatch')
    return obs,positive,valid,mismatch


def train_loss(net,tensors,rng):
    x,positive,certificate,mismatch=tensors
    obs=torch.from_numpy(x.astype(np.int64))
    logits=net()
    logp=F.logsigmoid(logits)[obs].sum(-1)
    # Each action has a latent control word and one of two encodings.
    # Log mean exp is smooth even when several witnesses tie.
    latent=logp.flatten(-2)
    policy=torch.logsumexp(latent,dim=-1)
    valid=torch.from_numpy(positive)
    nll=(torch.logsumexp(policy,-1)-torch.logsumexp(policy.masked_fill(~valid,-torch.inf),-1)).mean()
    mode=net.mode
    if mode=='program':return nll
    if mode=='witness':
        legal=torch.from_numpy(certificate).flatten(-2)
        indices=latent.masked_fill(~legal,-torch.inf)
        obj=torch.logsumexp(latent[valid],-1)-torch.logsumexp(indices[valid],-1)
        return nll+.35*obj.mean()
    # Count one concrete counterexample per failed assignment. Balance
    # with rows observed at genuinely successful assignments. Correlated
    # rows of one assignment are not independent circuit examples.
    ok=x[certificate].reshape(-1)
    bad=x[~certificate]
    labels=mismatch[~certificate]
    j=(rng.random(labels.shape,dtype=np.float32)*labels).argmax(-1)
    wrong=bad[np.arange(len(j)),j]
    require(len(ok) and len(wrong),'unbalanced episode')
    if mode=='inverse':ok,wrong=wrong,ok
    if mode=='permute':
        q=rng.permutation(256)
        ok,wrong=q[ok],q[wrong]
    def counts(v):
        return torch.from_numpy(np.bincount(v,minlength=256)).float()/len(v)
    loss=(counts(ok)*F.softplus(-logits)+counts(wrong)*F.softplus(logits)).sum()
    return nll+loss


def export(net,dst,plan,quant):
    tensors={}
    for k,v in net.state_dict().items():
        if v.ndim==2 and quant:
            scale=v.abs().amax(-1,keepdim=True).clamp_min(1.e-7)/127
            tensors[k+'.step']=scale
            v=(v/scale).round().clamp(-127,127).to(torch.int8)
        tensors[k]=v
    meta=dict(engine=code(),plan=plan,net=net.spec,quant=quant)
    tmp=dst.with_suffix('.building')
    save_file(tensors,tmp,metadata={'trace':raw(meta).decode()})
    tmp.replace(dst)
    return digest(dst)


def restore(file):
    with safe_open(str(file),framework='pt',device='cpu') as reader:
        metadata=json.loads(reader.metadata()['trace'])
        require(code()==metadata['engine'],'inverse interpreter changed')
        net=Inverse(**metadata['net'])
        state={}
        expect=set()
        for k,v in net.state_dict().items():
            expect.add(k)
            t=reader.get_tensor(k)
            if metadata['quant'] and v.ndim==2:
                step=k+'.step'
                expect.add(step)
                g=reader.get_tensor(step)
                require(g.dtype==v.dtype and g.shape==(len(t),1) and (g>0).all()
                        and t.dtype==torch.int8,'quantized weights')
                t=t.float()*g
            require(t.shape==v.shape and t.dtype==v.dtype and torch.isfinite(t).all(),'bad tensor')
            state[k]=t
        require(set(reader.keys())==expect,'unknown tensor')
        net.load_state_dict(state)
        return net.eval(),metadata


"""Condition a circuit writer on a set of executable two-output operations.

A requested operation has no learned ID in the extension channel. A shared
encoder reads its entire relation in both possible state orientations. A
second head predicts, from the generated prefix, which alternate connections
will rule out each function. The exact interpreter still masks every step.
"""
from domains import *
import domains
from functools import lru_cache
from contextlib import contextmanager
from unittest.mock import patch
import math
import torch.nn as nn
import torch.nn.functional as F

METHODS=('full','no_probe','no_witness','latent','permute','plain','nearest','absent')
LEARNED=METHODS[:5]
NOISE=4819


def code():return sha(Path(__file__).read_bytes()+domains.code().encode())


def canonical(t):
    return min(t,reverse_state(t)) if t[1] else t


def copies(pair):
    if pair[1]:return pair,reverse_state(pair)
    return pair,pair


def descriptor(y,n):
    # Bits in the order of the interpreter. Include correlation of
    # emitted word and successor, Boolean spectra, and statelessness.
    a=[[1-2*((v>>i)&1) for i in range(8)] for v in (y,n)]
    c=[x*q for x,q in zip(*a)]
    w=[sum((-1)**((i&j).bit_count())*q for i,q in enumerate(vec))/4.
       for vec in (*a,c) for j in range(8)]
    return a[0]+a[1]+c+w+[int(n==0)]


def perturbed(t):
    # A fixed deterministic relabelling. No reserved vocabulary lookup.
    # It changes only the condition, never the formal obligation.
    v=int(sha(raw(['shuffle features',NOISE,*t]))[:4],16)
    n=v&255
    return v>>8,((n&15)|(n>>4))<<4|(n&15)


def stack(modes,alt):
    return np.asarray([[descriptor(*p) for p in copies(perturbed(t) if alt else t)]
                      for t in modes],np.float32)


@lru_cache(2048)
def nearest(t,old):
    dist=[min((y^q).bit_count()+(n^p).bit_count()+4*((n==0)!=(p==0))
              for q,p in copies(r) for y,n in copies(t)) for r in old]
    hits=np.array(dist)==min(dist)
    return hits.astype(np.float32)/hits.sum()


def evidence(hits,goals):
    # Never condition on how many *non-requested new* operations still
    # fit. During training that would reveal the unknown target program.
    v=gen.evidence(hits,goals)
    v[...,2]=np.bitwise_count(hits&np.uint32((1<<20)-1))
    return v


class FunctionNet(Writer):
    def __init__(self,old,mode,width=112,depth=2,aux=16):
        require(mode in METHODS and len(old)==20,'architecture')
        super().__init__(len(old),width,depth,'first')
        self.old=tuple(map(tuple,old))
        self.mode=mode
        self.hyper=dict(old=self.old,mode=mode,width=width,depth=depth,aux=aux)
        self.embed=nn.Sequential(nn.Linear(49,80),nn.SiLU(),nn.Linear(80,64))
        self.fold=nn.Sequential(nn.Linear(128,72),nn.LayerNorm(72),nn.SiLU(),nn.Linear(72,48))
        self.pool=nn.Sequential(nn.Linear(2*48+2,width),nn.SiLU(),nn.Linear(width,width))
        self.incompat=nn.Linear(48,4)
        # Multi-task signal. Factor a query for a wire/action pair and
        # a key for an operation. No token evidence in this query.
        self.prefix=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*aux))
        self.companion=nn.Linear(48,aux)
        self.action=nn.Embedding(gen.NT,2*aux)
        self.aux=aux
        self.data=None
        self.latent=None
        self.shifted=None
        for m in (self.pool[-1],self.incompat):
            nn.init.zeros_(m.bias)
            nn.init.normal_(m.weight,0,.009)

    def initialize(self,src):
        g,_=gen.load(src)
        require(g.spec==self.spec,'predecessor shape')
        old=g.state_dict()
        final=self.state_dict()
        final.update(old)
        self.load_state_dict(final)

    def attach(self,table):
        require(table[:len(self.old)]==self.old,'inference vocabulary')
        self.latent=None
        self.data=torch.from_numpy(stack(table,self.mode=='permute'))[None]
        self.shifted=torch.tensor(np.array([nearest(row,self.old) for row in table]),dtype=torch.float32)

    def summarize(self,intent):
        b=len(intent)
        q=intent[:,:-3]
        ext=q[:,len(self.old):]
        base=q[:,:len(self.old)]
        if self.mode=='nearest':
            require(self.shifted is not None,'inference only')
            base=(q@self.shifted).clamp_max(1.)
        y=self.intent(torch.cat((base,intent[:,-3:]),-1))
        if self.mode not in LEARNED:return y,None
        e=self.latent
        if e is None:
            a,both=self.embed(self.data).unbind(-2)
            e=self.fold(torch.cat(((a+both)*.5,(a-both).abs()),-1))
            if not torch.is_grad_enabled():self.latent=e
        e=e.expand(b,-1,-1)
        if self.mode=='latent':
            # Confound control. Charge the same encoder and supply only
            # counts for new operations. Preserve the old functions.
            e=F.pad(e[:,:len(self.old)],(0,0,0,e.size(1)-len(self.old)))
        core=(e[:,:len(self.old)]*q[:,:len(self.old),None]).sum(1)*.25
        add=(e[:,len(self.old):]*ext[...,None]).sum(1)
        count=ext.sum(1,keepdims=True)
        # Count normalization prevents repeated demands from acting as a
        # multiplier on the residual.
        global_info=torch.cat((core,add/count.clamp_min(1.).sqrt(),count,q.sum(1,keepdim=True)/10),1)
        return y+self.pool(global_info),e

    def witnesses(self,ids,e):
        cap=len(self.old)
        if self.mode=='nearest':
            vals=self.shifted@self.witness.weight[1:]
            return F.embedding(ids,torch.cat((self.witness.weight[:1],vals),0))
        w=self.witness(ids.masked_fill(ids>cap,0))
        if e is not None and self.mode!='no_witness':
            batch=torch.arange(len(e))[:,None,None]
            h=self.incompat(e)[batch,(ids-1).clamp_min(0)]
            w=w+h*(ids>0).unsqueeze(-1)
        return w

    def forward(self,previous,context,intent,facts,hidden=None):
        h,e=self.summarize(intent)
        ids=facts[...,0].long()
        w=self.witnesses(ids,e)
        safe=(ids==0).float().unsqueeze(-1)
        numbers=facts[...,1:].float()*.1
        p=self.projection(torch.cat((safe,numbers,w),-1).flatten(-2))
        parent=self.parents(context[:,:,1].long())
        coords=context.index_select(-1,self.index).float()/self.scale
        x=self.read(previous)+self.coordinates(torch.cat((coords,parent),-1))
        z=x+h[:,None,:]+p
        y,tail=self.core(z,hidden)
        info=(e,y,x) if self.training else None
        return self.output(y)+self.readout(p),info,tail

    def predict(self,info,tokens):
        e,y,x=info
        # Use the hidden state BEFORE the current witness. The sample
        # contains alternative wire tokens, never final output labels.
        prefix=F.pad(y[:,:-1],(0,0,1,0))+x
        a,b=self.prefix(prefix).chunk(2,dim=-1)
        s,t=self.action(tokens).chunk(2,dim=-1)
        z=a.unsqueeze(2)*s+b.unsqueeze(2)+t
        return torch.einsum('blka,bma->blkm',z,self.companion(e))/math.sqrt(self.aux)


@contextmanager
def respect():
    # Limit hit counts without affecting actual mask restrictions.
    old=gen.evidence
    def call(hits,goals):
        f=old(hits,goals)
        f[...,2]=np.bitwise_count(hits&np.uint32((1<<20)-1))
        return f
    with patch.object(gen,'evidence',call):
        yield


def export(net,file,info,quant=False):
    values={}
    for k,v in net.state_dict().items():
        if quant and v.ndim==2:
            s=v.abs().amax(1,keepdim=True).clamp_min(1.e-9)/127.
            values[k+'.unit']=s
            v=(v/s).round().clamp(-127,127).to(torch.int8)
        values[k]=v
    rec=dict(weights=gen.describe(net),architecture=net.hyper,quant=quant,info=info,
           source=code(),tokens=gen.alphabet())
    dest=file.with_suffix('.pending')
    gen.save_file(values,str(dest),metadata={'trace':raw(rec).decode()})
    dest.replace(file)
    return digest(file)


def restore_net(file):
    with gen.safe_open(str(file),framework='pt',device='cpu') as f:
        rec=json.loads(f.metadata()['trace'])
        require(rec['source']==code() and rec['tokens']==gen.alphabet(),'changed writer')
        net=FunctionNet(**rec['architecture'])
        require(rec['weights']==gen.describe(net),'changed size')
        weights={}
        want=set()
        for k,x in net.state_dict().items():
            v=f.get_tensor(k)
            want.add(k)
            if rec['quant'] and x.ndim==2:
                t=k+'.unit'
                want.add(t)
                s=f.get_tensor(t)
                require(v.dtype==torch.int8 and s.dtype==torch.float32 and s.shape==(len(v),1)
                        and (s>0).all(),'invalid int8 tensor')
                v=v.float()*s
            require(x.shape==v.shape and x.dtype==v.dtype and torch.isfinite(v).all(),'bad parameter')
            if k in ('scale','index'):require(torch.equal(v,x),'altered context')
            weights[k]=v
        require(set(f.keys())==want,'additional tensors')
        net.load_state_dict(weights)
    return net.eval(),rec

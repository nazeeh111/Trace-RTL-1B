"""Assignment policy with messages through circuits as yet unbuilt.

Every proposed correspondence of output lanes induces a set of possible
conditional data wires. Each wire aggregates its expected usage under
the current soft correspondence. Updating the correspondence updates
which latent wires are worth constructing. No target permutation,
control name or family label reaches the network.
"""
from affinity import (Puzzle,F as FEATURES,raw,Path,check,Counter,sha,
                      code as structure,np,Table,assign,lru_cache,math)
from fold import view,layout
from assembler import torch,nn,F
from package import read,store,dynamic,quantized,replace
from dataclasses import dataclass


def code():return sha(Path(__file__).read_bytes()+structure().encode())


def artificial(t,seed):
    """Hide a common operation with two random rewires and a noisy residual.

    This routine is for representation pretraining. It supplies no
    information about whether such a rewire improves any real design.
    """
    rng=np.random.default_rng(seed)
    p=int(rng.integers(t.selectors))
    lo,hi=view(t.data,p)
    with_inputs=float(rng.random())<.85
    u=np.arange(t.inputs+1,dtype=np.int32)
    v=np.arange(t.width,dtype=np.int32)
    for cols in ((u[1:] if with_inputs else u[:0]),v):
        if len(cols)<=1:continue
        if rng.integers(4)==0:cols[:]=cols[::-1]
        else:
            n=int(rng.integers(max(2,len(cols)//2),len(cols)+1))
            ix=rng.choice(len(cols),n,replace=False)
            cols[ix]=cols[np.roll(ix,1)]
    desired=(u[lo>>1]<<1)|(lo&1)
    hi2=hi.copy()
    hi2[:,v]=desired
    noise=rng.choice([0.,.02,.08,.18,.3])
    mask=rng.random(hi.shape)<noise
    hi2[mask]=hi[mask]
    data=t.data.copy()
    data[layout(t.selectors,1<<p,0)[2][:,1]]=hi2
    obs=Table(t.selectors,t.inputs,data)
    proposal=Puzzle(obs,p)
    check(np.all((hi2==hi)|(hi2==desired[:,np.argsort(v)])),'hidden assignment')
    return proposal,v.astype(np.int64)


@dataclass
class Case:
    x:object
    e:object
    c:object
    f:object
    z:object
    terms:int
    row:object
    col:object
    rn:int
    cn:int
    reverse:object
    n:int


def compress(a):
    unique,rev=np.unique(a,return_inverse=True)
    return torch.from_numpy(rev.astype(np.int64)),len(unique)


def observe(puzzle):
    x,e,c,num,reuse,size=puzzle.features()
    n=puzzle.n
    same_u,rn=compress((e//n)*size+c)
    same_v,cn=compress((e%n)*size+c)
    # Row and column conflicts cannot jointly open a term. Reuse can
    # still be predicted by any other independent output decision.
    occupied=np.maximum(1,np.bincount(e,minlength=n*n)[e])
    return Case(torch.from_numpy(x),torch.from_numpy(e),torch.from_numpy(c),
                torch.from_numpy((num/len(puzzle.left)).astype(np.float32)),
                torch.from_numpy((1./occupied).astype(np.float32)),size,same_u,same_v,rn,cn,
                torch.from_numpy((1./(1+reuse)).astype(np.float32)),n)


def sum_at(src,idx,size):return src.new_zeros(size).index_add_(0,idx,src)


def transport(logits,k=3):
    shifted=logits-logits.amax(1,keepdim=True)
    raw=shifted.clamp(min=-20.).exp()
    for _ in range(k):
        raw=raw/raw.sum(0,keepdim=True).clamp_min(1.e-8)
        raw=raw/raw.sum(1,keepdim=True).clamp_min(1.e-8)
    return raw


def messages(d,prob):
    n=d.n
    local=prob.flatten()[d.e]
    total=sum_at(local,d.c,d.terms)
    row=sum_at(local,d.row,d.rn)
    col=sum_at(local,d.col,d.cn)
    mass=(total[d.c]+local-row[d.row]-col[d.col]).clamp_min(0.)
    # Marginal expected cost, multiplicity and support across rows.
    free=1./(1.+mass)
    def agg(v):return sum_at(v,d.e,n*n).reshape(n,n)
    return torch.stack((prob,agg(d.f*free),agg(d.z*free),
                   agg(d.f*(1.-free).square()),agg(d.f*torch.log1p(mass)),
                   agg(d.z*torch.log1p(mass)),agg(d.f*mass*d.reverse),
                   agg(d.z*mass*d.reverse)),dim=-1)


def expected_terms(d,prob):
    """Expected distinct active switches under independent row choices.

    This differentiable relaxation never substitutes for pricing a hard
    assignment or measuring its completed circuit.
    """
    active=sum_at(prob.flatten()[d.e],d.row,d.rn)
    term=sum_at(d.c.to(active.dtype)*0+1,d.row,d.rn)
    # Each quotient group references exactly one switch. Gather its id
    # from the first member instead of aggregating floating-point ids.
    which=torch.zeros(d.rn,dtype=torch.long)
    if d.c.numel():
        first=torch.ones_like(d.row,dtype=torch.bool)
        # Equal groups need not be contiguous in the original order.
        order=d.row.argsort(stable=True)
        positions=d.row[order]
        first[1:]=positions[1:]!=positions[:-1]
        which=d.c[order[first]]
    check(which.numel()==d.rn and (term>0).all(),'activation groups')
    avoid=sum_at(torch.log1p(-active.clamp(max=1.-1.e-6)),which,d.terms)
    return (-torch.expm1(avoid)).sum()+d.n-prob.diagonal().sum()


class Match(nn.Module):
    def __init__(self,width=32,depth=3,mode='terms'):
        super().__init__()
        check(0<=depth<=6 and 4<=width<=96 and mode in ('terms','local','uniform'),'architecture')
        self.config=dict(width=width,depth=depth,mode=mode)
        self.mode=mode
        self.init=nn.Sequential(nn.Linear(FEATURES,width),nn.SiLU(),nn.Linear(width,width))
        self.readout=nn.Linear(width,1)
        self.messages=nn.ModuleList(nn.Linear(8,width,bias=False) for _ in range(depth))
        self.neighbor=nn.ModuleList(nn.Linear(3*width,width,bias=False) for _ in range(depth))
        self.local=nn.ModuleList(nn.Linear(width,width) for _ in range(depth))
        self.advance=nn.ModuleList(nn.Linear(width,width) for _ in range(depth))
        self.priority=nn.Sequential(nn.Linear(3*width,width),nn.SiLU(),nn.Linear(width,1))

    def forward(self,d):
        h=self.init(d.x)
        path=[]
        share=None
        for lifting,env,current,delta in zip(self.messages,self.neighbor,self.local,self.advance,strict=True):
            score=self.readout(h).squeeze(-1)
            path.append(score)
            prob=transport(score)
            row=h.amax(1)[:,None].expand_as(h)
            col=h.amax(0)[None].expand_as(h)
            hint=env(torch.cat((row,col,prob[...,None]*h),-1))
            use=0.
            if self.mode=='terms':
                use=lifting(messages(d,prob))
            elif self.mode=='uniform':
                if share is None:share=messages(d,torch.full_like(prob,1./d.n))
                use=lifting(share)
            h=h+delta(F.silu(current(h)+hint+use))
        score=self.readout(h).squeeze(-1)
        path.append(score)
        prob=transport(score)
        context=torch.cat((h.amax((0,1)),(h*prob[...,None]).sum((0,1))/d.n,h.mean((0,1))))
        priority=self.priority(context[None]).reshape(())
        return path,priority


def save(net,path,meta,int8=False):
    params={k:t.detach().cpu().contiguous() for k,t in net.state_dict().items()}
    if int8:
        for key,layer in net.named_modules():
            if isinstance(layer,nn.Linear):
                v,s=quantized(params.pop(key+'.weight'))
                params[key+'.int8']=v
                params[key+'.scale']=s
    return store(path,params,dict(kind='conditional-fold-v1',version=code(),config=net.config,
                        precision='int8' if int8 else 'float32',meta=meta))


def load(path):
    info,state=read(path)
    check(info['kind']=='conditional-fold-v1' and info['version']==code(),'checkpoint')
    net=Match(**info['config'])
    updates={}
    if info['precision']=='int8':
        for k,v in net.named_modules():
            if isinstance(v,nn.Linear):
                q=state.pop(k+'.int8')
                scale=state.pop(k+'.scale')
                check(q.dtype==torch.int8 and (scale>0).all(),'weight type')
                state[k+'.weight']=q.float()*scale[:,None]
                updates[k]=dynamic(q,scale,state.get(k+'.bias'))
    else:check(info['precision']=='float32','precision')
    net.load_state_dict(state,strict=True)
    for k,v in updates.items():replace(net,k,v)
    return net.eval(),info

"""Conditional structured prediction over three constructive decisions.

A legal program has a decoder C, a carry schedule T and a displacement
sequence R. Decoder-to-carry and carry-to-displacement interactions
give E(C,T,R) = L(T,C) + U(T,R). Use max-product for direct generation
and sum-product to sample additional programs without replacement. For
a moving word, 19*(128+78) local scores represent 189696 assignments.
No graph, cost labels or library of full circuits is used for this step.
"""
from dataclasses import astuple
from itertools import product
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from adaptive_network import (Action,LEVELS,Scale,raw_tokens,reference,CONTEXT,sha,
    require,store,read,code as context)


def code():return sha(Path(__file__).read_bytes()+context().encode())


CELLS=tuple(product(*(range(n) for n in LEVELS[:6])))
TREES=tuple((i,j,k) for i,j,k in product(range(4),repeat=3) if i==3 or not (j or k))
ROUTES=tuple((i,j,k) for i,j,k in product(range(6),range(5),range(3)) if i or not j)
BLOCKS=(CELLS,TREES,ROUTES)
CARDS=tuple(map(len,BLOCKS))
TARGETS=4
PRIORITIES=3


def encode(actions):
    fields=actions.unbind(-1)
    c=fields[0]
    for i in range(1,6):c=c*2+fields[i]
    t=torch.where(fields[6]<3,fields[6],3+fields[7]*4+fields[8])
    z=torch.where(fields[9]==0,0,1+5*(fields[9]-1)+fields[10])
    return torch.stack((c,t,3*z+fields[11]),-1)


def assemble(c,t,r):
    return Action(*CELLS[int(c)],*TREES[int(t)],*ROUTES[int(r)])


def local(rows,widths):
    # Each axis has first-order and pair features, sharing evidence
    # between assignments that differ only in a single decision.
    z=torch.tensor(rows,dtype=torch.long)
    items=[F.one_hot(v,k).float() for v,k in zip(z.T,widths,strict=True)]
    pairs=[(a[:,:,None]*b[:,None,:]).flatten(1) for i,a in enumerate(items) for b in items[i+1:]]
    x=torch.cat(items+pairs,-1)
    keep=x.max(0).values>x.min(0).values
    return x[:,keep]


def retained(sources,deadline,support):
    # Support shape [B,2,CONTEXT]. The first cost coordinate marks presence.
    mask=support[:,:,-4]
    return torch.stack(((2.-deadline)/.25,mask.sum(1)/2,sources[:,3]),1)


class Factor(nn.Module):
    """A low-rank conditional energy with auxiliary physical targets."""
    def __init__(self,source_size,width=64,rank=12,identity=False,independent=False):
        super().__init__()
        self.cfg=dict(source_size=source_size,width=width,rank=rank,identity=identity,
                      independent=independent)
        self.norm=Scale(source_size)
        self.width=width
        self.rank=rank
        self.register_buffer('c',local(CELLS,LEVELS[:6]))
        self.register_buffer('t',local(TREES,LEVELS[6:9]))
        self.register_buffer('r',local(ROUTES,LEVELS[9:]))
        self.spec=nn.Sequential(nn.Linear(source_size,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.13))
        self.past=nn.Sequential(nn.Linear(CONTEXT,width),nn.SiLU(),nn.Linear(width,width))
        self.fusion=nn.Sequential(nn.Linear(2*width+PRIORITIES,width),nn.SiLU(),nn.Dropout(.08))
        self.offset=nn.Linear(width,TARGETS)
        self.local=nn.ModuleList(nn.Linear(x.shape[-1],width) for x in (self.c,self.t,self.r))
        self.query=nn.Linear(width,TARGETS*3*width)
        self.dyad=nn.ModuleList(nn.Linear(width,rank) for _ in range(4))
        self.strength=nn.Linear(width,TARGETS*2*rank)
        self.global_q=nn.Parameter(torch.randn(TARGETS,3,width)*.35)
        self.global_s=nn.Parameter(torch.randn(TARGETS,2,rank)*.35)

    def condition(self,sources,deadline,support):
        present=support[:,:,-4:-3]
        spec=self.spec(self.norm(sources))
        if self.cfg['identity']:
            spec=torch.zeros_like(spec)
            support=torch.zeros_like(support)
            present=torch.zeros_like(present)
        reports=(self.past(support)*present).sum(1)
        loc=retained(sources,deadline,support)
        return self.fusion(torch.cat((spec,reports,loc),1))

    def tables(self,sources,deadline,support):
        n=len(sources)
        ctx=self.condition(sources,deadline,support)
        bias=self.offset(ctx)
        maps=[layer(axis) for layer,axis in zip(self.local,(self.c,self.t,self.r),strict=True)]
        queries=self.query(ctx).reshape(n,TARGETS,3,self.width)+self.global_q
        node=[(queries[:,:,i]@v.T)/math.sqrt(self.width) for i,v in enumerate(maps)]
        left=node[0][:,:,None,:]+node[1][:,:,:,None]+bias[:,:,None,None]
        right=node[2][:,:,None,:].expand(-1,-1,CARDS[1],-1)
        if not self.cfg['independent']:
            weights=self.strength(ctx).reshape(n,TARGETS,2,self.rank)+self.global_s
            def pair(a,b,j):
                u=self.dyad[2*j](a)
                v=self.dyad[2*j+1](b)
                return ((weights[:,:,j,None,:]*u)@v.T)/math.sqrt(self.rank)
            left=left+pair(maps[1],maps[0],0)
            right=right+pair(maps[1],maps[2],1)
        return left,right

    def forward(self,sources,deadline,support,indices):
        left,right=self.tables(sources,deadline,support)
        c,t,r=indices.unbind(-1)
        b=torch.arange(len(c))[:,None]
        return left.permute(0,2,3,1)[b,t,c]+right.permute(0,2,3,1)[b,t,r]


def query(site,source_vector,history,slot,adaptive=True):
    z=torch.zeros(1,2,CONTEXT)
    seen=[item for item in history if item is not None] if adaptive else []
    require(len(seen)<=2,'too many observations')
    for i,(a,area,delay) in enumerate(seen):
        score=torch.tensor([[area,delay]],dtype=torch.float32)
        z[0,i]=reference(raw_tokens([a]),score,torch.tensor([site.w],dtype=torch.float32))[0]
    reserve=(.055,.180,0.)[slot]
    if seen:reserve=.0 if any(d<=2. for _,_,d in seen) else .245
    return torch.tensor(source_vector[None]),torch.tensor([2.-reserve]),z


def partial(scores,seen,temperature):
    # Recompute only those decoder/carry rows that have exclusions.
    # For all other rows each carry state has a common route partition.
    left,right=scores
    require(left.shape[0]==right.shape[0] and 0<=temperature<=10,'invalid factors')
    greedy=temperature==0
    if not greedy:
        left=left/temperature
        right=right/temperature
    reduce=np.max if greedy else np.logaddexp.reduce
    remain=left+reduce(right,axis=1)[:,None]
    rows={}
    for c,t,r in seen:
        key=(t,c)
        if key not in rows:rows[key]=right[t].copy()
        rows[key][r]=-np.inf
    for (t,c),v in rows.items():remain[t,c]=left[t,c]+reduce(v)
    return remain,right,rows


def choose(v,random,greedy):
    z=np.max(v)
    require(np.isfinite(z),'action space exhausted')
    if greedy:return int(np.argmax(v))
    p=np.exp(v-z)
    return int(random.choice(len(v),p=p/p.sum()))


def sample(scores,used,n,seed,temperature):
    """Exactly n unseen complete assignments. No rejection loop or beam."""
    left,right=scores
    require(np.isfinite(left).all() and np.isfinite(right).all(),'invalid energy')
    seen=set(used)
    result=[]
    rng=np.random.default_rng(seed)
    for i in range(n):
        temp=temperature if i else 0.
        greedy=temp==0
        totals,route,filtered=partial(scores,seen,temp)
        point=choose(totals.reshape(-1),rng,greedy)
        t,c=divmod(point,left.shape[1])
        r=choose(filtered.get((t,c),route[t]),rng,greedy)
        key=(c,t,r)
        require(key not in seen,'duplicate assignment')
        result.append(key)
        seen.add(key)
    return result


@torch.no_grad()
def generate(models,site,source_vector,history,slot,used,seed,count=20,adaptive=True,greedy=False):
    args=query(site,source_vector,history,slot,adaptive)
    values=[m.tables(*args) for m in models]
    def energy(j):
        return torch.stack([v[j][0,0] for v in values]).mean(0).double().numpy()
    scores=(energy(0),energy(1))
    if not site.d:scores=(scores[0],scores[1][:,:1])
    visited=encode(raw_tokens(list(used))).tolist() if used else []
    seen=[tuple(x) for x in visited]
    temp=0. if greedy else (.48,.68,.92)[slot]
    proposals=sample(scores,seen,count,seed+1207*slot,temp)
    size=int(sum(x.size for x in scores))
    return [assemble(*row) for row in proposals],size


def save(path,net,meta):
    return store(path,net.state_dict(),dict(model='Factor',engine=code(),cfg=net.cfg,
        params=sum(p.numel() for p in net.parameters()),metadata=meta))


def load(path):
    header,state=read(path)
    require(header['model']=='Factor' and header['engine']==code(),'wrong factor model')
    net=Factor(**header['cfg'])
    require(all(torch.isfinite(v).all() for v in state.values()),'nonfinite factor')
    net.load_state_dict(state,strict=True)
    return net.eval(),header


def checks(seed=7403):
    # Tiny enumeration used only as an independent oracle for both
    # exclusion-aware maximum scores and partition sums.
    rng=np.random.default_rng(seed)
    require(CARDS==(128,19,78),'grammar size')
    cases=[(int(rng.integers(c)),int(rng.integers(t)),int(rng.integers(r)))
           for c,t,r in [CARDS]*256]
    original=[assemble(*v) for v in cases]
    require(all(x.normalize()==x for x in original) and
            encode(raw_tokens(original)).tolist()==[list(z) for z in cases],'codec')
    for q in range(15):
        a=rng.normal(size=(4,7))
        b=rng.normal(size=(4,3))
        scores=(a,b)
        mask=a[:,:,None]+b[:,None,:]
        ids=sample(scores,(),20,seed+q,.8)
        for j,(c,t,r) in enumerate(ids):
            ma,_,_=partial(scores,ids[:j],0.)
            su,_,_=partial(scores,ids[:j],.8)
            require(np.allclose(ma,mask.max(2)) and
                    np.allclose(su,np.logaddexp.reduce(mask/.8,axis=2)),'partition')
            if not j:require(mask[t,c,r]==mask.max(),'greedy optimum')
            mask[t,c,r]=-np.inf
        best=sample(scores,ids,10,seed,0.)
        for c,t,r in best:
            require(mask[t,c,r]==mask.max(),'top-k ordering')
            mask[t,c,r]=-np.inf
    return dict(codes=len(cases),marginals=15*20,ranked=15*10)

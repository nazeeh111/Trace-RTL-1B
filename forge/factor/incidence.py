"""Predict action regret on a set of product demands.

A candidate gate has two endpoints and a set of products that could
share it. The network sees each third signal relative to this overlap,
then passes messages between candidate gates meeting at an endpoint.
No signal, design or row identifiers are inputs.
"""
from divide import ROOT,token,bits,moves,reduce_pair
from pathlib import Path
import sys,hashlib,math
sys.path.append(str(ROOT/'recover'))
from package import read,store,quantize_model
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
KIND='product-regret-v1'

def code():
    return hashlib.sha256(Path(__file__).read_bytes()+token().encode()).hexdigest()

def describe(columns,options=None):
    """Column labels are arbitrary. Evaluate each pair in both directions."""
    if options is None:options=list(moves(columns))
    if not options:raise ValueError('needs an action')
    if len(options)*len(columns)>1500000:raise ValueError('graph limit')
    local=[];links=[];idx=[];endpoints=[]
    for i,j,p in options:
        a,b=columns[i],columns[j]
        x=a^p;y=b^p
        da,db=x.bit_count(),y.bit_count()
        common=p.bit_count()
        u=len(local)
        # The two presented orientations allow a shared, symmetric readout.
        local.extend([[common-1,da,db,da==0,db==0,da==1,db==1],
                      [common-1,db,da,db==0,da==0,db==1,da==1]])
        endpoints.extend([i,j])
        for k,z in enumerate(columns):
            if k in (i,j):continue
            core=p&z
            if not core:continue
            hit=core.bit_count()
            left=(z&x).bit_count();right=(z&y).bit_count()
            more=z.bit_count()-hit-left-right
            links.extend([[hit,left,right,more,hit==common,hit+left==1,hit+right==1],
                          [hit,right,left,more,hit==common,hit+right==1,hit+left==1]])
            idx.extend([u,u+1])
    return (np.asarray(local,np.float32),np.asarray(links,np.float32).reshape(-1,7),
            np.asarray(idx,np.int64),np.asarray(endpoints,np.int64),len(columns))

def join(parts):
    local,links,idx,ends,count=zip(*parts,strict=True)
    groups=[len(x)//2 for x in local]
    offsets=np.cumsum([0]+[len(x) for x in local])
    sites=np.cumsum([0]+list(count))
    edge=np.concatenate([x+k for k,x in zip(offsets[:-1],idx,strict=True)])
    nodes=np.concatenate([e+k for k,e in zip(sites[:-1],ends,strict=True)])
    values=[np.concatenate(local),np.concatenate(links),edge,nodes,
            np.repeat(np.arange(len(groups)),groups)]
    return (*map(torch.from_numpy,values),int(sites[-1]),len(groups))

def aggregate(x,idx,n):
    return x.new_zeros(n,x.size(1)).index_add_(0,idx,x)

class Step(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.sender=nn.Sequential(nn.Linear(2*h,h),nn.SiLU(),nn.Linear(h,h))
        self.receiver=nn.Sequential(nn.Linear(3*h,h),nn.SiLU(),nn.Linear(h,h))
    def forward(self,x,e,n):
        mirror=x.view(-1,2,x.size(1)).flip(1).reshape_as(x)
        message=self.sender(torch.cat([x,mirror],1))
        pool=aggregate(message,e,n)[e]-message
        return x+.4*self.receiver(torch.cat([x,mirror,torch.asinh(pool)],1))

class Value(nn.Module):
    def __init__(self,width=32,rounds=1,context=True):
        super().__init__()
        if not (4<=width<=144 and 0<=rounds<=5):raise ValueError('dimensions')
        self.context=context
        self.edge=nn.Linear(7,width)
        self.triple=nn.Sequential(nn.Linear(7,width),nn.SiLU(),nn.Linear(width,width))
        self.propose=nn.Sequential(nn.Linear(width*2,width),nn.SiLU())
        self.passages=nn.ModuleList(Step(width) for _ in range(rounds))
        self.head=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))
    def forward(self,local,links,ids,ends,groups,n,b,mask=False):
        left=F.silu(self.edge(torch.log1p(local)))
        around=torch.zeros_like(left)
        if self.context and not mask and len(links):
            around=torch.asinh(aggregate(self.triple(torch.log1p(links)),ids,len(left)))
        x=self.propose(torch.cat([left,around],1))
        for step in self.passages:x=step(x,ends,n)
        return self.head(x.reshape(-1,2,x.size(1)).mean(1)).squeeze(1)

class Policy:
    def __init__(self,path,int8=False,mask=False):
        info,params=read(path)
        if info.get('kind')!=KIND or info.get('features')!=code():raise ValueError('factor weights')
        self.net=Value(**info['config'])
        self.net.load_state_dict(params)
        self.net.eval()
        if int8:self.net=quantize_model(self.net)
        self.mask=mask
    @torch.inference_mode()
    def batch(self,states,actions):
        batch=[describe(x,y) for x,y in zip(states,actions,strict=True)]
        scores=self.net(*join(batch),mask=self.mask)
        if not torch.isfinite(scores).all():raise ArithmeticError('policy logits')
        return scores.split([len(m) for m in actions])
    def predict(self,state,actions):
        return self.batch([state],[actions])[0].tolist()

def score_moves(state,actions,policy):
    if policy=='greedy':return [p.bit_count()-1 for i,j,p in actions]
    if policy=='equal':
        return [p.bit_count()-1+.15*((p==state[i])+(p==state[j])) for i,j,p in actions]
    if policy=='lookahead':
        def look(a):
            item=reduce_pair(state,*a)
            return max((p.bit_count()-1 for i,j,p in moves(item)),default=0)
        return [1.1*(p.bit_count()-1)+look((i,j,p)) for i,j,p in actions]
    return policy.predict(state,actions)

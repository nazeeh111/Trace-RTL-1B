"""Learn how to apportion a single gate price across alternative users.

A gate can charge a potential parent once even when several definitions
use it. Within a graph the network passes messages between links at
opposite ends of the same gate. The exact lower-bound checker sees only
the resulting nonnegative integer allocations.
"""
from contexts import ROOT,sha,version,torch,state
from dividend import Graph,signature as engine,search,allocate,verify,UNIT
from demand import demand,decode
from extract import realize,cost
from package import read,quantize_model
from torch import nn
from pathlib import Path
import numpy as np
import math,hashlib

KIND='divided-graph-price-v1'
DIM=27

def signature():
    return sha(Path(__file__).read_bytes()+version().encode()+engine().encode())

def features(g):
    s,t=g.source,g.target
    initial,depth,live=g.actual(g.pick)
    if not g.k:return np.zeros((0,DIM),np.float32)
    first=g.evaluate(np.zeros(g.k))
    choices=np.diff(g.start)
    availability=np.bincount(s,minlength=g.n)
    r=1./choices[g.parent]
    _,_,prob=demand(g.start,g.pair,g.roots,g.price,r)
    counts=np.bincount(g.arcs[g.arcs>=0],minlength=g.k)
    best=np.full(g.k,np.inf)
    local=np.full(g.k,np.inf)
    offered=np.zeros(g.k)
    phases=np.zeros(g.k)
    gates=np.arange(g.m)
    for col in (0,1):
        keep=g.arcs[:,col]>=0
        key=g.arcs[keep,col]
        np.minimum.at(best,key,first.scores[keep])
        np.minimum.at(local,key,g.price[keep])
        np.maximum.at(offered,key,g.info[keep,3])
        np.add.at(phases,key,g.info[keep,4+col])
    chosen=g.arcs[g.pick]
    used=np.zeros(g.k)
    active=chosen[live]
    used[active[active>=0]]=1.
    ref=np.bincount(s,weights=used,minlength=g.n)
    cheapest=np.minimum.reduceat(g.price,g.start[:-1])
    own=g.price[g.pick]
    # Log transforms keep larger graphs in range. No term references
    # measured implementation labels for this compilation unit.
    values=np.stack([
        np.log1p(availability[s]),np.log1p(choices[s]),np.log1p(availability[t]),np.log1p(choices[t]),
        np.log1p(counts),counts/choices[t],g.roots[t],live[t],live[s],used,
        np.log1p(ref[t]),np.log1p(ref[s]),np.log1p(first.charge[s]),np.log1p(first.charge[t]),
        np.log1p(np.maximum(0.,best-first.charge[t])),np.log1p(first.split*first.charge[s]),
        np.log1p(cheapest[s]),np.log1p(cheapest[t]),np.log1p(local),np.log1p(own[s]),np.log1p(own[t]),
        np.log1p(offered),phases/counts,prob[t],prob[s],first.reach[t],first.reach[s]],axis=1)
    if values.shape!=(g.k,DIM) or not np.isfinite(values).all():raise ArithmeticError('feature shape')
    return values.astype(np.float32)

def batch(items):
    offset=0;x=[];s=[];t=[]
    for graph,obs in items:
        x.append(obs)
        s.append(graph.source+offset);t.append(graph.target+offset)
        offset+=graph.n
    return (torch.from_numpy(np.concatenate(x)),torch.from_numpy(np.concatenate(s)).long(),
            torch.from_numpy(np.concatenate(t)).long(),offset)

def average(z,index,n):
    h=z.new_zeros(n,z.size(-1)).index_add_(0,index,z)
    return h/torch.bincount(index,minlength=n).clamp_min(1)[:,None]

class Network(nn.Module):
    def __init__(self,width=24,mode='message'):
        super().__init__()
        if mode not in ('message','local','imitation','topology') or not 8<=width<=128:raise ValueError('configuration')
        self.mode=mode
        self.register_buffer('center',torch.zeros(DIM))
        self.register_buffer('spread',torch.ones(DIM))
        self.embed=nn.Sequential(nn.Linear(DIM,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.messages=nn.Sequential(nn.Linear(width*4,width),nn.SiLU())
        self.end=nn.Sequential(nn.Linear(width*2,width),nn.SiLU(),nn.Linear(width,1))
    def calibrate(self,x):
        self.center.copy_(x.mean(0))
        self.spread.copy_(x.std(0,unbiased=False).clamp_min(.075))
    def forward(self,x,s,t,n,ablate=False):
        norm=((x-self.center)/self.spread).clamp(-6.,6.)
        if self.mode=='topology':
            # Remove prices, realized plan, activation and dual information.
            norm=norm.clone()
            norm[:,7:21]=0.;norm[:,23:]=0.
        h=self.embed(norm)
        if self.mode=='local':
            aggregate=torch.cat((h,h,h,h),-1)
        else:
            up=average(h,t,n)
            down=average(h,s,n)
            aggregate=torch.cat((up[s],down[s],up[t],down[t]),-1)
        z=self.messages(aggregate)
        if ablate:z=torch.zeros_like(z)
        return 7.*torch.tanh(self.end(torch.cat((h,z),-1)).squeeze(-1)/7.)

def heuristic(g,x,name):
    if name=='equal':return np.zeros(g.k)
    if name=='active':return 5.*x[:,9].astype(np.float64)
    if name=='flow':return np.log(.005+x[:,23]*x[:,5])
    if name=='derivative':
        u=g.evaluate(np.zeros(g.k),.05)
        return 3.*u.gradient/(.3+np.abs(u.gradient))
    raise ValueError('unknown sharing rule')

class Policy:
    def __init__(self,path,q8=False,ablate=False):
        meta,params=read(path)
        if meta['kind']!=KIND or meta['features']!=signature():raise ValueError('allocation model')
        net=Network(**meta['config'])
        net.load_state_dict(params)
        self.net=quantize_model(net) if q8 else net.eval()
        self.ablate=ablate
    @torch.inference_mode()
    def __call__(self,g,x):
        return self.net(*batch([(g,x)]),self.ablate).numpy().astype(np.float64)

def optimize(pool,prior,price,penalty,*,policy,steps=10,evidence=False):
    """The incumbent and every rounded output are decoded independently."""
    if not prior:return {},{}
    nodes,ops,arrays=state(pool,prior,price)
    graph=Graph(arrays)
    if not graph.k:return prior,dict(links=0)
    x=features(graph)
    logits=heuristic(graph,x,policy) if isinstance(policy,str) else policy(graph,x)
    plan,point,stats=search(graph,logits,steps,penalty)
    result=decode(pool,nodes,ops,plan)
    g,bad=realize(pool,result)
    if bad:raise ArithmeticError('cycle')
    sum_price=sum(cost(pool.candidates[j][op],price) for j,op in result.items())
    if not math.isclose(sum_price+penalty*g.score()[1],stats['objective'],abs_tol=1.e-6):
        raise ArithmeticError('inconsistent extraction')
    bill=allocate(graph,point.split)
    checked=verify(graph,bill)
    if checked>sum_price*UNIT+1.e-6:raise ArithmeticError('invalid lower price')
    stats.update(links=graph.k,variables=graph.n,actions=graph.m,integer_bound=checked,units=UNIT,
                 cost=sum_price,changed=sum(prior.get(k)!=v for k,v in result.items()),
                 allocation=hashlib.sha256(np.array(bill,'<i8').tobytes()).hexdigest())
    if evidence:stats['bills']=bill
    return result,stats

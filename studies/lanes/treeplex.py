"""Exact dynamic program over trees and mode-dependent edge polarities.

The objective adds local formula prices from the two-wire catalogue,
without charging global scalar functions. Exactness is limited to a
fixed completion, the admissible binary trees, the chosen row grouping
and this additive objective. This tool can give dense continuation
targets for learning, including costs at suboptimal decisions.
"""
from seams import (Instance,polarity,variants,Counter,sha,raw,Path,library,program,
                   require,time,code as pivots,variable)
from symbols import validate,parts
from factorize import literal_cost
import numpy as np


def code():return sha(Path(__file__).read_bytes()+pivots().encode())


def batch_cost(demand,a,b,u,lib):
    """rows x at most 3 phase dimensions, small unsigned integer tables."""
    shape=(len(u),len(a),len(b))
    signatures=np.zeros(shape,dtype=np.uint16)
    variations=variants(0)
    for i,t in enumerate(demand):
        if t is None:continue
        grid=((a>>i&1)[None,:,None]+(b>>i&1)[None,None,:]*2+(u>>i&1)[:,None,None]*4)
        table=np.asarray([1<<v for v in variations[t]],dtype=np.uint16)
        signatures|=table[grid]
    return np.frombuffer(lib.cost,dtype=np.uint8)[signatures]


class Search:
    def __init__(self,c,rule='exact',lib=None,budget=1500000):
        self.c=c
        self.lib=lib or library()
        self.rule=rule
        self.budget=budget
        self.full=rule in ('exact','myopic','greedy')
        require(rule in ('exact','neutral','myopic','greedy','left'),'unknown tree search')
        require(c.eligible and c.root.bit_count()>=2,'no binary decomposition')
        if self.full:require(c.count<=32 and all(v.bit_count()<=15 for u,v in c.active.items()
                           if u!=c.root and u.bit_count()>1),'polarity budget')
        self.domains={u:np.asarray(c.orientations(u) if self.full else [0],dtype=np.uint32)
                      for u in c.outputs}
        self.count=0
        self.cost={}
        self.depth={}
        self.policy={}
        self.choices={}
        self.branches={}

    def cuts(self,u):
        items=self.c.splits[u]
        return items if self.rule!='left' else items[:1]

    def step(self,u,save=False):
        z=self.domains[u]
        if u not in self.c.splits:
            self.cost[u]=np.zeros(len(z),dtype=np.int16)
            self.depth[u]=np.zeros(len(z),dtype=np.int16)
            return
        cost=np.full(len(z),10000,dtype=np.int16)
        depth=np.full(len(z),1000,dtype=np.int16)
        rank=np.full(len(z),1000000,dtype=np.int32)
        key=np.zeros((len(z),4),dtype=np.int64)
        for a,b in self.cuts(u):
            x,y=self.domains[a],self.domains[b]
            self.count+=len(x)*len(y)*len(z)
            require(self.count<=self.budget,'polarity budget')
            prices=batch_cost(self.c.terms[a,b],x,y,z,self.lib)
            tail=self.cost[a][:,None]+self.cost[b][None,:]
            result=prices+tail
            arrival=np.maximum(self.depth[a][:,None],self.depth[b][None,:])+1
            if save:self.branches[a,b]=(prices,tail,result)
            if self.rule=='myopic':score=prices.astype(np.int32)*64+arrival
            elif self.rule=='greedy':
                # Divide the immediate bill by the number of active inputs.
                score=prices.astype(np.int32)*64+abs(a.bit_count()-b.bit_count())
            else:score=result.astype(np.int32)*64+arrival
            arg=score.reshape(len(z),-1).argmin(1)
            xx,yy=arg//len(y),arg%len(y)
            I=np.arange(len(z))
            best=score[I,xx,yy]
            changed=best<rank
            rank[changed]=best[changed]
            cost[changed]=result[I,xx,yy][changed]
            depth[changed]=arrival[xx,yy][changed]
            key[changed,0]=a
            key[changed,1]=b
            key[changed,2]=x[xx[changed]]
            key[changed,3]=y[yy[changed]]
        require(all(rank<1000000),'unreachable decision')
        self.cost[u],self.depth[u],self.choices[u]=cost,depth,key
        for state,choice in zip(z.tolist(),key.tolist(),strict=True):self.policy[u,state]=tuple(choice)

    def solve(self,save=False):
        start=time.process_time()
        for u in sorted(self.domains):self.step(u,save)
        return self.result(start)

    def result(self,start):
        u=self.c.root
        trace=self.c.trace(self.policy,self.lib)
        total=sum(row['bill'] for row in trace)
        require(total==self.cost[u][0],'bill mismatch')
        return dict(trace=trace,cost=total,depth=int(self.depth[u][0]),trials=self.count,
                    decisions=len(self.policy),cpu=time.process_time()-start,method=self.rule)


def analyze(c,rule='exact',lib=None,budget=1500000):
    lib=lib or library()
    if c.root.bit_count()<2:
        expr=c.materialize({},lib)
        return expr,dict(trace=[],cost=literal_cost(expr),depth=0,trials=0,decisions=0,cpu=0.,method=rule)
    search=Search(c,rule,lib,budget=budget)
    info=search.solve()
    expr=c.materialize(program(info['trace']),lib)
    return expr,info

"""Distribute gate prices among consumers of a proved acyclic choice graph.

The dual objective is a lower bound on the *discrete additive price*
over this restricted choice graph. It is not a lower bound on mapped
area. The integer checker is independent of differentiation and training.
"""
from pathlib import Path
from functools import lru_cache
from collections import namedtuple
import ctypes as ct
import numpy as np
import math,hashlib

Point=namedtuple('Point','bound split gradient scores charge reach pick')
UNIT=1_000_000

def signature():
    p=Path(__file__)
    return hashlib.sha256(p.read_bytes()+p.with_suffix('.cpp').read_bytes()).hexdigest()

@lru_cache(None)
def native():
    lib=ct.CDLL(str(Path(__file__).with_name('libdividend.so')))
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    lib.share_bound.argtypes=[ct.c_int]*3+[i]*4+[d]*2+[ct.c_double]+[d]*6+[i]
    lib.share_bound.restype=ct.c_int
    return lib

class Graph:
    def __init__(self,items):
        start,pair,roots,price,pick,info=items
        n,m=len(roots),len(price)
        if not 0<n<=80000 or not n<=m<=4000000:raise ValueError('graph size')
        for array,shape in zip((start,pair,roots,pick),((n+1,),(m,2),(n,),(n,)),strict=True):
            if array.dtype!=np.int32 or array.shape!=shape or not array.flags.c_contiguous:
                raise ValueError('index layout')
        if (info.shape!=(m,7) or price.dtype!=np.float64 or price.shape!=(m,) or
                not (np.isfinite(info).all() and np.isfinite(price).all() and (price>0).all())):
            raise ValueError('nonpositive price')
        if (start[0] or start[-1]!=m or (np.diff(start)<=0).any() or not ((roots==0)|(roots==1)).all()
                or not roots.any() or not ((pick>=start[:-1])&(pick<start[1:])).all()):
            raise ValueError('definition')
        parent=np.repeat(np.arange(n,dtype=np.int32),np.diff(start))
        if (pair<-1).any() or (pair>=parent[:,None]).any() or ((pair[:,0]==pair[:,1])&(pair[:,0]>=0)).any():
            raise ValueError('acyclic binary graph required')
        self.start,self.pair,self.roots,self.price,self.pick,self.info=items
        self.n,self.m,self.parent=n,m,parent
        # All alternatives of a consumer using this child share a single
        # invoice. A root is already paid for. Never bill it a second time.
        uses=(pair>=0)&(roots[pair]==0)
        self.arcs=np.full((m,2),-1,np.int32)
        keys=(pair.astype(np.int64)*n+parent[:,None])[uses]
        ids,edge=np.unique(keys,return_inverse=True)
        self.arcs[uses]=edge
        self.source=(ids//n).astype(np.int32)
        self.target=(ids%n).astype(np.int32)
        self.k=len(ids)
    def evaluate(self,logits,tau=0.):
        q=np.ascontiguousarray(logits,dtype=np.float64)
        n,m,k=self.n,self.m,self.k
        if q.shape!=(k,):raise ValueError('score length')
        out,pi,grad,scores,val,reach=(np.empty(size) for size in (1,k,k,m,n,n))
        choice=np.empty(n,np.int32)
        err=native().share_bound(n,m,k,self.start,self.roots,self.source,self.arcs,self.price,q,tau,
                           out,pi,grad,scores,val,reach,choice)
        if err or not np.isfinite(grad).all():raise ArithmeticError('bound evaluation '+str(err))
        return Point(float(out[0]),pi,grad,scores,val,reach,choice)

    def actual(self,pick):
        if (pick.shape!=(self.n,) or not ((pick>=self.start[:-1])&(pick<self.start[1:])).all()):
            raise ValueError('invalid selection')
        live=self.roots.tolist()
        height=[0]*(self.n+1)
        gates=self.pair[pick].tolist()
        for i in range(self.n-1,-1,-1):
            if live[i]:
                a,b=gates[i]
                if a>=0:live[a]=1
                if b>=0:live[b]=1
        for i,(a,b) in enumerate(gates):
            if live[i]:height[i]=1+max(height[a],height[b])
        mask=np.array(live,bool)
        return float(self.price[pick[mask]].sum()),max(height),mask

def fixed(value):
    # Exact floor of the binary64 input in micro-units.
    a,b=float(value).as_integer_ratio()
    return a*UNIT//b

def allocate(g,pi):
    """Round to integer invoices and conservatively repair any oversubscription."""
    if pi.shape!=(g.k,) or not np.isfinite(pi).all() or pi.min(initial=0)<0:raise ValueError('split')
    bill=[0]*g.k
    first=np.searchsorted(g.source,np.arange(g.n+1))
    for i in range(g.n):
        def quote(e):
            amount=fixed(g.price[e])
            for j in g.arcs[e]:
                if j>=0:amount+=bill[j]
            return amount
        floor=min(quote(e) for e in range(g.start[i],g.start[i+1]))
        left=floor
        for j in range(first[i],first[i+1]):
            a,b=float(pi[j]).as_integer_ratio()
            bill[j]=min(left,(floor*a)//b)
            left-=bill[j]
    return bill

def verify(g,bill):
    """Use only integer arithmetic on each definition and the proposed bills."""
    if len(bill)!=g.k or any(type(b)!=int or b<0 for b in bill):raise ValueError('invalid invoice')
    charges=[{} for _ in range(g.n)]
    distributed=[0]*g.n
    for src,dst,value in zip(g.source,g.target,bill,strict=True):
        if src<0 or not src<dst<g.n or g.roots[src] or src in charges[dst]:
            raise ValueError('bad link')
        charges[dst][src]=value
        distributed[src]+=value
    total=0
    for parent in range(g.n):
        used=set()
        candidates=[]
        for e in range(g.start[parent],g.start[parent+1]):
            cost=fixed(g.price[e])
            for child in g.pair[e]:
                if child>=0 and not g.roots[child]:
                    if child not in charges[parent]:raise ValueError('missing link')
                    cost+=charges[parent][child]
                    used.add(child)
            candidates.append(cost)
        if used!=set(charges[parent]):raise ValueError('extraneous link')
        cheapest=min(candidates)
        if distributed[parent]>cheapest:raise ArithmeticError('overcharge')
        if g.roots[parent]:total+=cheapest
    return total

def search(g,logits,steps=12,penalty=.14,*,lr=.36,base=True):
    """Projected dual ascent in log allocation weights with hard rounding."""
    if not 0<=steps<=128 or penalty<0:raise ValueError('search controls')
    x=np.asarray(logits,np.float64).copy()
    best,low,point,index,plan=math.inf,-1.,None,None,None
    prior,levels,_=g.actual(g.pick)
    start=prior+levels*penalty
    if base:best,index,plan=start,-1,g.pick
    first=None
    a=b=0.
    for i in range(steps+1):
        q=g.evaluate(x)
        area,height,_=g.actual(q.pick)
        value=area+penalty*height
        if i==0:first=(q.bound,area,height)
        if q.bound>low:low,point=q.bound,q
        if value<best:best,index,plan=value,i,q.pick
        if i==steps:break
        a=.79*a+.21*q.gradient
        b=.96*b+.04*q.gradient*q.gradient
        x+=lr*(1.-.85*i/steps)*a/(np.sqrt(b)+1.e-7)
        x=x.clip(-18.,18.)
    if low>best+1.e-7 or low>prior+1.e-7:raise ArithmeticError('invalid relaxation')
    return plan,point,dict(bound=low,initial=prior,initial_depth=levels,first_bound=first[0],
                 first_price=first[1],first_depth=first[2],start=start,objective=best,selected=index,steps=steps)

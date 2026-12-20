"""Optimize learned charges under multi-output sharing in a signed choice DAG."""
from extract import available,cost,realize
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
from heapq import heappush,heappop
import numpy as np
import ctypes as ct
import math

@lru_cache(None)
def native():
    lib=ct.CDLL(str(Path(__file__).with_name('libdemand.so')))
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    header=[ct.c_int,ct.c_int,i,i,i,d]
    lib.demand.argtypes=header+[d,d,d,d]
    lib.relax.argtypes=header+[i,ct.c_int,ct.c_double,ct.c_double,i,d]
    lib.relax.restype=lib.demand.restype=ct.c_int
    return lib

def demand(start,children,roots,price,q):
    """Value and gradient. Use only on valid topological input arrays."""
    n,m=len(roots),len(price)
    if (start.shape!=(n+1,) or children.shape!=(m,2) or roots.shape!=(n,)
        or price.shape!=(m,) or q.shape!=(m,)):raise ValueError('dimensions')
    out=np.empty(1);grad=np.empty(m);prob=np.empty(n)
    status=native().demand(n,m,start,children,roots,price,q,out,grad,prob)
    if status or not np.isfinite(grad).all():raise ArithmeticError('soft demand '+str(status))
    return out[0],grad,prob

def linearize(pool,nodes,fixed):
    """Shortest derivation height with anchored decisions for active nodes.

    Process a class once a complete derivation is available. Every
    retained candidate then consumes only lower-ranked functions.
    """
    costs={j:0 for j in range(pool.n+1)}
    todo=defaultdict(list)
    number=defaultdict(int)
    prompt=[]
    for j in nodes:
        for op in ([fixed[j]] if j in fixed else pool.candidates[j]):
            key=(j,op)
            for v in (op[0]>>1,op[1]>>1):
                if v>pool.n:
                    number[key]+=1
                    todo[v].append(key)
            if not number[key]:heappush(prompt,(1,j))
    while prompt:
        d,j=heappop(prompt)
        if j in costs:continue
        costs[j]=d
        for key in todo[j]:
            k,(a,b,_)=key
            number[key]-=1
            if not number[key]:heappush(prompt,(1+max(costs[a>>1],costs[b>>1]),k))
    if len(costs)!=pool.n+1+len(nodes):raise ArithmeticError('unreachable class')
    return sorted(nodes,key=lambda j:(costs[j],j))

def pack(pool,prior,price,anchor=True):
    nodes=linearize(pool,available(pool),prior if anchor else {})
    # Negative children are primary inputs. There is no cell demand for them.
    pos={i:j for j,i in enumerate(nodes)}
    roots={v>>1 for v in pool.out}
    operations=[];start=[0];children=[];charges=[];initial=[]
    for i,k in enumerate(nodes):
        preferred=None
        for op,obs in sorted(pool.candidates[k].items()):
            a,b,_=op
            x=pos.get(a>>1,-1);y=pos.get(b>>1,-1)
            if x>=i or y>=i:continue
            if op==prior.get(k):preferred=len(operations)
            operations.append(op)
            children.append((x,y))
            charges.append(cost(obs,price))
        if len(operations)<=start[-1]:raise ArithmeticError('no legal derivation')
        if preferred is None:
            if anchor and k in prior:raise ArithmeticError('anchor dropped')
            preferred=min(range(start[-1],len(operations)),key=charges.__getitem__)
        initial.append(preferred)
        start.append(len(operations))
    arrays=(np.array(start,np.int32),np.array(children,np.int32),
            np.array([v in roots for v in nodes],np.int32),np.array(charges,np.float64),
            np.array(initial,np.int32))
    return nodes,operations,arrays

def decode(pool,nodes,ops,indices):
    options={v:ops[int(i)] for v,i in zip(nodes,indices,strict=True)}
    current={};work=[j>>1 for j in pool.out]
    while work:
        j=work.pop()
        if j<=pool.n or j in current:continue
        a,b,p=current[j]=options[j]
        work.extend([a>>1,b>>1])
    return current

def optimize(pool,prior,price,penalty,*,steps=36,bias=1.6,anchor=True):
    if not prior:return {},{}
    if not (2<=steps<=128 and 0<=penalty<=10 and 0<=bias<=10):raise ValueError('relaxation budget')
    nodes,ops,arrays=pack(pool,prior,price,anchor)
    n,m=len(nodes),len(ops)
    values=np.zeros(6)
    pick=np.empty(n,dtype=np.int32)
    status=native().relax(n,m,*arrays,steps,bias,penalty,pick,values)
    if status or not np.isfinite(values).all():raise ArithmeticError('demand optimizer '+str(status))
    offsets=arrays[0]
    if not ((pick>=offsets[:-1])&(pick<offsets[1:])).all():raise ArithmeticError('invalid extraction')
    if values[-1]>values[0]+1.e-7:raise ArithmeticError('higher proxy cost')
    after=decode(pool,nodes,ops,pick)
    g,bad=realize(pool,after)
    if bad:raise ArithmeticError('relaxation cycle')
    charges=sum(cost(pool.candidates[j][op],price) for j,op in after.items())
    if not math.isclose(charges+g.score()[1]*penalty,values[-1],abs_tol=1.e-6):
        raise ArithmeticError('cost disagreement')
    fields=('initial','initial_depth','step','soft_start','soft_end','final')
    report={k:round(float(v),6) for k,v in zip(fields,values,strict=True)}
    report.update(nodes=n,edges=m,changed=sum(prior.get(k)!=op for k,op in after.items()),bias=bias,anchor=anchor)
    return after,report

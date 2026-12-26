"""Exhaustive synthesis by enumerating the last use of each signal.

The root has independent inputs in truth-table order. Every other state
consists of the current relation and live definitions. Replacing columns
requires a nonempty joint intersection for each class of rows. The solver
returns -1 for a proved miss within the requested gate bound, and -3 for
a transition cap hit. An unfinished horizon provides no action targets.
"""
from cell_labels import (HERE,Problem,axes,parts,actions,prices,check,sha,step,signal,
                         independent,price)
from specification import Solution
from phase import map_all,replay,code as price_code
from functools import lru_cache
from pathlib import Path
import ctypes as C
import numpy as np


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'lifetime.cpp').read_bytes()+price_code().encode())


@lru_cache(None)
def native():
    api=C.CDLL(str(HERE/'_lifetime.so'))
    d=lambda typ:np.ctypeslib.ndpointer(dtype=typ,flags='C_CONTIGUOUS')
    api.lifetimes.argtypes=[C.c_int,C.c_int,C.c_int,C.c_uint64,d(np.uint8),d(np.int32),
                           d(np.int32),d(np.uint8),d(np.uint8),d(np.uint64)]
    api.lifetimes.restype=C.c_int
    return api


def truth_rows(batch,n):
    m,v=axes(n)
    check(all(isinstance(p,Problem) and p.inputs==v and p.mask==m for p in batch),'independent ordered inputs only')
    per=((1<<n)+7)//8
    raw=b''.join(q.to_bytes(per,'little') for p in batch for q in p.allowed)
    mask=np.unpackbits(np.frombuffer(raw,dtype=np.uint8).reshape(len(batch),4,per),axis=2,
                       bitorder='little')[:,:,:1<<n]
    return np.ascontiguousarray(mask[:,0]+2*mask[:,1]+4*mask[:,2]+8*mask[:,3])


def solve(batch,limit=5,cap=3000000):
    b=len(batch)
    check(1<=b<=1024 and type(limit) is int and 0<=limit<=7 and
          type(cap) is int and 0<cap<2**48,'search bounds')
    n=len(batch[0].inputs)
    check(2<=n<=8,'width')
    src=truth_rows(batch,n)
    check(src.shape==(b,1<<n),'input dimensions')
    state=np.empty((b,27),np.int32)
    stats=np.empty((b,6),np.uint64)
    xors=np.empty((b,n*(n-1)*5//2),np.uint8)
    cost=np.empty_like(xors)
    lib=prices()
    check(lib.shape==(7,) and native().lifetimes(b,n,limit,cap,src,lib,state,xors,cost,stats)==1,'solver failure')
    d=state[:,0]
    check(np.array_equal(xors==255,cost==255),'cost mask')
    check(np.array_equal(cost.min(1)<255,d>=1),'empty solution')
    check(np.array_equal(state[d>=1,24],cost[d>=1].min(1)),'best cost')
    check(np.array_equal(stats[:,0]>cap,d==-3),'transition budget')
    witnesses=[]
    solved=[]
    choices=list(actions(n))
    for i,(p,row) in enumerate(zip(batch,state.tolist(),strict=True)):
        length=row[0]
        check(length in (-3,-1,*range(limit+1)),'status')
        if length<0:
            witnesses.append(None)
            continue
        gates=tuple(tuple(row[j:j+3]) for j in range(1,1+3*length,3))
        w=Solution(gates,tuple(row[22:24])).verify(p)
        check(w.prune(n)==w,'dead gates')
        check(sum(k==4 for _,_,k in gates)==row[25],'wrong parity total')
        for q in gates:
            if q[1]<n:check(cost[i,choices.index(q)]==row[24],'inconsistent price')
        witnesses.append(w)
        solved.append((i,w))
    if solved:
        assigned=map_all([(n,w) for i,w in solved])
        for (i,w),mapping in zip(solved,assigned,strict=True):
            check(replay(batch[i],w,mapping)==state[i,24],'unrealizable price')
    return d.copy(),xors,cost,witnesses,stats,state[:,26].copy()

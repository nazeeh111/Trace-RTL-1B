"""First-action supervision by exact bounded two-output synthesis.

A -2 result means this relation is outside the non-degenerate domain.
-1 certifies no solution within this horizon. Only positive distances
carry action labels. A price is conditioned on shortest gate count.
"""
from cell_labels import (HERE,FORGE,check,sha,price,prices,independent,version as cost_version,
                         axes,actions,step,Problem,parts)
from specification import Solution
from functools import lru_cache
from pathlib import Path
import ctypes as C
import json
import numpy as np
import random
import time


def version():
    return sha(Path(__file__).read_bytes().split(b"\n# Independent test fixtures")[0]+(HERE/'twin.cpp').read_bytes()+cost_version().encode())


@lru_cache(None)
def native():
    api=C.CDLL(str(HERE/'_twin.so'))
    api.solve_twins.argtypes=[C.c_int]*4+[C.c_void_p]*5
    api.solve_twins.restype=C.c_int
    return api


def eligible(p):
    m=p.mask
    a,b,c,d=p.allowed
    if a|d==m or b|c==m:return False
    for lo,hi in ((a|c,b|d),(a|b,c|d)):
        for x in (0,*p.inputs):
            if (lo&x)|(hi&(m^x))==m or (hi&x)|(lo&(m^x))==m:return False
    return True


def solve(batch,limit=4):
    b=len(batch)
    check(1<=b<=1024 and limit in (2,3,4),'batch size or horizon')
    n=len(batch[0].inputs)
    words=max((p.mask.bit_length()+63)//64 for p in batch)
    check(2<=n<=8 and 1<=words<=4 and all(len(p.inputs)==n for p in batch),'truth table bounds')
    raw=b''.join(int(v).to_bytes(words*8,'little') for p in batch for v in (*p.allowed,*p.inputs))
    src=np.frombuffer(raw,dtype='<u8').astype(np.uint64,copy=False)
    info=np.empty((b,17),np.int32)
    xor=np.empty((b,n*(n-1)*5//2),np.uint8)
    cost=np.empty_like(xor)
    lib=prices()
    pointers=[a.ctypes.data for a in (src,lib,info,xor,cost)]
    check(native().solve_twins(b,n,words,limit,*pointers)==1,'twin synthesis failed')
    check(np.array_equal(xor==255,cost==255),'cell cost mask')
    check(np.array_equal(cost.min(1),info[:,15]),'cell witness')
    check(np.array_equal(info[:,0]>=2,info[:,15]<255),'unsolved mask')
    witnesses=[]
    for p,row in zip(batch,info.tolist(),strict=True):
        d=row[0]
        check(d in (-2,-1,*range(2,limit+1)) and eligible(p)==(d!=-2),'domain')
        a=None
        if d>=2:
            ops=tuple(tuple(row[j:j+3]) for j in range(1,1+3*d,3))
            a=Solution(ops,tuple(row[13:15])).verify(p)
            check(a.prune(n)==a,'redundant gates')
        witnesses.append(a)
    return info[:,0].copy(),xor,cost,witnesses


# Independent test fixtures
def brute_exact(p):
    """Enumerate all legal instruction orders, restricting only by
    the number of missing exact truth tables and remaining slots."""
    check(p.exact(),'exact outputs required')
    a,b,c,d=p.allowed
    u,v=b|d,c|d
    m=p.mask
    result=[]
    def search(x,ops):
        missing=(u not in x and m^u not in x)+(v not in x and m^v not in x)
        if len(ops)+missing>4:return 255
        if len(ops)==4:
            roots=tuple(2*x.index(t) if t in x else 2*x.index(m^t)+1 for t in (u,v))
            return independent(len(p.inputs),ops,roots)
        value=255
        for i,j,k in actions(len(x)):
            z=step(i,j,k,x,m)
            if z in (0,m) or z in x or m^z in x:continue
            value=min(value,search((*x,z),(*ops,(i,j,k))))
        return value
    for q in actions(len(p.inputs)):
        z=step(*q,p.inputs,m)
        result.append(search((*p.inputs,z),(q,)))
    return np.array(result,dtype=np.uint8)


def oracle(p):
    """Exhaust a different solver on every state after one legal gate."""
    from completions import optimal
    x=p.inputs
    child=[]
    lookup=[]
    count=len(x)*(len(x)-1)*5//2
    expected=np.full(count,255,np.uint8)
    for slot,(i,j,k) in enumerate(actions(len(x))):
        z=step(i,j,k,x,p.mask)
        if z in (0,p.mask) or z in x or (z^p.mask) in x:continue
        child.append(((*x,z),p))
        lookup.append((slot,int(k==4)))
    if child:
        d,y=optimal(child,3)
        for (slot,charge),t,labels in zip(lookup,d,y,strict=True):
            check(t in (-1,3),'shorter program')
            if t==3:expected[slot]=int(labels.min())+charge
    return expected


def example(n,d,seed,soft=False,words=None):
    r=random.Random(seed)
    m,v=axes(n)
    if words:
        mask=(1<<(64*words))-1
        v=tuple((x*(mask//m)) if mask%m==0 else x for x in v)
        m=mask
    x=list(v)
    for t in range(d):
        choices=[]
        for i,j,k in actions(len(x)):
            z=step(i,j,k,x,m)
            if z not in x and (z^m) not in x and z not in (0,m):choices.append(z)
        if not choices:break
        x.append(r.choice(choices))
    outputs=[y^(m*r.randrange(2)) for y in x[-2:]]
    rows=parts(*outputs,m)
    if soft:rows=tuple(y|(r.getrandbits(m.bit_length())&r.getrandbits(m.bit_length())&m) for y in rows)
    return Problem(v,rows,m)


def test():
    start=time.process_time()
    ncheck=0
    deep=0
    outside=0
    brute=0
    false=0
    for n,count in ((3,144),(4,56),(5,18),(6,5),(7,3),(8,2)):
        batch=[example(n,2+i%5,89121+i,i%3==0) for i in range(count)]
        m,x=axes(n)
        batch+=[Problem(x,parts(0,x[0]^x[1],m),m),Problem(x,(m,0,0,m),m)]
        if n>=5:
            lo=x[0]^x[1]
            hi=x[2]&x[3]
            for a,b in ((lo^hi,hi&~x[4]),(lo&hi,hi^x[4]),(lo|hi,x[4]&lo)):
                batch.append(Problem(x,parts(a,b,m),m))
        if n==3:
            batch+=[example(n,4,565+k,True,k) for k in (1,2,3,4)]
            batch+=[Problem((x[0],x[0],x[1]),parts(x[0]^x[1],x[0]&x[1],m),m)]
        d,xor,c,w=solve(batch)
        old,y,price3=price([(p.inputs,p) for p in batch],3)
        for i,(p,a) in enumerate(zip(batch,w,strict=True)):
            if d[i]==-2:
                outside+=1
                continue
            if a is not None:
                check(independent(n,a.gates,a.roots)==c[i].min(),'wrong cost of returned program')
            if old[i]>=2:
                check(old[i]==d[i] and np.array_equal(y[i],xor[i]) and np.array_equal(price3[i],c[i]),'short labels')
            else:
                check(old[i]==-1 and d[i] in (-1,4),'wrong distance')
                if n<7 or i<2:
                    check(np.array_equal(oracle(p),xor[i]),'four-step Bellman targets')
                    deep+=int(d[i]==4)
                    false+=int(d[i]==-1)
                if n==3 and brute<2 and d[i]==4 and p.exact():
                    check(np.array_equal(brute_exact(p),c[i]),'enumerated four-gate pricing')
                    brute+=1
            ncheck+=1
    check(brute>=2 and deep>=10 and false and outside,('missing test support',brute,deep,false,outside))
    print(json.dumps(dict(checked=ncheck,deep=deep,no_solution=false,outside=outside,brute=brute,
                          cpu_seconds=time.process_time()-start)))


if __name__=='__main__':test()

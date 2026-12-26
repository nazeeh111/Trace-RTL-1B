"""Count the supports unlocked by every first gate of a relation.

For subset S of the live columns, form the fibers of assignments with
the same restriction to S. Add one candidate column. Each new fiber
must have a nonempty intersection of allowable values. Count how many
previously insufficient S of each cardinality now suffice. Use separate
counts for the joint output, low bit, high bit and parity projections.
"""
from cell_labels import HERE,FORGE,check,sha,actions,step,Problem
from pathlib import Path
from functools import lru_cache
import numpy as np
import ctypes as C
import math
import time
import json
import random


def version():
    return sha(b''.join((HERE/file).read_bytes() for file in ('fibers.py','fibers.cpp')))


@lru_cache(None)
def native():
    lib=C.CDLL(str(HERE/'_fibers.so'))
    lib.spectra.argtypes=[C.c_int]*3+[C.c_void_p]*3
    lib.spectra.restype=C.c_int
    return lib


def spectra(batch):
    b=len(batch)
    n=len(batch[0][0])
    slots=n*(n-1)*5//2
    words=(max(p.mask.bit_length() for x,p in batch)+63)//64
    check(1<=b<=512 and 2<=n<=12 and 1<=words<=4,'support dimensions')
    check(all(len(x)==n and all(0<=v<=p.mask and not v&~p.mask for v in x) for x,p in batch),'bad columns')
    raw=b''.join(int(v).to_bytes(words*8,'little') for x,p in batch for v in (*p.allowed,*x))
    inputs=np.frombuffer(raw,'<u8').astype(np.uint64,copy=False).reshape(b,(n+4)*words)
    counts=np.zeros((b,4,n+1,slots+1),np.uint16)
    sign=np.zeros((b,3,2,slots),np.uint16)
    ok=native().spectra(b,n,words,inputs.ctypes.data,counts.ctypes.data,sign.ctypes.data)
    check(ok==1,'inconsistent fibers')
    return counts,sign


@lru_cache(None)
def table(n):
    ops=np.arange(n*(n-1)*5//2)%5
    phase=(ops&1)+(ops>>1)
    phase=np.where(ops==4,0,phase)
    gates=np.stack([phase==0,phase==1,phase==2,ops==4],1).astype(np.float32)
    scale=np.array([math.comb(n,k) for k in range(n+1)],np.float32)
    return gates,scale


WIDTH=42


def features(counts,sign):
    b,_,size,k=counts.shape
    n=size-1
    gates,scale=table(n)
    base=counts[:,:,:,-1].astype(np.float32)
    novel=counts[:,:,:,:-1].astype(np.float32)
    minimum=(base>0).argmax(2)
    feasible=novel+base[...,None]
    child=(feasible>0).argmax(2)
    gain=minimum[...,None]-child
    # Replacing the new column by its two fan-ins always suffices.
    check(np.all((gain>=0)&(gain<=2)),'support bound')
    frac=novel/scale[None,None,:,None]
    idx=np.arange(size)[None,None,:,None]-minimum[:,:,None,None]
    details=[np.broadcast_to(minimum[...,None]/n,child.shape),gain==1,gain==2,
             frac.max(2),np.sqrt(novel.sum(2)/2**n)]
    for offset in (-2,-1,0):details.append(np.sqrt(np.sum(frac*(idx==offset),2)))
    t=np.stack(details,2).astype(np.float32)
    # Exchangeable outputs. Preserve the joint relation and parity separately.
    pooled=np.concatenate((t[:,0],(t[:,1]+t[:,2])*.5,np.abs(t[:,1]-t[:,2]),t[:,3]),1)
    p=sign.astype(np.float32)
    rate=p[:,:,0]/np.maximum(p.sum(2),1)
    signed=(rate-.5)*np.minimum(1,p.sum(2))
    inc=np.stack([signed[:,0]+signed[:,1],np.abs(signed[:,0]-signed[:,1]),
                  signed[:,2]*2,np.minimum(signed[:,0],signed[:,1]),
                  (rate[:,0]==1)|(rate[:,1]==1),(rate[:,0]==0)|(rate[:,1]==0)],1)
    f=np.concatenate((pooled,inc,np.broadcast_to(gates.T,(b,4,k-1))),1).transpose(0,2,1)
    check(f.shape==(b,k-1,WIDTH) and np.isfinite(f).all(),'support features')
    return np.ascontiguousarray(f,dtype=np.float16)


def direct(batch):
    return features(*spectra(batch))


def reference(x,p):
    n=len(x)
    cols=[step(i,j,k,x,p.mask) for i,j,k in actions(n)]
    count=np.zeros((4,n+1,len(cols)+1),np.uint16)
    sign=np.zeros((3,2,len(cols)),np.uint16)
    rows=[i for i in range(p.mask.bit_length()) if p.mask>>i&1]
    r=[{j for j in range(4) if p.allowed[j]>>i&1} for i in rows]
    for h,projection in enumerate([lambda u:u,lambda u:u%2,lambda u:u//2,lambda u:(u%2)^(u//2)]):
        target=[set(map(projection,u)) for u in r]
        def valid(values):
            cells={}
            for v,y in zip(values,target):
                cells[v]=cells.get(v,y)&y
                if not cells[v]:return False
            return True
        bits=[[int(col>>i&1) for i in rows] for col in cols]
        if h:
            for index,values in enumerate(bits):
                for v,y in zip(values,target):
                    if len(y)==1:sign[h-1,int(v not in y),index]+=1
        for subset in range(1<<n):
            k=subset.bit_count()
            signatures=[sum((x[j]>>i&1)<<j for j in range(n) if subset>>j&1) for i in rows]
            if valid(signatures):count[h,k,-1]+=1
            else:
                for index,values in enumerate(bits):
                    count[h,k,index]+=valid(zip(signatures,values))
    return count,sign


def random_case(rng,n,rows):
    # Repeated codes inherit a common feasible value.
    x=tuple(rng.getrandbits(rows) for j in range(n))
    truth={}
    r=[0]*4
    for i in range(rows):
        values=tuple(v>>i&1 for v in x)
        allowed=rng.randrange(16)|1<<truth.setdefault(values,rng.randrange(4))
        for t in range(4):r[t]|=((allowed>>t)&1)<<i
    return x,Problem(x,tuple(r),(1<<rows)-1)


def test():
    rng=random.Random(671)
    start=time.process_time()
    checked=0
    cases=0
    for n,rows,copies in [(2,11,17),(3,18,9),(4,24,6),(5,52,3),(6,65,1),(7,9,1),(8,9,1),(10,5,1),(12,4,1)]:
        tasks=[random_case(rng,n,rows) for i in range(copies)]
        cnt,sign=spectra(tasks)
        for i,(x,p) in enumerate(tasks):
            a,b=reference(x,p)
            check(np.array_equal(a,cnt[i]) and np.array_equal(b,sign[i]),'subset mismatch')
            cases+=1
            checked+=a.size+b.size
        f=features(cnt,sign)
        swapped=[(x,Problem(x,(a,c,b,d),p.mask)) for x,p in tasks for a,b,c,d in [p.allowed]]
        check(np.array_equal(f,direct(swapped)),'root exchange')
    # Every pair admits a code in this fiber. All three together do not.
    p=Problem((2,4),(3,5,6,0),7)
    cnt,sign=spectra([(p.inputs,p)])
    check(cnt[0,0,0,-1]==0 and cnt[0,1:,0,-1].min()==1,'lost correlation')
    # Repeated rows cannot carry contradictory joint obligations.
    try:spectra([((0,0),Problem((0,0),(1,2,0,0),3))])
    except ValueError:pass
    else:raise AssertionError('unsatisfiable fiber')
    runtime={}
    for n in (3,5,6,7,8,9,10,11,12):
        tasks=[random_case(rng,n,256) for i in range(16)]
        t=time.process_time()
        direct(tasks)
        runtime[n]=round((time.process_time()-t)*1000/len(tasks),3)
    print(json.dumps(dict(cases=cases,entries=checked,ms=runtime,cpu=time.process_time()-start)))


if __name__=='__main__':test()

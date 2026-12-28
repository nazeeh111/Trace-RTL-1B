"""Relational encodings of an interval of carry logic.

A monotone unary Boolean transfer is clear, preserve, or set. A network
can encode each interval in any two-bit representation covering those
three operations. A fourth code can be unused or duplicate any one of
them, including at the opposite corner of the square. Composition is a
relation on codes. Never treat a second representation as unreachable.
"""
from pathlib import Path
import sys,ctypes as C,itertools,json,time
from collections import Counter
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'tiles'))
from basis import raw,sha,require,Graph,cpu,argparse,resource


def code():return sha(Path(__file__).read_bytes()+(HERE/'trees.cpp').read_bytes())


ZERO,KEEP,ONE=range(3)
PV=(ZERO,KEEP,ONE,KEEP)
PG=(ZERO,KEEP,ONE,-1)
PK=(ONE,KEEP,ZERO,-1)
GK=(KEEP,ONE,ZERO,-1)
BIT=(ZERO,ONE,-1,-1)
OUTPUT=9


def symmetries(labels):
    def swap(x):return ((x&1)<<1)|(x>>1)
    for mask in range(4):
        for flip in range(2):
            yield tuple(labels[(swap(x) if flip else x)^mask] for x in range(4))


def canonical():
    items=[PV,PG,PK,GK]
    # Unused code, or duplicated clear, preserve or set.
    for extra in (-1,0,1,2):
        for p in sorted(set(itertools.permutations((ZERO,KEEP,ONE,extra)))):
            if not any(x in items for x in symmetries(p)):items.append(p)
    require(len(items)==9 and len({q for x in items for q in symmetries(x)})==60,'orbits')
    return tuple(items)+(BIT,)


CODES=canonical()
VARIABLES=(43690,52428,61680,65280)


@lru_cache(None)
def table():
    data=np.empty((65536,5),np.int32)
    g=C.CDLL(str(HERE/'_trees.so')).generate
    g.argtypes=[C.c_void_p]
    g.restype=C.c_int
    result=g(data.ctypes.data)
    require(result>0 and result==int(data[:,0].max()),'tree cost')
    return data


def check_table():
    x=table()
    leaves=x[:,0]==0
    expect=(0,*VARIABLES)
    require(set(np.flatnonzero(leaves))==set(expect)|{65535^q for q in expect},'atoms')
    size,depth,a,b,flip=x[~leaves].T
    require(np.all((a&b)^(65535*flip)==np.flatnonzero(~leaves)),'truth tables')
    require(np.all(size==1+x[a,0]+x[b,0]),'tree measure')
    require(np.all(depth==1+np.maximum(x[a,1],x[b,1])),'expression height')
    return np.bincount(x[:,0]).tolist()


@lru_cache(None)
def ranking(depth):
    x=table()
    return np.lexsort((np.arange(len(x)),x[:,0 if depth else 1],x[:,1 if depth else 0]))


@lru_cache(None)
def projection(care,depth=False):
    # For each function restricted to the care set, find one optimal
    # completion. Reversing the scatter order is not relied upon.
    order=ranking(depth)
    vals=order&care
    pos=np.full(65536,65536,np.int32)
    np.minimum.at(pos,vals,np.arange(len(order),dtype=np.int32))
    return order[np.minimum(pos,len(order)-1)].astype(np.uint16)


@dataclass(frozen=True,slots=True)
class Cell:
    inputs:tuple
    result:int
    roots:tuple
    size:int
    depth:int
    program:tuple

    def apply(self,g,values):
        require(len(values)==4,'input count')
        v=[0,*values]
        def bit(code):return v[code//2]^(code&1)
        for a,b in self.program:v.append(g.AND(bit(a),bit(b)))
        return tuple(bit(k) for k in self.roots)

    def check(self):
        a,b=map(CODES.__getitem__,self.inputs)
        out=CODES[self.result]
        n=0
        for k in range(16):
            low=a[k&3]
            high=b[k>>2]
            if min(low,high)<0:continue
            target=low if high==KEEP else high
            v=[0,*(k>>i&1 for i in range(4))]
            def bit(c):return v[c//2]^(c&1)
            for u,w in self.program:v.append(bit(u)&bit(w))
            obtained=sum(bit(u)<<i for i,u in enumerate(self.roots))
            require(out[obtained]==target,'wire witness')
            n+=1
        return n


def lower(roots):
    x=table()
    by={0:0,**{v:2*j for j,v in enumerate(VARIABLES,1)}}
    ops=[]
    heights=[0]*5
    def visit(f):
        if f in by:return by[f]
        if f^65535 in by:return by[f^65535]^1
        _,_,a,b,neg=map(int,x[f])
        i=visit(a)
        j=visit(b)
        ops.append((i,j))
        id_=2*len(heights)+neg
        heights.append(max(heights[i//2],heights[j//2])+1)
        by[f]=id_
        return id_
    return tuple(visit(int(f)) for f in roots),max(heights),tuple(ops)


def choices(a,b,c):
    ca,cb,cc=CODES[a],CODES[b],CODES[c]
    care=0
    forced=[0,0]
    free=[]
    for k in range(16):
        x,y=ca[k&3],cb[k>>2]
        if min(x,y)<0:continue
        value=x if y==KEEP else y
        allowed=[j for j,t in enumerate(cc) if t==value]
        require(allowed,'impossible interval')
        care|=1<<k
        for j in range(2):forced[j]|=(allowed[0]>>j&1)<<k
        if len(allowed)==2:free.append((k,allowed[0]^allowed[1]))
    terms=np.array([forced],np.uint16)
    for k,z in free:
        toggle=np.array([((z>>i)&1)<<k for i in range(2)],np.uint16)
        terms=np.concatenate([terms,terms^toggle])
    return terms,care


@lru_cache(None)
def synthesize(a,b,c,style=0):
    require(0<=a<=OUTPUT and 0<=b<OUTPUT and 0<=c<=OUTPUT,'label')
    require((a==OUTPUT)==(c==OUTPUT),'initial state')
    terms,care=choices(a,b,c)
    x=table()
    completed=projection(care,style==1)[terms]
    # Tie breaking uses tree cost, then depth. Count sharing on the
    # shortlisted pairs. This does not guarantee a minimum DAG.
    amount=x[completed,0].sum(1)
    delay=x[completed,1].max(1)
    rank=(delay*32+amount if style==1 else amount*32+delay)
    short=rank.argsort(kind='stable')[:8]
    pool=[]
    for k in short:
        roots,depth,program=lower(completed[k])
        v=Cell((a,b),c,roots,len(program),depth,program)
        pool.append(v)
    if style==1:key=lambda v:(v.depth,v.size,v.program)
    else:key=lambda v:(v.size,v.depth,v.program)
    chosen=min(pool,key=key)
    chosen.check()
    return chosen


def inspect():
    t=cpu()
    print('trees',check_table(),cpu()-t,flush=True)
    print('codes',CODES)
    summary=Counter()
    for mode in range(2):
        for a,b,c in itertools.product(range(10),range(9),range(10)):
            if (a==OUTPUT)!=(c==OUTPUT):continue
            v=synthesize(a,b,c,mode)
            summary.update(programs=1,proofs=v.check(),gates=v.size,maxpath=v.depth)
    print('complete',dict(summary),cpu()-t,resource.getrusage(0).ru_maxrss)


if __name__=='__main__':inspect()

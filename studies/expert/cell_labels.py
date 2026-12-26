"""Price all shortest two- and three-instruction completions of joint relations.

A target is an exact minimum within a binary-cell grammar. No power,
placement, area of logic outside the window, or higher-fanin mapping
is included. Constant ties are free. Input inversions are shared inside
the program. Inputs are assumed to be available in their given phase.
"""
from pathlib import Path
from functools import lru_cache
import numpy as np
import ctypes as C
import hashlib
import itertools
import json
import random
import sys
import time

HERE=Path(__file__).resolve().parent
FORGE=HERE.parents[1]/'forge'
sys.path.insert(0,str(FORGE/'relation'))
sys.path.append(str(FORGE))
from specification import step, signal, Problem, parts, axes
from collect import areas, LIB_HASH

NAMES=['INV_X1','AND2_X1','NAND2_X1','OR2_X1','NOR2_X1','XOR2_X1','XNOR2_X1']


def check(x,msg):
    if not x:raise ValueError(msg)


def sha(data):return hashlib.sha256(data).hexdigest()


def version():
    return sha(b''.join(p.read_bytes() for p in (HERE/'cell_labels.py',HERE/'charge.cpp',
        FORGE/'relation/suffix.cpp',FORGE/'relation/specification.py'))+LIB_HASH.encode())


@lru_cache(None)
def prices():
    q=np.array([areas()[k] for k in NAMES])/.266
    check(np.abs(q-q.round()).max()<1.e-6,'unsupported library')
    return q.round().astype(np.int32)


@lru_cache(None)
def native():
    dll=C.CDLL(str(HERE/'_charge.so'))
    dll.complete_suffix.argtypes=[C.c_int]*4+[C.c_void_p]*3
    dll.complete_suffix.restype=C.c_int
    dll.price_suffix.argtypes=[C.c_int]*3+[C.c_void_p]*5
    dll.price_suffix.restype=C.c_int
    return dll


def price(batch,depth=2):
    n=len(batch[0][0])
    b=len(batch)
    words=max((p.mask.bit_length()+63)//64 for x,p in batch)
    check(2<=n<=12 and 0<b<65536 and 1<=words<=4 and depth in (2,3),'search bounds')
    check(all(len(x)==n and all(0<=v<=p.mask and not v&~p.mask for v in x) for x,p in batch),'input rows')
    raw=b''.join(int(v).to_bytes(words*8,'little') for x,p in batch for v in (*p.allowed,*x))
    src=np.frombuffer(raw,dtype='<u8').astype(np.uint64,copy=False).reshape(b,(4+n)*words)
    distance=np.empty(b,np.int32)
    unpriced=np.empty((b,n*(n-1)*5//2),np.uint8)
    cells=np.full_like(unpriced,255)
    result=native().complete_suffix(b,n,words,depth,src.ctypes.data,distance.ctypes.data,unpriced.ctypes.data)
    check(result==1,'horizon')
    keep=distance>=2
    if keep.any():
        selected=[np.ascontiguousarray(v[keep]) for v in (src,distance,unpriced,cells)]
        values=prices()
        pointers=[v.ctypes.data for v in (*selected[:3],values,selected[3])]
        result=native().price_suffix(int(keep.sum()),n,words,*pointers)
        check(result==1,'price search')
        cells[keep]=selected[3]
    check(np.array_equal(cells!=255,unpriced!=255),'costs changed feasibility')
    return distance,unpriced,cells


def actions(n):
    for i in range(n):
        for j in range(i+1,n):
            for k in range(5):yield i,j,k


@lru_cache(None)
def implementations(op):
    # Independent exhaustive truth-table matcher for each signed instruction.
    m,x=axes(2)
    target=step(0,1,op,x,m)
    answers=[]
    for u,v in itertools.product((0,1),repeat=2):
        a=x[0]^(u*m)
        b=x[1]^(v*m)
        variants=(a&b,m^(a&b),a|b,m^(a|b),a^b,m^a^b)
        for k,z in enumerate(variants):
            if z in (target,target^m):answers.append((u,v,int(z!=target),int(prices()[1+k])))
    return answers


def independent(n,ops,roots):
    best=255
    for assignment in itertools.product(*(implementations(k) for i,j,k in ops)):
        delivered=[0]*n
        needs=set()
        total=0
        for (i,j,k),(x,y,phase,area) in zip(ops,assignment):
            if delivered[i]!=x:needs.add(i)
            if delivered[j]!=y:needs.add(j)
            delivered.append(phase)
            total+=area
        for root in roots:
            if root>=0 and (root&1)!=delivered[root>>1]:needs.add(root>>1)
        best=min(best,total+len(needs)*int(prices()[0]))
    return best


def reference(p,depth):
    n=len(p.inputs)
    answer=[]
    def solve(x,ops,required):
        val=255
        if len(ops)<depth:
            for i,j,k in actions(len(x)):
                z=step(i,j,k,x,p.mask)
                if z in (0,p.mask) or z in x or (z^p.mask) in x:continue
                val=min(val,solve((*x,z),ops+[(i,j,k)],(required-{i,j})|{len(x)}))
        elif len(required)<=2:
            for a in range(-2,len(x)*2):
                for b in range(-2,len(x)*2):
                    if required-{a//2,b//2}:continue
                    if p.valid(signal(a,x,p.mask),signal(b,x,p.mask)):
                        val=min(val,independent(n,ops,(a,b)))
        return val
    for i,j,k in actions(n):
        z=step(i,j,k,p.inputs,p.mask)
        if z in (0,p.mask) or z in p.inputs or (z^p.mask) in p.inputs:answer.append(255)
        else:answer.append(solve((*p.inputs,z),[(i,j,k)],{n}))
    return np.array(answer,dtype=np.uint8)


def test():
    rng=random.Random(6721)
    t=time.process_time()
    answers=0
    conflicts=0
    examples=0
    for n,depth,count in [(3,2,14),(4,2,15),(3,3,5)]:
        mask,x=axes(n)
        valid=[]
        for _ in range(1200):
            live=x
            for j in range(depth):
                i,k,op=rng.choice(list(actions(len(live))))
                live+=step(i,k,op,live,mask),
            a,b=live[-2:]
            rel=list(parts(a,b,mask))
            if rng.randrange(2):
                for j in range(4):rel[j]|=rng.getrandbits(mask.bit_length())&rng.getrandbits(mask.bit_length())
            p=Problem(x,tuple(rel),mask)
            d,q,c=price([(x,p)],depth)
            if d[0]!=depth:continue
            baseline=reference(p,depth)
            check(np.array_equal(c[0],baseline),'price oracle mismatch')
            answers+=len(baseline)
            conflicts+=int(not np.array_equal(q[0]==q.min(),c[0]==c.min()))
            valid.append(p)
            if len(valid)==count:break
        check(len(valid)==count,'insufficient tasks')
        for size in (1,2,3,4):
            # Test the native word packing against tiled equivalent relations.
            def tile(v):return sum(v<<(64*i) for i in range(size))
            tasks=[(tuple(map(tile,x)),Problem(tuple(map(tile,x)),tuple(map(tile,p.allowed)),tile(mask))) for p in valid]
            d,q,c=price(tasks,depth)
            check((d==depth).all(),'batched depth')
            if size==1:expected=c
            else:check(np.array_equal(expected,c),'word count')
        examples+=count
    print(json.dumps(dict(verified=examples,actions=answers,changed_targets=conflicts,
                          packing=[64,128,192,256],cpu=time.process_time()-t)))


if __name__=='__main__':test()

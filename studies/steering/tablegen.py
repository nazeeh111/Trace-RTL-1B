"""Synthetic word steering specifications, partitioned before elaboration.

A distinct control assignment selects a signed data bit, a constant, or
a repeated data bit at every output. No circuit, solution, reward or
candidate search is consulted when splitting. No external HDL is used.
"""
from pathlib import Path
from dataclasses import dataclass
from collections import Counter
from functools import lru_cache
import argparse
import hashlib
import json
import numpy as np
import random
import gzip


FAMILIES={
    'train':('logical','sign','swap','bundle','bank','triangular','insert','pad',
             'stride','gather','transpose','spread'),
    'selection':('bidirectional','saturate','permute'),
    'transfer':('rotate','funnel','packing','reduction','exchange')
}
SIZES={'train':128,'selection':52,'transfer':48}


def check(test,reason):
    if not test:raise ValueError(reason)


def sha(data):return hashlib.sha256(data).hexdigest()


def raw(v):return json.dumps(v,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def write(file,data):
    tmp=file.with_suffix('.pending')
    payload=raw(data)
    tmp.write_bytes(gzip.compress(payload,compresslevel=5,mtime=0) if file.suffix=='.gz' else payload+b'\n')
    tmp.replace(file)


def read(file):
    payload=file.read_bytes()
    return json.loads(gzip.decompress(payload) if file.suffix=='.gz' else payload)


@dataclass
class Table:
    selectors:int
    inputs:int
    data:np.ndarray

    def __post_init__(self):
        check(1<=self.selectors<=9 and 1<=self.inputs<=100000 and
              self.data.ndim==2 and self.data.shape[0]==1<<self.selectors and
              self.data.dtype==np.int32 and 0<self.data.shape[1]<=512 and
              int(self.data.min())>=0 and int(self.data.max())<=2*self.inputs+1,'steering table')

    @property
    def width(self):return self.data.shape[1]

    def digest(self):return sha(raw([self.inputs,*self.data.shape])+self.data.astype('<i4').tobytes())

    def fingerprint(self):
        # A conservative collision filter independent of row ordering,
        # output order, polarity and the original numeric wire labels.
        def hist(v):return sorted(Counter(abs(q) for q in v if q).values())
        x=(self.data>>1).tolist()
        rows=sorted((r.count(0),hist(r)) for r in x)
        columns=sorted((r.count(0),hist(r)) for r in zip(*x))
        agree=self.data>>1
        common=(agree[:,None,:]==agree[None,:,:]).sum(axis=2).astype(np.int32)
        proximity=sorted(tuple(sorted(t)) for t in common.tolist())
        return sha(raw([rows,columns,proximity,hist(sum(x,[]))]))


def create(family,number):
    r=random.Random('trace-bus-v1/'+family+'/'+str(number))
    k=r.choices([3,4,5,6,7],[12,25,35,23,5])[0]
    w=r.choice([6,7,8,10,12,14,16,18,20,24,28,32,36,40])
    count=1<<k
    rows=[]
    step=r.choice([1,1,1,2,3,4])
    bias=r.randrange(w)
    op=r.randrange(2)
    stride=r.choice([1,2,3,4,5,7])
    block=r.choice([2,3,4,6,8])
    mode=r.randrange(1,4)
    banks=r.randint(2,min(8,count))
    index=[r.randrange(banks) for _ in range(count)]
    swaps=r.sample(range(w),w)
    bands=[r.sample(range(w),r.randint(1,w)) for _ in range(k)]
    masks=[r.randint(1,count-1) for _ in range(w)]
    def lit(j):return 2*(j+1)
    def flip(a):return a if not op else a[::-1]
    def shift(i,c,sign=False):
        return lit(i+c) if 0<=i+c<w else (lit(w-1) if sign else 0)
    for c in range(count):
        q=c*step
        if family=='logical':out=flip([shift(i,q-w//mode) for i in range(w)])
        elif family=='sign':out=flip([shift(i,q//mode,True) for i in range(w)])
        elif family=='swap':
            out=[lit(i) for i in range(w)]
            for j in range(k):
                if c>>j&1:
                    part=bands[j]
                    temp=out.copy()
                    for u,v in zip(part,reversed(part)):out[u]=temp[v]
        elif family=='bundle':
            base=(c%banks)*block
            out=[lit((base+i%block+(i//block)*stride)%(2*w)) for i in range(w)]
        elif family=='bank':out=[lit(w*index[c]+i) for i in range(w)]
        elif family=='triangular':out=[lit(i) if i<c*stride else lit((i+bias)%w)^op for i in range(w)]
        elif family=='insert':out=[lit(i-q+w) if q<=i<q+block else lit(i) for i in range(w)]
        elif family=='pad':
            out=[lit(i+q) if i+q<w else int(bool(c&mode)) for i in range(w)]
        elif family=='stride':out=[lit((i*stride+q+bias)%(w+block)) for i in range(w)]
        elif family=='gather':
            out=[lit((i+(c&masks[i])*step)%(w+stride)) for i in range(w)]
        elif family=='transpose':
            out=[lit((i%block)*block+i//block) if c&masks[i] else lit(i) for i in range(w)]
        elif family=='spread':
            out=[lit(((i//block+c)%w)*block+i%block) if c<mode*block else lit(i) for i in range(w)]
        elif family=='bidirectional':
            off=(c%(count//2))*step
            out=[shift(i,off if c<count//2 else -off) for i in range(w)]
        elif family=='saturate':
            out=[lit((i+c)%w) if i+c<w else lit(w-1) if c<bias else 1 for i in range(w)]
        elif family=='permute':
            out=[lit(swaps[(i+q)%w] if c%3 else i) for i in range(w)]
        elif family=='rotate':
            out=flip([lit((i+q)%w) if c<count-bias%5 else lit(i) for i in range(w)])
        elif family=='funnel':
            out=[lit(i+min(w,q)) for i in range(w)]
        elif family=='packing':
            span=1<<((c%mode)+1)
            out=[lit(i*span+c//mode) if i*span+c//mode<w else op for i in range(w)]
        elif family=='reduction':
            out=[lit(min(w-1,((i//block)*block+(c&(block-1))))) if c&masks[i] else 0 for i in range(w)]
        elif family=='exchange':
            out=[lit((i^((1<<(c%k)) if c<count-1 else 0))%w) if c&mode else lit(i) for i in range(w)]
        else:raise ValueError('unknown family')
        rows.append(out)
    matrix=np.asarray(rows,np.int32)
    # A learning problem contains only varying output columns. Whole RTL
    # extraction retains all outputs and directly forwards unchanged ones.
    used=set()
    take=[]
    for j,col in enumerate(matrix.T):
        key=tuple(col.tolist())
        if len(set(key))<=1 or key in used:continue
        used.add(key)
        take.append(j)
    if len(take)<3:return
    chosen=matrix[:,take]
    nodes=np.unique(chosen>>1)
    nodes=nodes[nodes>0]
    if not len(nodes) or len(nodes)>192:return
    remap=np.zeros(int(nodes[-1])+1,np.int32)
    remap[nodes]=np.arange(1,len(nodes)+1,dtype=np.int32)
    matrix=2*remap[chosen>>1]+(chosen&1)
    return Table(k,len(nodes),np.ascontiguousarray(matrix))


def manifest():
    # Collision priority is transfer, then selection, then training.
    seen={}
    counts=Counter()
    records={}
    for part in reversed(list(FAMILIES)):
        good=[]
        for j in range(SIZES[part]):
            for family in FAMILIES[part]:
                t=create(family,j)
                counts[part+'_requested']+=1
                if not t:
                    counts[part+'_trivial']+=1
                    continue
                mark=t.fingerprint()
                if mark in seen:
                    counts[part+'_duplicate']+=1
                    continue
                seen[mark]=part
                counts[family]+=1
                good.append(dict(family=family,index=j,hash=t.digest(),fingerprint=mark,
                     selectors=t.selectors,bits=t.inputs,outputs=t.width))
        records[part]=good
    return dict(source=sha(Path(__file__).read_bytes()),counts=dict(counts),parts=records)


def restore(row):
    t=create(row['family'],row['index'])
    check(t and t.digest()==row['hash'] and t.fingerprint()==row['fingerprint'],'parent changed')
    return t


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path)
    a=p.parse_args()
    data=manifest()
    if a.file.exists():check(data==read(a.file),'corpus changed')
    else:write(a.file,data)
    print({k:len(v) for k,v in data['parts'].items()},data['counts'],sha(raw(data)))

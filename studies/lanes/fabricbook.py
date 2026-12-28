"""Original synthetic programs for conditional two-input instructions.

Families are allocated first, then truth-table parents are deduplicated
before any decompositions or perturbations. A spectral exclusion key
also rejects relabeling of local lanes, phase changes and permutations
of control modes. It can overexclude distinct functions. Processor RTL
is never an input to this generator.
"""
from pathlib import Path
import argparse,gzip,random,json
from symbols import basis,support,sha,raw,require,time,lru_cache,Counter


SPLIT=dict(train=('gating','positive','daisy','exchange','bypass','counts','twolevel','weave'),
           selection=('strip','binary','invert'),
           transfer=('bank','postcode','folded'))


def code():return sha(Path(__file__).read_bytes()+(Path(__file__).parent/'symbols.py').read_bytes())


def apply(full,x,y,t):
    a=x if t&2 else 0
    if t&1:a|=full^x
    b=x if t&8 else 0
    if t&4:b|=full^x
    return (a&~y)|(b&y)


def palette(f,r,gates,n,mode,kind,prior):
    x,y=r.sample((3,5,10,12),2)
    if kind=='gating':return r.choice((1,2,4,7,8,11,13,14,10,12))
    if kind=='positive':return r.choice((6,8,10,12,14))
    if kind=='daisy':return r.choice((1,2,4,6,8,9,11,14,10))
    if kind=='exchange':return r.choice((x,y,6,9,7,8,14,1))
    if kind=='bypass':return r.choice((x,y,0,15,6,8,14,1))
    if kind=='counts':return r.choice((6,9,1,7,8,14,10,12)) if gates%2 else r.choice((6,8,14,12))
    if kind=='twolevel':return r.choice((8,14,10,12)) if mode&1 else r.choice((1,2,4,6,8,9))
    if kind=='weave':return r.randrange(1,15)
    if kind=='strip':return r.choice((2,4,6,8,9,11,13,14)) if mode%2 else r.choice((10,12,8))
    if kind=='binary':return r.choice((1,2,4,7,8,11,13,14)) if gates>=n//2 else r.choice((3,5,6,9,10,12))
    if kind=='invert':return prior^r.choice((1,2,4,8,15)) if gates and prior is not None else r.randrange(1,15)
    if kind=='bank':return r.choice((x,10,12,5,3,6,8,14)) if mode>1 else r.choice((6,8,14,11,4))
    if kind=='postcode':
        mark=(mode>>((gates+1)%3))&1
        return r.choice((2,4,6,7,8)) if mark else r.choice((1,9,11,13,14))
    if kind=='folded':return r.choice((6,9,7,8)) if gates%2 else r.choice((x,y,2,4,7,11,13))
    raise ValueError(kind)


def parent(kind,ordinal):
    r=random.Random('horizontal.1.%s.%d'%(kind,ordinal))
    large=kind in SPLIT['transfer']
    d=r.choice([5,6]) if large else r.choice([3,4,4,5,5,6])
    m=r.choice([4,5]) if large else r.choice([2,3,3,4])
    n=r.randint(6,13) if large else r.randint(3,min(7,1<<m))
    full,inputs=basis(d)
    width=r.choice([16,24,32,48,64]) if large else r.choice([5,8,12,16,20,24])
    codes=list(range(n))+[r.randrange(n) for _ in range((1<<m)-n)]
    r.shuffle(codes)
    pins=list(range(d))
    r.shuffle(pins)
    branch=[[(inputs[i]^(r.randrange(2)*full)) for _ in range(n)] for i in pins]
    step=0
    while len(branch)>1:
        if kind in ('daisy','folded'):a,b=0,len(branch)-1
        elif kind in ('binary','twolevel'):a,b=0,1
        else:a,b=r.sample(range(len(branch)),2)
        u,v=branch[a],branch[b]
        branch=[x for i,x in enumerate(branch) if i not in (a,b)]
        terms=[]
        k=None
        for i,(x,y) in enumerate(zip(u,v,strict=True)):
            k=palette(full,r,step,d,i,kind,k)
            terms.append(apply(full,x,y,k))
        branch.append(terms)
        step+=1
    return d,m,width,tuple(branch[0][i] for i in codes)


@lru_cache(1<<17)
def spectrum(d,t):
    seq=[1-2*((t>>k)&1) for k in range(1<<d)]
    for i in range(d):
        x=1<<i
        for k in range(0,len(seq),2*x):
            for j in range(k,k+x):
                seq[j],seq[j+x]=seq[j]+seq[j+x],seq[j]-seq[j+x]
    return tuple(sorted((i.bit_count(),abs(v)) for i,v in enumerate(seq) if v))


def identity(d,table):
    v=tuple(set(table))
    keys=sorted(spectrum(d,t) for t in v)
    dist=sorted(min((x^y).bit_count(),(1<<d)-(x^y).bit_count()) for j,x in enumerate(v) for y in v[:j])
    return sha(raw([d,keys,dist]))


def record(f,i,seen):
    d,m,w,table=parent(f,i)
    active=0
    for t in table:active|=support(d,t)
    if active!=(1<<d)-1 or len(set(table))<3:return
    key=identity(d,table)
    if key in seen:return
    seen.add(key)
    return dict(kind=f,i=i,width=w,d=d,m=m,count=len(set(table)),tag=key,digest=sha(raw([d,m,table])))


def reconstruct(row):
    d,m,w,t=parent(row['kind'],row['i'])
    require((row['d'],row['m'],row['width'])==(d,m,w) and row['digest']==sha(raw([d,m,t]))
          and row['tag']==identity(d,t),'parent changed')
    unit=basis(d)[0]
    return tuple((unit^v,v) for v in t)


def generate(sizes):
    start=time.process_time()
    seen=set()
    parts={}
    for fold in ('transfer','selection','train'):
        items=[]
        for f in SPLIT[fold]:
            count=0
            for i in range(100*sizes[fold]):
                row=record(f,i,seen)
                if row is None:continue
                items.append(row)
                count+=1
                if count>=sizes[fold]:break
            require(count==sizes[fold],'insufficient unique parents')
        random.Random(41098).shuffle(items)
        parts[fold]=items
        print(fold,len(items),dict(Counter(r['d'] for r in items)),round(time.process_time()-start,2),flush=True)
    return dict(parts=parts,engine=code(),split=SPLIT,sizes=sizes)


def load(path):
    data=json.loads(gzip.decompress(path.read_bytes()))
    require(raw(SPLIT)==raw(data['split']) and data['engine']==code(),'manifest version')
    tags=set()
    for k,items in data['parts'].items():
        for r in items:
            require(r['kind'] in SPLIT[k] and r['tag'] not in tags,'leakage')
            tags.add(r['tag'])
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    for k,v in dict(train=768,selection=96,transfer=64).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    data=raw(generate({k:getattr(a,k) for k in SPLIT}))
    if a.out.exists():require(gzip.decompress(a.out.read_bytes())==data,'existing manifest')
    else:a.out.write_bytes(gzip.compress(data,mtime=0))
    print('content',sha(data),'gzip',sha(a.out.read_bytes()))

"""Construct vector data paths by aligning partially matched control states.

Each step merges disjoint ordered pairs of modes with one new predicate.
Unpaired modes bypass the switch. An arbitrary many-to-one label at any
layer is legal only if the two corresponding data words coincide there.
All original selector assignments stay in the fiber map throughout.
"""
from routing import (Table,Path,Graph,np,raw,sha,selector,check,lru_cache,verify,
                     bitlist,version)
from dataclasses import dataclass
import time


def code():return sha(Path(__file__).read_bytes()+version().encode())


def truth(x):
    return int.from_bytes(np.packbits(x.astype(bool),bitorder='little').tobytes(),'little')


@lru_cache(None)
def axes(k):
    return tuple(truth(np.arange(1<<k)>>j&1) for j in range(k))


@lru_cache(32768)
def fill(k,zero,one):
    """A legal low-complexity predicate on partially labeled original rows."""
    mask=(1<<(1<<k))-1
    check(k>=0 and zero&one==0 and 0<=(zero|one)<=mask,'inconsistent controls')
    if one==0:return 0
    if zero==0:return mask
    for a in axes(k):
        if not (zero&a or one&~a):return a
        if not (one&a or zero&~a):return a^mask
    for i,a in enumerate(axes(k)):
        for b in axes(k)[:i]:
            for c in (a&b,a&~b,b&~a,a|b,a^b):
                if not (zero&c or one&~c):return c
                if not (one&c or zero&~c):return c^mask
    half=1<<(k-1)
    lo=(1<<half)-1
    a,b=zero&lo,zero>>half
    c,d=one&lo,one>>half
    if not ((a|b)&(c|d)):
        h=fill(k-1,a|b,c|d)
        return h|(h<<half)
    return fill(k-1,a,c)|(fill(k-1,b,d)<<half)


@dataclass
class State:
    data:np.ndarray
    fibers:np.ndarray
    k:int

    @property
    def n(self):return len(self.data)

    def merged(self):
        # Stable numbering by first original occurrence preserves equivariance
        # to arbitrary input-wire renaming.
        first={}
        rows=[]
        back=[]
        for j,r in enumerate(self.data):
            h=r.tobytes()
            if h not in first:
                first[h]=len(first)
                rows.append(j)
            back.append(first[h])
        return State(self.data[rows],np.asarray(back,np.int32)[self.fibers],self.k)


def initial(t):
    return State(t.data,np.arange(len(t.data),dtype=np.int32),t.selectors).merged()


def controls(s,pairs):
    check(0<len(pairs)<=s.n//2,'empty or excessive matching')
    used=set()
    sides=np.full(s.n,-1,np.int32)
    for u,v in pairs:
        check(0<=u<s.n and 0<=v<s.n and u!=v and u not in used and v not in used,'overlap')
        used.update([u,v])
        sides[u]=0
        sides[v]=1
    side=sides[s.fibers]
    off,on=truth(side==0),truth(side==1)
    pattern=fill(s.k,off,on)
    check(not (off&pattern or on&~pattern),'incorrect completion')
    order=[tuple(p) for p in pairs]+[(j,j) for j in range(s.n) if j not in used]
    remap=np.empty(s.n,np.int32)
    for j,(a,b) in enumerate(order):remap[a]=remap[b]=j
    return pattern,order,remap[s.fibers]


def advance(g,keys,s,pairs,cache):
    pattern,order,fiber=controls(s,pairs)
    count=len(g.gates)
    key=selector(g,keys,pattern,cache)
    decoded=len(g.gates)-count
    rows=s.data.tolist()
    layer=np.asarray([[g.MUX(key,x,y) for x,y in zip(rows[a],rows[b],strict=True)] if a!=b
                      else rows[a] for a,b in order],np.int32)
    new=State(layer,fiber,s.k).merged()
    check(new.n<s.n,'failed to contract')
    return new,dict(rows=s.n,keep=new.n,pattern=pattern,pairs=pairs,decode=decoded,
                    gates=len(g.gates)-count-decoded)


def identity(s):
    return tuple((x,x+1) for x in range(0,s.n-1,2))


def axis_match(s,j):
    """A control-compatible maximum matching with deterministic ordering."""
    flag=(np.arange(len(s.fibers))>>j)&1
    common=np.bincount(s.fibers,weights=flag)
    count=np.bincount(s.fibers)
    one=np.flatnonzero(common==count)
    zero=np.flatnonzero(common==0)
    def first(row):return int(np.flatnonzero(s.fibers==row)[0])&~(1<<j)
    return tuple(zip(sorted(zero.tolist(),key=first),sorted(one.tolist(),key=first)))


def build(t,decide,limit=16):
    g=Graph(t.inputs+t.selectors)
    keys=tuple(2*(t.inputs+i+1) for i in range(t.selectors))
    s=initial(t)
    history=[]
    cache={}
    while s.n>1:
        pairs=decide(s,len(history)) if len(history)<limit else identity(s)
        s,item=advance(g,keys,s,pairs,cache)
        history.append(item)
    g.out=s.data[0].tolist()
    return verify(t,g.prune()),history


def replay(t,history):
    def decide(s,i):
        record=history[i]
        check(s.n==record['rows'],'state mismatch')
        return tuple(map(tuple,record['pairs']))
    g,second=build(t,decide,len(history))
    check(raw(history)==raw(second),'invalid switches')
    return g


def test():
    from tablegen import create,FAMILIES
    from collections import Counter
    import random
    rng=random.Random(158)
    stats=Counter()
    start=time.process_time()
    for k in range(1,10):
        bits=axes(k)
        for j in range(120):
            z=rng.getrandbits(1<<k)
            a=rng.getrandbits(1<<k)&~z
            f=fill(k,z,a)
            check(not (a&~f or z&f),'free control')
    def sample(s,i):
        if rng.random()<.4:return axis_match(s,rng.randrange(s.k)) or identity(s)
        cols=list(range(s.n))
        rng.shuffle(cols)
        n=rng.randint(max(1,s.n//3),s.n//2)
        return list(zip(cols[:n],cols[n:2*n]))
    for fam in FAMILIES['train']:
        for j in range(14):
            t=create(fam,j)
            if t is None:continue
            for decide in [sample,lambda s,i:identity(s)]:
                g,h=build(t,decide)
                check(replay(t,h).binary()==g.binary(),'unstable')
                stats.update(compiled=1,switches=len(h),original=len(t.data),gates=len(g.gates)-g.n-1,
                             partial=sum(r['rows']!=2*len(r['pairs']) for r in h))
                if h:
                    h[0]['pattern']^=1
                    try:replay(t,h)
                    except ValueError:stats.update(corrupt=1)
                    else:raise ValueError('tamper')
    print(dict(stats),time.process_time()-start)


if __name__=='__main__':test()

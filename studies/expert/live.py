"""Exact feasibility of joint (gate, surviving operands) transitions.

The rows always refer to the original observation domain. Compress only
the active coordinates, preserving all four output codes. A compatibility
check is necessary, never sufficient for a bounded continuation.
"""
from cofactor import (code as cofactors,features,sha,WIDTH,HERE,actions,check,np,
                      C,lru_cache,Path,time,json)
from lifetime import Solution,Problem,step,axes
from specification import close
from collections import Counter,defaultdict
from project import contract


LIMIT=12
AUX=16


def code():
    return sha((HERE/'frontier_native.cpp').read_bytes()+Path(__file__).read_bytes()+cofactors().encode())


@lru_cache(None)
def shared():
    api=C.CDLL(str(HERE/'_frontier_native.so'))
    d=lambda v:np.ctypeslib.ndpointer(dtype=v,flags='C_CONTIGUOUS')
    prefix=[C.c_int]*3+[d(np.uint64)]
    api.supports_frontier.argtypes=prefix+[d(np.uint8)]
    api.supports_frontier.restype=C.c_int
    api.frontier_features.argtypes=prefix+[d(np.float32)]*2+[C.c_int]*2
    api.frontier_features.restype=C.c_int
    return api


def pack(group):
    b=len(group)
    n=len(group[0][0])
    words=(max(p.mask.bit_length() for x,p in group)+63)//64
    check(1<=b<=512 and 2<=n<=LIMIT and 1<=words<=4,'frontier dimensions')
    check(all(len(x)==n and all(v>=0 and not v&~p.mask for v in x) for x,p in group),'columns')
    raw=b''.join(v.to_bytes(8*words,'little') for x,p in group for v in (*p.allowed,*x))
    data=np.frombuffer(raw,'<u8').astype(np.uint64,copy=False)
    check(data.size==b*words*(n+4),'table shape')
    return b,n,words,data


def supports(group):
    b,n,w,data=pack(group)
    out=np.empty((b,1<<n),np.uint8)
    check(shared().supports_frontier(b,n,w,data,out)==1,'inconsistent relation')
    def sort(row):
        ids=sorted(np.flatnonzero(row).tolist(),key=lambda v:(v.bit_count(),v))
        check(ids,'missing minimal set')
        return [tuple(i for i in range(n) if k>>i&1) for k in ids]
    return [sort(row) for row in out]


def observe(group):
    b,n,w,data=pack(group)
    size=n*(n-1)*5//2
    gates=np.empty((b,size,WIDTH),np.float32)
    info=np.empty((b,size,4,AUX),np.float32)
    check(shared().frontier_features(b,n,w,data,gates,info,WIDTH,AUX)==1,'bad table')
    check(np.isfinite(gates).all() and np.isfinite(info).all() and (info[:,:,3,0]==1).all(),'features')
    return gates,info


@lru_cache(None)
def moves(n):
    return tuple(actions(n))


@lru_cache(None)
def after(n,i,j,h):
    return tuple(u for u in range(n) if (u!=i or h&1) and (u!=j or h&2))


def columns(x,i,j,k,h,mask):
    return tuple(x[v] for v in after(len(x),i,j,h))+(step(i,j,k,x,mask),)


def finish(p,ids,values,gates):
    form=close(values,p)
    if form is None:return
    def bind(v):return (2*ids[v>>1]+(v&1)) if v>=0 else v
    return Solution(gates,tuple(bind(v) for v in form)).prune(len(p.inputs)).verify(p)


def test():
    from twins import example
    from random import Random
    rng=Random(1989)
    t=time.process_time()
    cases=Counter()
    def direct(x,p):
        d={}
        for j in range(p.mask.bit_length()):
            if not p.mask>>j&1:continue
            bits=tuple((v>>j)&1 for v in x)
            d[bits]=d.get(bits,15)&sum(((s>>j)&1)<<k for k,s in enumerate(p.allowed))
        return d
    for n in range(2,13):
        group=[]
        for j in range(7):
            size=min(n,5)
            p=example(size,1+j%3,400+j+32*n,j%2)
            x=list(p.inputs)+[rng.getrandbits(1<<size) for _ in range(n-size)]
            rng.shuffle(x)
            mask=1|(rng.getrandbits(1<<size) if j%3==2 else p.mask)
            x=tuple(v&mask for v in x)
            r=Problem(x,tuple(v&mask for v in p.allowed),mask)
            group.append((x,r))
        opts=supports(group)
        z,c=observe(group)
        for j,(x,p) in enumerate(group):
            if n<=8:
                q,certificate=contract(p,x)
                check(q and np.array_equal(features([q])[0],z[j]),'projection mismatch')
                cases['dense']+=1
            else:check(not z[j].any(),'unexpected wide channels')
            if n<=7:
                subsets=set()
                for m in sorted(range(1<<n),key=lambda k:k.bit_count()):
                    sel=tuple(i for i in range(n) if m>>i&1)
                    if any(set(a)<=set(sel) for a in subsets):continue
                    if all(direct([x[i] for i in sel],p).values()):subsets.add(sel)
                check(subsets==set(opts[j]),'missing supports')
            for s in opts[j]:
                check(all(direct([x[i] for i in s],p).values()),'incompatible support')
                for u in s:
                    check(not all(direct([x[i] for i in s if i!=u],p).values()),'reducible support')
                cases['supports']+=1
            for action,(a,b,k) in enumerate(moves(n)):
                if n>=7 and rng.random()<.83:continue
                for h in range(4):
                    data=direct(columns(x,a,b,k,h,p.mask),p)
                    flat=[v for v in data.values() if v!=15]
                    original=[v for v in direct(x,p).values() if v!=15]
                    good=all(flat)
                    ref=c[j,action,h]
                    cases['moves']+=1
                    cases['illegal']+=int(not good)
                    check(bool(ref[0])==good and
                        abs(float(ref[2])-len(flat)/max(1,len(original)))<1e-6 and
                        abs(float(ref[1])-flat.count(0)/max(1,len(flat)))<1e-6,'retention check')
    # Three pairwise-compatible domains with no jointly permitted code.
    special=Problem((0b010,0b100),(0b101,0b011,0b110,0),0b111)
    got=supports([(special.inputs,special)])[0]
    check(set(got)=={(0,),(1,)},'non-Helly feature')
    print(json.dumps(dict(checks=cases,seconds=time.process_time()-t)))


if __name__=='__main__':test()

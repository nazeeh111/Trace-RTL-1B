"""Direct decoding by asynchronous sign updates with exact local deltas."""
from polarity import (np,ranks,indices,spins,energy,load_model,require,Counter,Search,
                      Instance,sha,raw,Path,torch,library,time,solve,code as learned)
from functools import lru_cache
import ctypes as C


def code():
    f=Path(__file__)
    return sha(f.read_bytes()+f.with_name('spin_descent.cpp').read_bytes()+learned().encode())


@lru_cache(None)
def descent():
    op=C.CDLL(str(Path(__file__).with_name('_descent.so'))).refine
    op.argtypes=[C.c_int]*4+[C.c_void_p]*4
    op.restype=C.c_int
    return op


def update(j,initial,reps):
    a=np.ascontiguousarray(j,dtype=np.float32)
    r=np.ascontiguousarray(initial,dtype=np.uint32)
    p,n,m=a.shape
    require(m==n and np.isfinite(a).all() and not a.diagonal(axis1=1,axis2=2).any() and
          np.array_equal(a,a.transpose(0,2,1)) and r.ndim==1 and int(r.max())<1<<n,'invalid field')
    z=np.empty_like(r)
    score=np.empty(len(r),dtype=np.float64)
    moves=descent()(n,p,len(r),reps,*(v.ctypes.data for v in (a,r,z,score)))
    require(moves>=0 and np.isfinite(score).all(),'native solver')
    return z,score,moves


def bank(field,mask,budget,k,rng):
    ids=np.asarray(indices(mask),dtype=np.uint32)
    n=len(ids)
    if 1<<(n-1)<=k:
        start=np.arange(1<<(n-1),dtype=np.uint32)<<1
        nsteps=0
    else:
        start=rng.integers(0,1<<n,size=budget,dtype=np.uint32)
        start[0]=0
        nsteps=3*n
    x,y,m=update(field,start,nsteps)
    # Keep multiple distinct minima. If basins coalesce, add the best
    # one-flip neighbors, without spending extra implementation queries.
    z=dict.fromkeys(x[np.argsort(y,kind='stable')].tolist())
    if len(z)<k and nsteps:
        hood=np.asarray(list(z),np.uint32)[:,None]^(np.uint32(1)<<np.arange(n,dtype=np.uint32))
        h,v,_=update(field,hood.flatten(),0)
        z.update(dict.fromkeys(h[np.argsort(v,kind='stable')].tolist()))
    bits=np.asarray(list(z)[:k],dtype=np.uint32)
    flags=(bits[:,None]>>np.arange(n,dtype=np.uint32))&1
    output=np.bitwise_or.reduce(flags<<ids,axis=1)
    return output,m


def distance(c,u):
    v=[c.outputs[u][i] for i in indices(c.active[u])]
    q=np.array([[2.*(a^b).bit_count()/(1<<c.d)-1. for a in v] for b in v],dtype=np.float32)
    np.fill_diagonal(q,0)
    return q[None]


def propose(c,net,width,budget,seed,lib):
    if c.root.bit_count()<2:return solve(c,'neutral',lib=lib)
    initial=time.process_time()
    q=Search(c,'neutral',lib,budget=10000000)
    q.rule='descent' if net is not None else 'correlation'
    rng=np.random.default_rng(seed)
    fields=ranks(net,c) if net is not None else None
    moved=0
    for u in q.domains:
        if u in c.splits and u!=c.root and c.active[u].bit_count()>1:
            matrix=fields[u][1] if fields is not None else distance(c,u)
            q.domains[u],m=bank(matrix,c.active[u],budget,width,rng)
            moved+=m
    inference=time.process_time()-initial
    info=q.solve()
    expr=c.materialize(q.policy,lib)
    info.update(cpu=time.process_time()-initial,inference=inference,moves=moved,
                width=width,starts=budget)
    return expr,info


def test():
    rng=np.random.default_rng(7766)
    checks=Counter()
    for n in (1,2,3,4,5,7,8,9,11,16,22,27,30,31,32):
        for p in (1,2,5,7):
            for i in range(4):
                f=rng.normal(size=(p,n,n)).astype(np.float32)
                f=(f+f.transpose(0,2,1))*(1.-np.eye(n,dtype=np.float32)[None])/n
                m=(1<<n)-1
                start=rng.integers(0,1<<n,size=20,dtype=np.uint32)
                for reps in (0,1,n*12):
                    z,w,moves=update(f,start,reps)
                    require(not (z&1).any(),'bad complement representative')
                    def true(s):return energy((0.,f.astype(np.float64)),spins(m,s).astype(np.float64))
                    value=true(z)
                    old=true(start)
                    off=.5*(f.astype(np.float64)[1:]**2).sum((1,2))
                    ref=w-off[::2].sum()+off[1::2].sum()
                    require(np.max(abs(ref-value))<1.e-8 and np.max(value-old)<1.e-8,'cost drift')
                    if reps:
                        v=start if reps==1 else z
                        y=v[:,None]^(np.uint32(1)<<np.arange(n,dtype=np.uint32))
                        best=true(y.flatten()).reshape(len(z),n).min(1)
                        require(np.max(value-best)<1e-8,'missed neighbor')
                        if reps==1:require(np.max(abs(value-np.minimum(best,old)))<1e-8,'wrong move')
                    checks.update(states=len(z),moves=moves)
    print('PASS',dict(checks))


if __name__=='__main__':test()


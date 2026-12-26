"""Differentiable area supervision over complete programs. CPU, first-order."""
from functools import lru_cache
import ctypes as C
from actions import np, INV, HERE, check


@lru_cache(None)
def native():
    lib=C.CDLL(str(HERE/'_demand.so'))
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    lib.demand.argtypes=[C.c_int,C.c_int,i,i,C.c_int,C.c_int,i,d,d,d,d]
    lib.demand.restype=C.c_int
    return lib


def evaluate(s,p):
    n=s.a.n
    m=s.a.count
    check(s.offset.shape==(n+1,) and s.out.ndim==1 and s.ops.shape==(m,9)
          and p.shape==(m,),'shape')
    cost=np.empty(1,'d')
    live=np.empty((n,3),'d')
    grad=np.empty(m,'d')
    ok=native().demand(n,m,s.offset,s.ops,INV,len(s.out),s.out,
                       np.ascontiguousarray(p,dtype='d'),cost,live,grad)
    check(ok==1 and np.isfinite(grad).all(),'cost propagation')
    return cost[0],grad,live


def normalize(s,v):
    # Compute in double precision as edge groups may be large.
    y=v.astype('d')
    spans=s.offset[1:-1]
    maxima=np.maximum.reduceat(y,spans)
    y=np.exp(y-maxima[s.owner-1])
    return y/np.add.reduceat(y,spans)[s.owner-1]


def propagate(s,v):
    p=normalize(s,v)
    cost,g,live=evaluate(s,p)
    baseline=np.add.reduceat(g*p,s.offset[1:-1])
    return cost,p*(g-baseline[s.owner-1]),live


def price(z,schedules,temp=1.):
    """Inject exact first derivatives of the smooth surrogate, per circuit.

    Normalize by seed area. Disjoint graphs have separate softmax domains.
    Temperature scaling is differentiated. Curvature is not exposed.
    """
    import torch
    check(temp>0 and z.device.type=='cpu' and z.ndim==1,'price domain')
    arr=z.detach().numpy().astype('d')/temp
    gradients=np.empty_like(arr)
    pos=0
    value=0.
    for s,base in schedules:
        end=pos+s.a.count
        cur,deriv,_=propagate(s,arr[pos:end])
        weight=1./max(1,base)/len(schedules)
        value+=cur*weight
        gradients[pos:end]=deriv*(weight/temp)
        pos=end
    check(pos==len(arr),'batch layout')
    return z.new_tensor(value)+torch.dot(z-z.detach(),torch.from_numpy(gradients).to(z.dtype))


def python_cost(s,p):
    # Slow reference with explicit union of alternatives of one consumer.
    missing=np.ones((s.a.n,3))
    for lit in s.out:
        if lit>=2:missing[lit//2,[lit%2,2]]=0
    area=0.
    for i in reversed(range(1,s.a.n)):
        live=1.-missing[i]
        demand={}
        for k in range(s.offset[i],s.offset[i+1]):
            phase,cost,arity,*pins=s.ops[k].tolist()
            area+=p[k]*(cost*live[2]+INV*live[1-phase])
            events={(x//2,y) for x in pins[:arity] if x>=2 for y in (x%2,2)}
            for event in events:demand[event]=demand.get(event,0.)+p[k]
        for event,prob in demand.items():missing[event]*=1.-live[2]*prob
    return area,1.-missing


def test(path,size,seed):
    import sys
    sys.path.insert(0,str(HERE))
    from generative import recover, torch
    from compare import corpus
    from types import SimpleNamespace as NS
    import json
    rng=np.random.default_rng(seed)
    hard=diff=checks=0
    worst=0.
    rows=corpus(path,'fit')[0][:size]
    torch.set_num_threads(1)
    # Duplicate pin, opposing phases, certain fanout, constant and repeated roots.
    s=NS(a=NS(n=4,count=5),offset=np.array([0,0,1,3,5],np.int32),
         out=np.array([6,6,0,1,4],np.int32),
         owner=np.array([1,2,2,3,3]),
         ops=np.array([[0,0,0,0,0,0,0,0,0],[1,6,2,2,2,0,0,0,0],
                       [0,2,1,3,0,0,0,0,0],[1,4,3,5,4,2,0,0,0],
                       [0,1,1,4,0,0,0,0,0]],np.int32))
    batch=[]
    for j in range(-1,len(rows)):
        if j>=0:
            s=recover(rows[j][2])
            for sel in (s.seed,s.greedy,s.goal,rng.integers(np.maximum(1,np.diff(s.offset)))):
                p=np.zeros(s.a.count,'d')
                p[s.pack(sel)[1:]]=1.
                actual,_,_,counts=s.update(sel)
                value,_,live=evaluate(s,p)
                check(value==actual and np.array_equal(live[1:,:2],(counts[2:]>0).reshape(-1,2)),
                      'one-hot charge mismatch')
                hard+=1
            if j<4:batch.append((s,s.update(s.seed)[0]))
        z=rng.normal(size=s.a.count)
        amount,g,live=propagate(s,z)
        area,events=python_cost(s,normalize(s,z))
        check(abs(area-amount)<1.e-7 and np.max(abs(live-events))<1.e-10,'soft reference')
        checks+=1
        for _ in range(5):
            vec=rng.normal(size=len(z))
            eps=1.e-5
            guess=(propagate(s,z+eps*vec)[0]-propagate(s,z-eps*vec)[0])/(2*eps)
            err=abs(np.dot(g,vec)-guess)/(1.+abs(guess))
            worst=max(err,worst)
            check(err<2.e-5,'wrong derivative')
            diff+=1
    z=torch.tensor(rng.normal(size=sum(k.a.count for k,_ in batch)),requires_grad=True)
    scalar=price(z,batch,.65)
    scalar.backward()
    d=torch.tensor(rng.normal(size=len(z)))
    estimate=(price(z+d*eps,batch,.65)-price(z-d*eps,batch,.65)).item()/(2*eps)
    check(abs(estimate-z.grad.dot(d).item())<1.e-6,'batch derivative')
    print(json.dumps(dict(circuits=size,hard=hard,soft=checks,directions=diff,
                          max_error=worst,seed=seed,autograd=True)))


if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('--size',type=int,default=64)
    p.add_argument('--seed',type=int,default=5861)
    a=p.parse_args()
    test(a.path,a.size,a.seed)

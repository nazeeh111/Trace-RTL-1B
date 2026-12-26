"""A piecewise-linear loss over actual implementations.

Every owner takes one category according to its shifted inverse CDF.
Rotate one shared coordinate around the circle. At each endpoint only
one instruction changes, so a reference-count update gives both the
next true cost and a threshold derivative. No independence assumption
between demands. This coupling is a design choice, not the expectation
under independently sampled actions.
"""
from fit import torch, np, Path, HERE, digest, check
from demand import normalize
from generative import recover, decode_scores
from compare import corpus
from functools import lru_cache
import ctypes as C
import json
import argparse
import learn

EPS=1.e-7


@lru_cache(None)
def native():
    lib=C.CDLL(str(HERE/'_paths.so'))
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    lib.integrate.argtypes=[C.c_int,C.c_int,i,i,C.c_int,C.c_int,i,d,d,d,d,i,i]
    lib.integrate.restype=C.c_int
    return lib


def integral(s,p,offset):
    from actions import INV
    n=s.a.n
    m=s.a.count
    check(s.offset.shape==(n+1,) and s.out.ndim==1 and s.ops.shape==(m,9)
          and p.shape==(m,) and offset.shape==(n,),'shape')
    cost=np.empty(1,'d')
    price=np.empty(1,np.int32)
    grad=np.empty(m,'d')
    winner=np.empty(n,np.int32)
    result=native().integrate(n,m,s.offset,s.ops,INV,len(s.out),s.out,
                 np.ascontiguousarray(p,dtype='d'),np.ascontiguousarray(offset,dtype='d'),
                 cost,grad,winner,price)
    check(result==1 and np.isfinite(cost[0]) and np.isfinite(grad).all(),'integration')
    return cost[0],grad,int(price[0]),winner-s.offset[:-1]


def moments(s,z,paths=2,seed=61):
    check(1<=paths<=128,'invalid number of paths')
    # Smoothing prevents numerical zero-width categories. Include its
    # derivative. The softmax domain is per unsigned signal.
    p=normalize(s,z)
    smooth=p*(1.-EPS)+EPS/np.diff(s.offset)[s.owner]
    rng=np.random.default_rng([seed,s.a.n,s.a.count])
    best=None
    value=0.
    deriv=np.zeros_like(p)
    for _ in range(paths):
        offset=rng.random(s.a.n)
        area,delta,cost,winner=integral(s,smooth,offset)
        if best is None or cost<best[0]:best=cost,winner
        value+=area
        deriv+=delta
    avg=np.add.reduceat(p*deriv,s.offset[1:-1])
    dz=(1.-EPS)*p*(deriv-avg[s.owner-1])
    return value/paths,dz/paths,*best


def expected(z,schedules,temp,paths,seed):
    check(temp>0 and z.device.type=='cpu' and z.ndim==1,'price domain')
    values=z.detach().numpy().astype('d')/temp
    pos=0
    gradient=np.empty(len(z),'d')
    objective=0.
    for s,base in schedules:
        end=pos+s.a.count
        area,g,_,_=moments(s,values[pos:end],paths,seed)
        scale=1./(len(schedules)*max(1,base))
        objective+=area*scale
        gradient[pos:end]=g*(scale/temp)
        pos=end
    check(pos==len(z),'batch layout')
    return z.new_tensor(objective)+torch.dot(z-z.detach(),torch.from_numpy(gradient).to(z.dtype))


def independent(s,p,offset):
    # Reconstruct each program with independent CDF lookups and use the
    # Python emitter's reachable-cell traversal. Only for small graphs.
    edges=[]
    groups=[]
    for i in range(1,s.a.n):
        a,b=s.offset[i:i+2]
        cdf=np.cumsum(p[a:b])
        cdf[-1]=1.
        groups.append(cdf)
        if len(cdf)>1:edges.extend(((cdf-offset[i])%1.).tolist())
    start=0.
    total=0.
    best=None
    count=0
    for end in sorted(edges+[1.]):
        if start==end:continue
        u=(start+end)*.5
        plan=[0]+[int(np.searchsorted(cdf,(u+offset[i])%1.,side='right'))
                   for i,cdf in enumerate(groups,1)]
        value=s.a.walk(plan)[0]
        total+=(end-start)*value
        if best is None or value<best:best=value
        start=end
        count+=1
    return total,best,count


def test(path,size):
    from actions import Network
    from cost import Schedule
    import random
    torch.set_num_threads(1)
    rng=np.random.default_rng(879)
    rnd=random.Random(763)
    worst=0.
    intervals=directions=0
    batch=[]
    for i in range(size):
        # A common downstream root, repeated demands, alternate phases
        # and direct PI uses exercise activation, deletion and inversion.
        net=[[1,2,3,4],[2,4],[]]
        for j in range(5,rnd.randrange(9,20)):
            b=rnd.randrange(1,j-1)
            op=rnd.choice(['AND2','NOR2','XOR2','NAND2','OR2','XNOR2'])+'_X1'
            net[2].append([op,j-1,b,j])
        net[1].extend([j,j,j-2,'0','1'])
        s=Schedule(Network(net))
        z=rng.normal(size=s.a.count)
        p=normalize(s,z)
        shift=rng.random(s.a.n)
        actual,grad,best,plan=integral(s,p,shift)
        ref,low,n=independent(s,p,shift)
        intervals+=n
        check(best==low==s.verify(plan) and abs(actual-ref)<1.e-7,'wrong path integral or best')
        if i<4:batch.append((s,actual))
        mean,dz,low,chosen=moments(s,z)
        check(low==s.verify(chosen) and mean>=low-1.e-6,'decoded program')
        for _ in range(3):
            v=rng.normal(size=len(z))
            # At exact ties the sorted sweep specifies one subgradient.
            # Stay in one differentiable region during finite differences.
            for eps in (1.e-5,1.e-6,1.e-7):
                numerical=(moments(s,z+eps*v)[0]-moments(s,z-eps*v)[0])/(2*eps)
                err=abs(dz.dot(v)-numerical)/(1.+abs(numerical))
                if err<1.e-5:break
            check(err<1.e-5,'threshold gradient')
            worst=max(worst,err)
            directions+=1
    z=torch.tensor(rng.normal(size=sum(s.a.count for s,_ in batch)),requires_grad=True)
    mean=expected(z,batch,.77,3,741)
    mean.backward()
    v=torch.tensor(rng.normal(size=len(z)))
    eps=1.e-7
    estimate=(expected(z+eps*v,batch,.77,3,741)-expected(z-eps*v,batch,.77,3,741))/(2*eps)
    check(abs(z.grad.dot(v).item()-estimate.item())<1.e-5,'autograd')
    cases=0
    for _,_,blob in corpus(path,'fit')[0][:size]:
        s=recover(blob)
        z=rng.normal(size=s.a.count)
        for scale in (1.,32.,0.):
            area,_,low,picks=moments(s,z*scale)
            check(low==s.update(picks)[0] and area>=low-1.e-6,'large-program replay')
            cases+=1
    print(json.dumps(dict(tiny=size,programs=intervals,derivatives=directions,max_error=worst,
                          realistic_replays=cases,autograd=True)))


def run(a):
    if a.test:
        test(a.data,a.test)
        return
    check(a.out is not None,'supply training directory')
    base=learn.identity
    learn.identity=lambda:dict(base(),**{k:digest(HERE/k) for k in ('paths.py','paths.cpp')})
    learn.price=lambda z,items,temp:expected(z,items,temp,a.paths,a.phase)
    learn.run(a)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',nargs='?',type=Path)
    p.add_argument('--objective',choices=('area','mixed'),default='mixed')
    p.add_argument('--model',choices=('graph','no-cost','independent'),default='graph')
    for name,value in dict(seed=643,width=32,steps=3,epochs=12,batch=12000,pause=-1,stop=1200,
                           ratio=3.,temp=.55,alpha=12.,lr=.0025,test=0,paths=2,phase=61).items():
        p.add_argument('--'+name,type=type(value),default=value)
    p.add_argument('--static',action='store_true')
    run(p.parse_args())

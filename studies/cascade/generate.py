"""Decode the continuous cost factors into fresh circuits. No measured pool."""
from channels import (inflate,ints,require,np,sha,raw,Path,view,code as channels)
from recourse import C,HERE,lru_cache
import math


def code():
    return sha(Path(__file__).read_bytes()+channels().encode()+(HERE/'synthesize.cpp').read_bytes())


@lru_cache(None)
def engine():
    ptr=np.ctypeslib.ndpointer
    i=ptr(dtype=np.int32,flags='C_CONTIGUOUS')
    d=ptr(dtype=np.float64,flags='C_CONTIGUOUS')
    fn=C.CDLL(str(HERE/'_synthesize.so')).synthesize
    fn.argtypes=[C.c_int]*4+[i]*5+[d]*3+[i]+[C.c_int]*5+[i,i,d]
    fn.restype=C.c_int
    return fn


def proxy(r,h=6):
    f=inflate(r)
    return f.local.astype(np.float64)*.266,np.zeros((f.m,h)),np.zeros((len(f.dep),h))


def predict(model,r):
    from potential import Space,torch
    with torch.no_grad():return model(Space([r])).array()


def energy(r,factors,plan):
    """Slow independent check of the native objective on one program."""
    f=inflate(r)
    f.plan(plan)
    cost,w,s=factors
    demand=np.zeros((f.n,w.shape[1]))
    active=f.out.copy()
    total=0.
    for i in range(f.n-1,-1,-1):
        if not active[i]:continue
        a=plan[i]
        z=demand[i]
        total+=cost[a]*(1.+w[a]@(z/(1.+np.abs(z))))
        for e in range(f.rows[a],f.rows[a+1]):
            active[f.dep[e]]+=1
            demand[f.dep[e]]+=s[e]
    return float(total)


def build(rec,factors,*,start=None,passes=1,steps=0,breadth=8,macro=True,pairs=True,
          limit=4096,check=False):
    f=inflate(rec)
    price,w,signals=[np.ascontiguousarray(x,np.float64) for x in factors]
    n,m,k=len(f.out),len(f.local),len(f.dep)
    rank=w.shape[1]
    cls=ints(rec['classes'])
    require(price.shape==(m,) and w.shape==(m,rank) and signals.shape==(k,rank)
            and cls.shape==(m,) and 1<=rank<=32,'factors')
    require(0<=steps<=128 and 0<limit<=1000000 and 0<=breadth<=128 and
            0<=passes<=32 and (start is not None)==(passes==0),'controls')
    # At least one pass constructs a new program. Zero passes evaluate
    # and optionally refine a seed program provided by the caller.
    if start is not None:
        f.plan(start)
        seed=ints(start)
    else:seed=np.zeros(n,np.int32)
    trace=np.empty((steps+1,n),np.int32)
    obj=np.empty(steps+1)
    info=np.zeros(6,np.int32)
    status=engine()(n,m,k,rank,*f.args()[3:],cls,price,w,signals,seed,passes,steps,breadth,
                    int(macro)+2*int(pairs),limit,trace,info,obj)
    require(status==0,'native builder failed '+str(status))
    count=int(info[1])+1
    require(1<=count<=steps+1 and info[0]<=limit,'budget')
    trace=trace[:count]
    obj=obj[:count]
    require(np.isfinite(obj).all() and (obj>0).all() and (np.diff(obj)<0).all(),'invalid cost')
    f.plan(trace[-1])
    if check:
        for plan,value in zip(trace,obj,strict=True):
            require(math.isclose(energy(rec,factors,plan),value,rel_tol=1.e-8),'energy discrepancy')
    record=dict(zip(('calls','moves','macro','pair','both_up','starts'),info.tolist(),strict=True),
                cost=obj.tolist())
    return trace,record


def materialize(c,r,net=None,**kwargs):
    f=inflate(r)
    factors=predict(net,r) if net else proxy(r)
    plans,log=build(r,factors,**kwargs)
    graph,summary=c.realize(f.plan(plans[-1]))
    return graph,dict(construction=summary,energy=log,trace=sha(plans.tobytes()))


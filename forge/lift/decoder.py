"""Batched best-first search over symbolic specifications, with finite budgets."""
from pathlib import Path
from functools import lru_cache
import ctypes as ct, heapq
import numpy as np
from algebra import Task,library,preimage,backtrack,finish,verify,basis

F=48
@lru_cache(None)
def load():
    so=ct.CDLL(str(Path(__file__).with_name('front.so').resolve()))
    so.expand.argtypes=[ct.c_int,ct.c_int,ct.c_uint32,ct.c_int]+[ct.c_void_p]*6+[ct.c_int]
    so.expand.restype=ct.c_int
    return so

@lru_cache(None)
def instructions():
    # All steps close under output complementation. Therefore we only
    # need one representative of each pair related by inverting y.
    ops=library(3)
    def keep(op):
        table=set(op.table)
        for other in ops:
            if (other.cost,other.mask)>=(op.cost,op.mask):continue
            swapped={k>>2|((k&3)<<2) for k in other.table}
            if table.issubset(swapped):return False
        return True
    return tuple(o for o in ops if keep(o))

@lru_cache(None)
def choices(n):
    ops=instructions()
    tokens=tuple((i,j) for i,o in enumerate(ops) for j in range(n if o.consumes else 1))
    actions=np.asarray([(j,ops[i].mask,ops[i].cost) for i,j in tokens],np.uint32)
    return tokens,actions

def pack(modes):
    out=np.empty((len(modes),33),np.uint64)
    for i,row in enumerate(modes):
        if not 1<=len(row)<=32:raise ValueError('too many cubes')
        out[i,0]=len(row)
        out[i,1:1+len(row)]=[a|(b<<32) for a,b in row]
    return out

def expand(task,modes,ceiling=500):
    if len(modes)>32 or task.mask.bit_length()>32 or len(task.divisors)>32:raise ValueError('overwide state')
    x=np.array(task.divisors,np.uint32)
    _,actions=choices(len(x))
    n=len(actions)
    state=pack(modes)
    ids=np.empty(n,np.uint64)
    features=np.zeros((n+1,F),np.float32)
    labels=np.empty((n,2),np.int32)
    k=load().expand(len(modes),len(x),task.mask,n,*(v.ctypes.data for v in (x,actions,state,ids,features,labels)),ceiling)
    if k<0:raise ValueError(f'invalid batch {k}')
    # The compiled order is nondecreasing cost, so the first occurrence
    # of an identical residual is always a least-cost path from this state.
    idx=np.unique(ids[:k],return_index=True)[1]
    idx.sort()
    return ids[idx],labels[idx,0],features[idx+1],labels[idx,1].astype(bool),features[0]

def apply(task,state,t):
    i,j=choices(len(task.divisors))[0][t]
    return preimage(state,instructions()[i].table,task.divisors[j],task.mask)

def analytic(x):
    # Obligations that no divisor satisfies, pairwise conflicts, and
    # distance from a common word. All terms refer to the residual alone.
    return (10+13*(x[:,2]*4)**.5+13*x[:,40]+8*x[:,39]+10*x[:,42]+
            11*(1-x[:,34])+12*x[:,22]+9*(1-x[:,25])-10*x[:,15])

def search(task,policy=None,*,limit=24,ceiling=110,weight=1.5,seed=33,trace=False,perturb=0.,breadth=24):
    root=task.spec()
    n=len(task.divisors)
    ops=instructions()
    tokens,code=choices(n)
    terminal=finish(task,root)
    if terminal is not None:return dict(cost=0,expanded=0,first=0,plan=backtrack(task,ops,[],terminal),path=[])
    hist=[]
    open_=[(0.,0,0,None,root,(),())]
    rng=np.random.default_rng(seed)
    best=None
    trial=0;expanded=0;first=None;complete_at=0;visited=0
    pending={}
    while open_ and expanded<limit:
        p,_,cost,stamp,args,prefix,links=heapq.heappop(open_)
        if cost+10>ceiling:continue
        if stamp is not None:
            if pending.get(stamp,1e12)<cost:continue
            parent,t=args
            state=apply(task,parent,t)
        else:state=args
        ids,labels,y,hit,x=expand(task,state,ceiling-cost)
        expanded+=1;visited+=len(ids)
        costs=code[labels,2].astype(np.float32)
        index=len(hist)
        if trace:hist.append((x,y,costs,hit))
        if hit.any():
            j=int(np.argmax(hit))
            t=int(labels[j])
            last=apply(task,state,t)
            end=finish(task,last)
            if end is None:raise ValueError('terminal mismatch')
            path=prefix+(tokens[t],)
            value=cost+int(costs[j])
            decoded=backtrack(task,ops,path,end)
            if first is None:first=value
            ceiling=value-1
            best=(value,decoded,path,links+((index,j),))
            complete_at=expanded
        if cost+20>ceiling:continue
        if policy is None:estimate=analytic(y)
        elif isinstance(policy,str):
            if policy=='uniform':estimate=np.zeros(len(y))
            elif policy=='random':estimate=rng.random(len(y))*40
            else:raise ValueError('unknown model')
        else:estimate=policy(x,y,costs)
        if perturb:estimate=estimate-perturb*rng.gumbel(size=len(estimate))
        score=cost+costs+weight*estimate
        added=0
        for idx in np.argsort(score,kind='stable'):
            c=cost+int(costs[idx])
            if hit[idx] or c+10>ceiling:continue
            key=int(ids[idx])
            if pending.get(key,1e12)<=c:continue
            t=int(labels[idx])
            trial+=1
            pending[key]=c
            heapq.heappush(open_,(float(score[idx]),trial,c,key,(state,t),prefix+(tokens[t],),links+((index,int(idx)),)))
            added+=1
            if added>=breadth:break
    value,plan,path,route=best or (None,None,None,None)
    data=dict(cost=value,first=first,expanded=expanded,complete_at=complete_at,generated=visited,plan=plan,path=path)
    if trace and route:data['samples']=[(*hist[i],j) for i,j in route]
    return data

def example(n,funcs,extra=()):
    x=basis(n)
    return Task(x+tuple(extra),(1<<(1<<n))-1,tuple(funcs))

if __name__=='__main__':
    import time
    for task in [example(3,[0,102,136,150,170,238],[102,136]),example(3,[0,150,170,204],[102]),
                 example(2,range(16)),example(4,basis(4)+(0,))]:
        t=time.process_time()
        print('target',task.targets)
        for name in [None,'uniform','random']:
            r=search(task,name,limit=80)
            print(name,r,round(time.process_time()-t,3),flush=True)

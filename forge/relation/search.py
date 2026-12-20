"""Policy-guided invention of a shared program for both outputs."""
from dataclasses import dataclass
from functools import lru_cache
from collections import defaultdict
from pathlib import Path
import ctypes as ct
import numpy as np
from specification import Solution,signed,step,Problem,residual,parts
from network_joint import score,obtain,measure,pack,torch

@lru_cache(None)
def native():
    lib=ct.CDLL(str(Path(__file__).resolve().with_name('terminal.so')))
    lib.complete_pair.argtypes=[ct.c_int]*3+[ct.c_void_p]*2
    lib.complete_pair.restype=ct.c_int
    return lib

def terminal(batch):
    n=len(batch[0][0])
    length=max((p.mask.bit_length()+63)//64 for x,p in batch)
    if any(len(x)!=n for x,p in batch):raise ValueError('batch')
    data=pack((item for x,p in batch for item in (*p.allowed,*x)),length)
    if data.shape!=(len(batch)*(n+4),length):raise ValueError('features')
    out=np.zeros((len(batch),5),np.int32)
    if native().complete_pair(len(batch),n,length,data.ctypes.data,out.ctypes.data)!=1:raise ValueError('bounds')
    return out.tolist()

def restricted(p,goal,variant):
    if variant=='joint':return p
    a,b=goal
    if variant=='exact':return Problem(p.inputs,parts(a,b,p.mask),p.mask)
    if variant=='individual':
        # A simultaneous update must be valid and so must each move when
        # the partner keeps its present function. Conjoining both unary
        # tests alone would incorrectly admit conflicting replacements.
        r,s,t,u=p.allowed
        okx=residual((r,t,s,u),b)
        oky=residual(p.allowed,a)
        valid=tuple(v&okx[i&1]&oky[i>>1] for i,v in enumerate(p.allowed))
        return Problem(p.inputs,valid,p.mask)
    raise ValueError(variant)

@dataclass
class State:
    index:int
    x:tuple
    gates:tuple
    logp:float

def decode(tasks,bounds,model,beam=4,seed=829,extra=0,limit=6):
    if len(tasks)!=len(bounds) or not 1<=beam<=32 or not 2<=limit<=14:raise ValueError('search bounds')
    rng=np.random.default_rng(seed)
    solutions=[{} for t in tasks]
    first={}
    visit=[0]*len(tasks)
    extra=min(2,max(0,extra))
    def store(s,x):
        i,j,k,a,b=x
        gates=s.gates+(((i,j,k),) if k>=0 else ())
        p=tasks[s.index]
        sol=Solution(gates,(a,b)).prune(len(p.inputs)).verify(p)
        solutions[s.index].setdefault(sol,s.logp)
        first.setdefault(s.index,len(s.gates))
    active=[State(i,p.inputs,(),0.) for i,p in enumerate(tasks)]
    while active:
        grouped=defaultdict(list)
        for state in active:grouped[len(state.x)].append(state)
        active=[]
        for n,group in grouped.items():
            batches=[(s.x,tasks[s.index]) for s in group]
            plans=terminal(batches)
            for s,plan in zip(group,plans):
                if plan[2]>=-1 and len(s.gates)+int(plan[2]>=0)<=bounds[s.index]:store(s,plan)
            pending=[s for s,plan in zip(group,plans)
                     if len(s.gates)+1<min(limit,bounds[s.index]) and
                        len(s.gates)<first.get(s.index,999)+extra and plan[2]<-1]
            if not pending:continue
            inputs=[(s.x,tasks[s.index]) for s in pending]
            logits=score(inputs,model,rng)
            choices=defaultdict(dict)
            for s,row in zip(pending,logits):
                t=s.index
                visit[t]+=1
                m=tasks[t].mask
                existing={0,*(signed(v,m) for v in s.x)}
                pool=choices[t]
                added=0
                for ix in np.argsort(-row,kind='stable'):
                    if row[ix]<-1000:break
                    pos,k=divmod(int(ix),5)
                    a,b=divmod(pos,n)
                    if a>=b:continue
                    v=step(a,b,k,s.x,m)
                    key=signed(v,m)
                    if key in existing:continue
                    ident=frozenset(existing|{key})
                    value=s.logp+float(row[ix])
                    if ident not in pool or pool[ident].logp<value:
                        pool[ident]=State(t,s.x+(v,),s.gates+((a,b,k),),value)
                    added+=1
                    if added>=beam+1:break
            for t,options in choices.items():
                active.extend(sorted(options.values(),key=lambda s:-s.logp)[:beam])
    return [[s for s in sorted(answers,key=lambda s:(s.charge(),-answers[s],s.gates,s.roots))]
            for answers in solutions],visit

def configure(path):
    # c1+MODEL drops both operands when legal. c2+MODEL may also
    # discard one input. c0+MODEL scores legality without discarding.
    if len(path)>=4 and path[0]=='c' and path[1] in '012' and path[2]=='+':
        child=path[3:]
        return ('contract',int(path[1]),child if child=='contract' else obtain(child))
    return obtain(path)

def solve(requests,model,*,batch=96,**kw):
    if isinstance(model,tuple) and model[0]=='contract':
        from shrink import solve as reduce
        return reduce(requests,model[2],batch=batch,policy=model[1],**kw)
    if not 1<=batch<=512:raise ValueError('batch')
    results=[];visits=[]
    for start in range(0,len(requests),batch):
        tasks,cost=zip(*requests[start:start+batch])
        rows,counts=decode(tasks,cost,model,**kw)
        results.extend(rows)
        visits.extend(counts)
    return results,visits

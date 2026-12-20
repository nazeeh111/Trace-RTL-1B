"""Exact column compatibility, combined with a learned joint gate distribution.

A double contraction keeps the new gate and discards both operands. All
rows that can no longer be distinguished must still admit at least one
common two-bit output. A nonempty intersection for every PAIR of rows
is insufficient. The checker intersects the whole equivalence class.
"""
from search import native,pack,torch,ct,Path,lru_cache,score,terminal
from specification import Solution,step,signed
from dataclasses import dataclass
from collections import defaultdict
import numpy as np

@lru_cache(None)
def contracts():
    lib=ct.CDLL(str(Path(__file__).with_name('contract.so').resolve()))
    lib.contract_pair.argtypes=[ct.c_int]*3+[ct.c_void_p]*2
    lib.contract_pair.restype=ct.c_int
    return lib

def compatible(batch):
    n=len(batch[0][0])
    length=max((p.mask.bit_length()+63)//64 for x,p in batch)
    if not 2<=n<=24 or any(len(x)!=n for x,p in batch):raise ValueError('dimensions')
    data=pack((item for x,p in batch for item in (*p.allowed,*x)),length)
    vals=np.zeros((len(batch),n,n,5,5),np.float32)
    if data.shape!=(len(batch)*(n+4),length):raise ValueError('features')
    if contracts().contract_pair(len(batch),n,length,data.ctypes.data,vals.ctypes.data)!=1:
        raise ArithmeticError('unsatisfiable contraction')
    return vals.reshape(len(batch),n*n*5,5)

def oracle(batch,model,rng,bonus):
    feature=compatible(batch)
    both,left,right,cost,sep=feature.transpose(2,0,1)
    mask=np.minimum(left,right)
    fit=(1.9*(both==0)-3*both+1.*(mask==0)-2*mask+.5*sep-.2*cost).astype(np.float32)
    n=len(batch[0][0])
    if hasattr(model,'predict'):
        # The conditional network already includes the compatibility prior.
        z=np.concatenate([model.predict(batch[i:i+64]) for i in range(0,len(batch),64)])
    elif model=='contract':
        z=fit*2
    else:
        z=score(batch,model,rng)+fit*bonus
    z.reshape(len(batch),n,n,5)[:,*np.tril_indices(n),:]=-1.e4
    logits=torch.from_numpy(z).log_softmax(1).numpy()
    return logits,feature

@dataclass
class Work:
    idx:int
    live:tuple
    x:tuple
    gates:tuple
    logp:float

def finish_state(s,plan,p):
    i,j,k,a,b=plan
    gates=s.gates
    live=s.live
    if k>=0:
        live=live+(len(p.inputs)+len(gates),)
        gates=gates+((live[i],live[j],k),)
    def restore(r):return r if r<0 else 2*live[r>>1]+(r&1)
    return Solution(gates,(restore(a),restore(b))).prune(len(p.inputs)).verify(p)

def reduce_batch(tasks,bounds,model,beam=4,seed=829,extra=0,limit=7,bonus=.55,policy=1):
    if not 1<=beam<=32 or not 2<=limit<=14:raise ValueError('beam')
    rng=np.random.default_rng(seed)
    seen=[{} for _ in tasks]
    cost=[0]*len(tasks)
    first={}
    active=[Work(i,tuple(range(len(p.inputs))),p.inputs,(),0.) for i,p in enumerate(tasks)]
    while active:
        grouped=defaultdict(list)
        for s in active:grouped[len(s.x)].append(s)
        next_by_size=defaultdict(list)
        for n,rows in grouped.items():
            plans=terminal([(s.x,tasks[s.idx]) for s in rows])
            for s,t in zip(rows,plans):
                if t[2]>=-1:
                    sol=finish_state(s,t,tasks[s.idx])
                    if len(sol.gates)<=min(bounds[s.idx],limit):
                        seen[s.idx].setdefault(sol,s.logp)
                        first.setdefault(s.idx,len(s.gates))
                elif n>=2 and len(s.gates)+1<min(bounds[s.idx],limit):
                    next_by_size[n].append(s)
        choices=defaultdict(dict)
        for n,group in next_by_size.items():
            batch=[s for s in group if len(s.gates)<first.get(s.idx,999)+extra]
            if not batch:continue
            inputs=[(s.x,tasks[s.idx]) for s in batch]
            z,features=oracle(inputs,model,rng,bonus)
            for s,logits,feat in zip(batch,z,features):
                t=s.idx;cost[t]+=1
                p=tasks[t];m=p.mask
                used={0,*(signed(q,m) for q in s.x)}
                table=choices[t]
                pushes=0
                for v in np.argsort(-logits,kind='stable'):
                    if logits[v]<-1000:break
                    pair,k=divmod(int(v),5)
                    i,j=divmod(pair,n)
                    if i>=j:continue
                    y=step(i,j,k,s.x,m)
                    if signed(y,m) in used:continue
                    a,b,c,_,_=feat[v]
                    drop=set()
                    if policy>=1 and not a:drop={i,j}
                    elif policy>=2 and not (k==4 and policy<3):
                        if b==0<c:drop={i}
                        if c==0<b:drop={j}
                    inputs=tuple(x for h,x in enumerate(s.x) if h not in drop)+(y,)
                    live=tuple(x for h,x in enumerate(s.live) if h not in drop)+(len(p.inputs)+len(s.gates),)
                    token=frozenset(signed(q,m) for q in inputs)
                    value=s.logp+float(logits[v])
                    if token not in table or value>table[token].logp:
                        stepseq=s.gates+((s.live[i],s.live[j],k),)
                        table[token]=Work(t,live,inputs,stepseq,value)
                    pushes+=1
                    if pushes>=beam+2:break
        active=[]
        for table in choices.values():
            active.extend(sorted(table.values(),key=lambda s:-s.logp)[:beam])
    return [[s for s in sorted(row,key=lambda s:(s.charge(),-row[s],s.gates,s.roots))]
            for row in seen],cost

def solve(requests,model,*,batch=96,**kwargs):
    if not 1<=batch<=512:raise ValueError('batch')
    results=[];visits=[]
    for start in range(0,len(requests),batch):
        tasks,cost=zip(*requests[start:start+batch])
        rows,counts=reduce_batch(tasks,cost,model,**kwargs)
        results.extend(rows)
        visits.extend(counts)
    return results,visits


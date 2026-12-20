"""Learn a shared internal code for several output functions.

Ashenhurst-Curtis decomposition fixes a partition of the inputs. Two
assignments of the bound inputs are interchangeable exactly when all
output cofactors on the free inputs agree. Distinct codes may stand for
the same cofactor. Keep this freedom through joint action decoding.
"""
from specification import Problem,axes,Graph,ROOT
from shrink import solve as decode
from collections import Counter,defaultdict
from itertools import combinations,product
from functools import lru_cache
import hashlib,sys
import numpy as np
sys.path.append(str(ROOT/'order'))
from cofactors import records,solve,construct
from reorder import groups,table

@lru_cache(None)
def plans(n,b):
    """Indices of rows ordered by bound then free pin values."""
    partitions=[]
    def expand(cols):
        values=[0]
        for j in cols:values+=[v|(1<<j) for v in values]
        return np.array(values,np.int32)
    keys=[]
    for a in combinations(range(n),b):
        f=tuple(i for i in range(n) if i not in a)
        keys.append((a,f))
        partitions.append(expand(a)[:,None]+expand(f)[None,:])
    return tuple(keys),np.stack(partitions)

@lru_cache(None)
def alphabets(count):
    """Quotient the code assignments by independent sign and bit swaps."""
    if count==2:return ((0,1),)
    if count not in (3,4):raise ValueError('class count')
    choices=[]
    for z in product(range(count),repeat=4):
        if len(set(z))!=count:continue
        orbit=[tuple(z[j^mask] for j in order)
               for mask in range(4) for order in [(0,1,2,3),(0,2,1,3)]]
        if z==min(orbit):choices.append(z)
    return tuple(choices)

def partitions(n,outputs):
    """Inspect all disjoint cuts with three through six bound pins."""
    if not 4<=n<=9 or not 1<=len(outputs)<=24:raise ValueError('partition size')
    width=(1<<n)//8
    raw=np.frombuffer(b''.join(x.to_bytes(width,'little') for x in outputs),np.uint8)
    rows=np.unpackbits(raw,bitorder='little').reshape(len(outputs),1<<n).T
    for b in range(min(6,n-1),2,-1):
        names,index=plans(n,b)
        # Compare the entire signature. A hash collision is insufficient.
        obs=np.ascontiguousarray(rows[index])
        size=obs.shape[2]*obs.shape[3]
        keys=obs.reshape(-1,size).view(np.dtype((np.void,size))).reshape(len(names),1<<b)
        pending=np.ones(keys.shape,dtype=bool)
        codes=np.zeros(keys.shape,dtype=np.int8)
        representatives=[]
        for j in range(4):
            ref=pending.argmax(1)
            representatives.append(ref)
            equal=keys==keys[np.arange(len(names)),ref][:,None]
            codes[pending&equal]=j
            pending&=~equal
        for idx in np.flatnonzero(~pending.any(1)):
            tags=codes[idx]
            count=int(tags.max())+1
            if count<2:continue
            # A bound variable ignored by every output should be left
            # to its own support. It must not inflate apparent compression.
            if any(not np.any(t.reshape(-1,2,1<<j)[:,0]!=t.reshape(-1,2,1<<j)[:,1])
                   for t in [tags] for j in range(b)):continue
            bound,free=names[idx]
            buckets=[0]*count
            for z,key in enumerate(tags):buckets[int(key)]|=1<<z
            cof=[]
            for q in range(count):
                block=obs[idx,representatives[q][idx]].T
                bits=np.packbits(block,axis=1,bitorder='little')
                cof.append(tuple(int.from_bytes(t.tobytes(),'little') for t in bits))
            yield bound,free,tuple(buckets),tuple(cof)

def encodings(part):
    bound,free,bins,cof=part
    mask,x=axes(len(bound))
    for alphabet in alphabets(len(bins)):
        valid=tuple(bins[j] for j in alphabet)
        p=Problem(x,valid+(0,)*(4-len(valid)),mask)
        span=1<<len(free)
        right=tuple(sum(cof[label][j]<<(span*i) for i,label in enumerate(alphabet)) for j in range(len(cof[0])))
        yield p,right,(len(alphabet)-1).bit_length(),alphabet

def priority(part):
    bound,free,bins,cof=part
    different=sum(len({a[j] for a in cof})>1 for j in range(len(cof[0])))
    width=(len(bins)-1).bit_length()
    return (-(len(bound)-width)*different,-different,len(bins),bound)

@lru_cache(maxsize=1024)
def order(n,roots):
    cost,options=solve(records(n,roots,True))
    mask=0;seq=[]
    for _ in range(n):
        k=min((int(v),i) for i,v in enumerate(options[mask]) if v>=0)[1]
        seq.append(k);mask|=1<<k
    return tuple(seq)

def hard(p):
    # Give a deterministic encoder the best ordered cofactor graph among
    # assigning a whole class to any single one of its aliases.
    labels=defaultdict(list)
    for i,v in enumerate(p.allowed):
        if v:labels[v].append(i)
    for pick in product(*labels.values()):
        yield tuple(sum(v for v,id0 in zip(labels,pick) if id0>>k&1) for k in range(2))

def candidates(n,output,part,request,answer):
    bound,free,bins,cof=part
    p,right,width,alphabet=request
    decoder=order(len(free)+width,right)
    if answer=='diagram':available=hard(p)
    else:available=answer
    for solution in available:
        g=Graph(n)
        w=[2*j+2 for j in bound]
        if answer=='diagram':
            if not p.valid(*solution):raise ArithmeticError('encoder assignment')
            y=construct(g,w,solution,order(len(w),solution))
        else:
            y=solution.verify(p).emit(g,w)
        raw=[2*j+2 for j in free]+list(y[:width])
        out=construct(g,raw,right,decoder)
        _,_,actual=g.tables(out+[2*j+2 for j in range(n)])
        if tuple(actual[:len(out)])!=tuple(output):raise ArithmeticError('wrong functional encoding')
        g.out=out
        yield g.prune()

def select(n,roots,maximum):
    ordered=sorted(partitions(n,roots),key=priority)
    # One proposal from each partition before additional encodings.
    all_cases=[]
    for i,part in enumerate(ordered[:maximum]):
        for j,spec in enumerate(encodings(part)):all_cases.append((j,i,part,spec))
    return [(part,spec) for _,_,part,spec in sorted(all_cases,key=lambda q:q[:2])[:maximum]]

def evaluate(cases,model,beam,limit):
    if model=='diagram':return ['diagram']*len(cases),[0]*len(cases)
    return decode([(p,limit) for p in cases],model,beam=beam,limit=limit)

def design(src,model,*,capacity=8,stages=0,sites=80,alternatives=8,beam=4,limit=7,growth=1.2):
    if not (4<=capacity<=9 and 0<=stages<=32 and 1<=sites<=512 and 1<=alternatives<=48
            and 1<=beam<=32 and 2<=limit<=12 and .3<=growth<=3.):raise ValueError('bounds')
    order.cache_clear()
    blocks,pins=groups(src,capacity,stages)
    stats=Counter(available=len(blocks),original=src.score()[0])
    active={};tasks={};queue=[]
    for leaves,keys in blocks:
        if len(tasks)>=sites:break
        first=max(leaves)
        eligible=[k for k in keys if k>first]
        if len(leaves)<4 or not eligible:continue
        leaves=tuple(sorted(set().union(*(pins[k] for k in eligible))))
        if len(leaves)<4:continue
        n=len(leaves)
        truth=[];old=set()
        for k in eligible:
            row,cost=table(src,pins[k],leaves,k)
            truth.append(row);old.update(cost)
        stats.update(considered=1)
        options=[]
        for part,spec in select(n,truth,alternatives):
            p=spec[0]
            if p not in tasks and len(tasks)>=sites:continue
            idx=tasks.setdefault(p,len(tasks))
            options.append((idx,part,spec))
        if options:queue.append((eligible,leaves,truth,len(old),options))
    if hasattr(model,'begin'):model.begin(list(tasks))
    plans_,counts=evaluate(list(tasks),model,beam,limit)
    stats.update(queries=len(tasks),expanded=sum(counts),solved=sum(bool(row) for row in plans_),
                 opportunities=len(queue),noncartesian=sum(not p.cartesian() for p in tasks))
    trace=hashlib.sha256()
    for roots,leaves,truth,size,options in queue:
        best=None
        for pos,part,spec in options:
            answer=plans_[pos]
            if not answer:continue
            for candidate in candidates(len(leaves),truth,part,spec,answer):
                area,level=candidate.score()
                metric=area+.36*level
                if best is None or metric<best[0]:best=(metric,candidate,part,spec)
                stats.update(programs=1)
        if best is None:continue
        _,candidate,part,spec=best
        new=candidate.score()[0]
        if new>growth*size:continue
        for k,v in zip(roots,candidate.out,strict=True):
            if k in active or min(roots)<=max(leaves):raise ArithmeticError('noncausal cut')
            active[k]=(candidate,v,leaves)
        trace.update(repr((roots,leaves,truth,part,spec[-1])).encode()+candidate.binary())
        stats.update(used=1,drivers=len(roots),shared=int(len(roots)>1),old=size,new=new,
                     relaxed=int(not spec[0].exact()),joint=int(not spec[0].cartesian()))
    result=Graph(src.n)
    mapped=[j*2 for j in range(src.n+1)];memo={}
    def read(v):return mapped[v>>1]^(v&1)
    for k,(a,b) in enumerate(src.gates[src.n+1:],src.n+1):
        if k in active:
            child,output,leaves=active[k]
            def emit(literal):
                i=literal>>1
                if i==0:return literal
                if i<=child.n:
                    j=leaves[i-1]
                    if j>=k:raise ArithmeticError('cycle')
                    return read(j*2)^(literal&1)
                tag=child,i
                if tag not in memo:
                    u,v=child.gates[i]
                    memo[tag]=result.AND(emit(u),emit(v))
                return memo[tag]^(literal&1)
            value=emit(output)
        else:value=result.AND(read(a),read(b))
        mapped.append(value)
    result.out=list(map(read,src.out))
    result=result.prune()
    return result,dict(stats,final=result.score()[0],digest=trace.hexdigest())

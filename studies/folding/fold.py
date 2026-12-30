"""Factor word operations by permuting result wires under a shared predicate.

An assignment matches two columns under opposite cofactors. The match
need not be a symmetry, or even save one switch. Emit all exceptions,
synthesize the residual word, and pay for the inverse permutation.
Predicates and permutations compose in opposite orders on the two sides.
"""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import sys,random,time,json
ROOT=Path(__file__).resolve().parent
SHARED=ROOT.parent/'steering'
sys.path.insert(0,str(SHARED))
from routing import (Graph,Table,layout,render,verify,emit,np,sha,check,raw,C)
from oracle import DP,revision
from tablegen import read,restore,create
from alternatives import summary,risk
from assembler import assign,signature


def code():return sha(Path(__file__).read_bytes()+revision().encode()+signature().encode())


def view(rows,pivot,change=0):
    m=rows.shape[0].bit_length()-1
    index=layout(m,1<<pivot,change)[2]
    return rows[index[:,0]],rows[index[:,1]]


def apply(g,keys,data,move):
    pivot,change,path=move
    k=len(keys)
    w=data.shape[1]
    check(type(pivot)==int and 0<=pivot<k and type(change)==int,'pivot')
    check(len(path)==w and all(type(x)==int for x in path) and sorted(path)==list(range(w)),'assignment')
    s=keys[pivot]
    a,b=view(data,pivot,change)
    rest=tuple(g.XOR(t,s) if change>>i&1 else t for i,t in enumerate(keys) if i!=pivot)
    # Each internal signal realizes a distinct pair of existing signals.
    # Graph hashes shared products, including those of exceptional pairs.
    z=np.array([[g.MUX(s,int(x),int(y)) for x,y in zip(u,v,strict=True)]
                for u,v in zip(a,b[:,path],strict=True)],np.int32)
    return rest,z,(s,tuple(int(x) for x in np.argsort(path)))


def realize(t,steps=(),tail=None):
    g=Graph(t.inputs+t.selectors)
    keys=tuple(2*(t.inputs+1+i) for i in range(t.selectors))
    data=t.data
    stack=[]
    activity=[]
    for op in steps:
        keys,data,item=apply(g,keys,data,op)
        stack.append(item)
        activity.append(len(g.gates)-g.n-1)
    if tail is None:tail=DP(data).best[1] if keys else ()
    if keys:ans=render(g,keys,data,tail)
    else:
        check(len(data)==1 and not tail,'tail')
        ans=data[0].tolist()
    # Inverse assignments apply on the way back out of the residual.
    for predicate,order in reversed(stack):
        ans=[g.MUX(predicate,v,ans[order[i]]) for i,v in enumerate(ans)]
    g.out=ans
    result=verify(t,g.prune())
    stats=summary(result)
    return result,dict(moves=steps,tail=tail,graph=sha(result.binary()),stats=stats,
                       intermediate=activity,price=risk(stats))


def replay(t,record):
    g,proof=realize(t,record['moves'],record['tail'])
    check(raw(proof)==raw(record),'different reconstruction')
    return g


def random_map(t,rng):
    result=[]
    for k in range(t.selectors,max(0,t.selectors-3),-1):
        p=rng.randrange(k)
        flip=(1<<k)-1-(1<<p) if rng.randrange(2) else 0
        q=list(range(t.width))
        rng.shuffle(q)
        result.append((p,flip,q))
    return result


def test():
    rng=random.Random(470)
    cases=0
    for n in range(1,7):
        for i in range(8):
            w=rng.randint(2,13)
            inp=rng.randint(2,22)
            data=np.array([[rng.randrange(2*inp+2) for _ in range(w)] for _ in range(1<<n)],np.int32)
            t=Table(n,inp,data)
            a=random_map(t,rng)
            g,v=realize(t,a)
            check(replay(t,json.loads(raw(v))).binary()==g.binary(),'inconsistent replay')
            try:realize(t,[(0,0,[0]*w)])
            except ValueError:pass
            else:raise AssertionError('assignment')
            g.out[0]^=1
            try:verify(t,g)
            except ValueError:pass
            else:raise AssertionError('wrong output')
            cases+=1
    print('passed',cases,'programs, bad assignments and complemented outputs')


if __name__=='__main__':test()

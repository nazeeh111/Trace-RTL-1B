"""Test sparse care sets, independent coordinate changes and solver parity."""
from programs import (Problem,compact,solve,Config,check,freeze,cpu,Counter,expanded,sys)
from terminals import Solution,search,Settings,empty
import random


def test(n,mask,rng):
    x=tuple(rng.getrandbits(256)&mask for _ in range(n))
    z=Solution(((0,n-1,4),(1,n,2),(0,n+1,3)),(2*n+3,2*n+4))
    initial=Problem(x,(mask,)*4,mask)
    a,b=z.run(initial)
    target=mask^(a|b),a&~b,b&~a,a&b
    extra=tuple(rng.getrandbits(256)&mask for _ in range(4))
    p=Problem(x,tuple(f|g for f,g in zip(target,extra,strict=True)),mask)
    q=compact(p)
    require=int(mask.bit_count())
    check(q.mask==(1<<require)-1 and compact(q) is q,'wrong compact domain')
    z.verify(p).verify(q)
    checks=0
    for i in range(18):
        ops=[]
        for j in range(rng.randrange(9)):
            u,v=sorted(rng.sample(range(n+j),2))
            ops.append((u,v,rng.randrange(5)))
        h=Solution(tuple(ops),tuple(rng.randrange(-2,2*(n+len(ops))) for _ in range(2)))
        x,y=h.run(p),h.run(q)
        check(p.valid(*x)==q.valid(*y),'changed feasibility')
        j=0
        for bit in range(mask.bit_length()):
            if not (mask>>bit)&1:continue
            check(all(a>>bit&1==b>>j&1 for a,b in zip(x,y,strict=True)),'changed value')
            j+=1
        checks+=1
    return p,q,checks


def exercise():
    t=cpu()
    rng=random.Random(8177)
    pairs=[]
    qs=[]
    total=0
    partial=0
    for idx in range(40):
        m=(1<<rng.randrange(1,257))-1 if not idx%5 else (
            1<<255 if idx==1 else rng.getrandbits(256)|1)
        p,q,d=test(2+idx%7,m,rng)
        pairs.append((p,5))
        qs.append((q,5))
        total+=d
        partial+=int(m!=q.mask)
    rows,effort,stats=solve(pairs,None,3,0,Config('default',12,32),None,1)
    pools,reference,count,_=search(qs,Settings(12,0,0,0,0,(0,1)),None,empty(),32,True)
    check(stats['compacted']==partial==32 and reference==rows and effort==count,'inconsistent witness')
    for idx,group in enumerate(pools):
        for z in group:z.verify(pairs[idx][0])
    print('relations',len(rows),'relabeled',partial,'random_programs',total,
        'replayed',sum(map(len,pools)),'total',stats,'cpu',cpu()-t)


if __name__=='__main__':
    freeze()
    exercise()

"""Compare projected relations to exhaustive synchronous completions."""
from support_drop import project,merge,masks,intervene
from random import Random
from itertools import product

def check():
    rng=Random(305)
    mask,axes=masks(2)
    tests=0
    for i,j in [(0,1),(1,0),(0,0),(1,1),(0,None),(None,1)]:
        full=[]
        for codes in product(range(4),repeat=4):
            if i is not None and any((v^codes[k^(1<<i)])&1 for k,v in enumerate(codes)):continue
            if j is not None and any((v^codes[k^(1<<j)])&2 for k,v in enumerate(codes)):continue
            full.append(tuple(sum(1<<t for t,k in enumerate(codes) if k==c) for c in range(4)))
        for _ in range(96):
            row=[rng.randrange(1,16) for _ in range(4)]
            table=tuple(sum(1<<t for t,k in enumerate(row) if (k>>c)&1) for c in range(4))
            expected=[0]*4
            for rule in full:
                if all(not (v&~q) for v,q in zip(rule,table)):
                    for c in range(4):expected[c]|=rule[c]
            actual=project(table,axes,i,j)
            # A second independent orbit may be infeasible. Such a projection
            # must be rejected globally, including its feasible partial rows.
            assert (actual if merge(actual)==mask else (0,)*4)==tuple(expected)
            tests+=1
    for n in range(1,9):
        m,axes=masks(n)
        for _ in range(24):
            x,y=rng.getrandbits(1<<n),rng.getrandbits(1<<n)
            old=m^(x|y),x&~y,y&~x,x&y
            for mode in ('square','single','point'):
                a,_=intervene(n,old,(x,y),mode=mode)
                assert a==old
                relax=tuple(v|rng.getrandbits(1<<n) for v in old)
                b,_=intervene(n,relax,(x,y),mode=mode)
                assert merge(b)==m and all(not (v&~q) for v,q in zip(b,relax))
                assert relax==old or any(q&~v for v,q in zip(b,old))
    print('Support restrictions agree on',tests,'exhaustive projections and 576 random interventions')

if __name__=='__main__':check()

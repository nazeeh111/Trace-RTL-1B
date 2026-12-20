"""Exhaustive cut emission, mixed-source choices and feedback-cycle rejection."""
from bundles import (generate,realize,closure,expand,library,Graph,axes,cell,inverter)
from unify import Arena
import random

def values(g):
    full=(1<<(1<<g.n))-1
    out=[0,*axes(g.n)]
    def get(x):return out[x>>1]^(full if x&1 else 0)
    for a,b in g.gates[g.n+1:]:out.append(get(a)&get(b))
    return [get(x) for x in g.out]

def check():
    count=0
    for (n,expected),slots in library().items():
        for cost,name,pins,h in slots:
            g=Graph(n)
            g.out=[cell(g,name,[p+2 for p in pins])]
            assert values(g)==[expected] and cost>0 and h>0
            count+=1
    assert count>=100
    choices={6:[inverter(6)],7:[inverter(7)]}
    try:closure([6],choices,{0,1,2,3,4,5})
    except ArithmeticError:pass
    else:raise AssertionError('cycle')
    rng=random.Random(782957)
    covered=0
    for rep in range(70):
        n=rng.randint(4,9)
        pool=Arena(n)
        try:
            x=list(range(2,2*n+2,2))
            # Complemented outputs, constants and connected multi-output sharing.
            terms=[rng.sample(x,4) for _ in range(5)]
            truth=None
            for i in range(4):
                g=Graph(n)
                g.out=[0,1,2,3]
                # abc appears as an output of both graphs. Graph 1 alone
                # owns the edge from abc into abcd. Only graph 2 derives
                # abc from bc, allowing a cross-graph cell on a,bc,d.
                a,b,c,d=x[:4]
                if i%2:
                    f=g.AND(a,g.AND(b,c))
                    h=g.AND(g.AND(a,b),g.AND(c,d))
                else:
                    f=g.AND(g.AND(a,b),c)
                    h=g.AND(f,d)
                g.out.extend([f,h])
                for group in terms:
                    a,b,c,d=group
                    shuf=group.copy()
                    rng.shuffle(shuf)
                    val=g.ALL(shuf)
                    g.out.extend([val,val^1,g.OR(g.AND(a,b),c),g.XOR(c,d),g.MUX(c,a,b)])
                g=g.prune()
                if truth is None:truth=values(g)
                assert truth==values(g) and pool.insert(g,'seed'+str(i))==len(g.out)
            new={(k,op) for k,v in pool.candidates.items() for op in v}
            proposed,stats=expand(pool,new,cap=24,neural=bool(rep%2))
            covered+=stats['mixed']
            for out,info in proposed:
                assert values(out)==truth and info['decoded'] and info['nominal']>0
        finally:pool.close()
    assert covered>0
    print(count,'cell/pin matches, 70 multi-output graphs,',covered,'cross-source patterns, feedback fault rejected')

if __name__=='__main__':check()

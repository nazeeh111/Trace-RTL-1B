"""Exhaustive products, coupling, end-to-end SAT checks and injected faults."""
from sheets import (Graph,axes,cover,project,relation,apply,equivalent,Lane,Cone,decoder,emit,plan)
import random
from itertools import product

def evaluate(g):
    mask,x=axes(g.n)
    signals=[0,*x]
    def lit(v):return signals[v>>1]^(mask if v&1 else 0)
    for a,b in g.gates[g.n+1:]:signals.append(lit(a)&lit(b))
    return tuple(lit(v) for v in g.out)

def mux(n):
    g=Graph(2+4*n)
    for i in range(n):
        u,v,x,y=(2*(3+4*i+j) for j in range(4))
        g.out.append(g.MUX(2,g.MUX(4,u,v),g.MUX(4,x,y)))
    return g

def check():
    import torch
    torch.set_num_threads(1)
    n=0
    # Private inputs occupy the low bits of the local truth table.
    for values in product(range(4),repeat=4):
        cost,terms=cover(1,values)
        q=Lane(Cone(4,frozenset((4,)),(1,2,3)),(2,3),(1,),0,values,terms,cost)
        project((q,),{})
        g=Graph(3)
        controls=decoder(g,[4,6],2,[c for d,c in terms],())
        g.out=[emit(g,{1:2},q,controls)]
        assert evaluate(g)==(sum(v<<(2*j) for j,v in enumerate(values)),)
        n+=1
    # At address zero, the two rectangles overlap and neither one is
    # individually essential. Turning off both loses private value one.
    lane=Lane(None,(2,3),(1,),0,(3,3,3,3),((2,7),(3,13),(1,15)),0)
    project([lane],{})
    p=relation([lane],7,13)
    assert p.valid(6,13) and p.valid(7,12) and not p.valid(6,12)
    try:project([lane],{7:6,13:12})
    except ArithmeticError:pass
    else:raise AssertionError('illegal joint change')
    for width in (4,7,12):
        g=mux(width)
        assert list(plan(g))
        h,stats=apply(g,('contract',1,'contract'))
        assert stats.get('banks') and h.score()[0]<g.score()[0] and equivalent(g,h),stats
        h.out[0]^=1
        assert not equivalent(g,h)
    rng=random.Random(6731)
    checked=0
    for i in range(64):
        g=Graph(8)
        items=[2*j for j in range(1,9)]
        for k in range(24):
            a,b,s=rng.sample(items,3)
            items.append(g.MUX(s,a,b) if k%4==0 else g.AND(a^(k&1),b^((k>>1)&1)))
        g.out=items[-8:]
        g=g.prune()
        h,stats=apply(g,None)
        assert evaluate(g)==evaluate(h)
        checked+=stats.get('banks',0)
    assert checked>0
    print(n,'exhaustive rectangle problems, 64 random graphs,',checked,'banks and three SAT faults')

if __name__=='__main__':check()


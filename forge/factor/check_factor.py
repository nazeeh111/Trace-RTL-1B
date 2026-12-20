"""Cross-check both teachers and test the real optimizer's reconstruction."""
from divide import draw,moves,native,oracle,signature,FOLDS,Overflow
from recompose import cover,concrete,Graph,synthesize
from incidence import Value,join,describe,torch
from itertools import product
import random

def answer(f,state,budget):
    try:return f(state,budget)
    except Overflow:return 'over'

def check():
    torch.manual_seed(2718)
    torch.set_num_threads(1)
    model=Value().eval()
    exact=overflow=signatures=0
    rng=random.Random(582)
    for cols in product([3,5,6,7],repeat=4):
        state=tuple(sorted(cols))
        assert native(state,200)==oracle(state,200)
        exact+=1
    for family in sum(FOLDS.values(),()):
        for i in range(16):
            s=draw(family,i)
            a=answer(oracle,s,250);b=answer(native,s,250)
            assert a==b
            if a=='over':overflow+=1
            else:exact+=1
            if not list(moves(s)):continue
            order=list(range(len(s)));rng.shuffle(order)
            r=[s[k] for k in order]
            assert signature(r)==signature(s)
            reflected=[int(bin(x)[2:].zfill(16)[::-1],2) for x in r]
            assert signature(s)==signature(reflected)
            u=list(moves(s))
            v=[(order.index(p),order.index(q),c) for p,q,c in u]
            v=[(min(i,j),max(i,j),c) for i,j,c in v]
            with torch.no_grad():
                before=model(*join([describe(s,u)]))
                together=model(*join([describe(s,u),describe(reflected)]))
                after=model(*join([describe(r,v)]))
            torch.testing.assert_close(before,after)
            torch.testing.assert_close(before,together[:len(before)])
            signatures+=1
    total=0
    for n in range(1,7):
        limit=1<<(1<<n)
        mask=limit-1
        pin=[(2+2*i,(mask//(1+(1<<(1<<i))))<<(1<<i)) for i in range(n)]
        for v in range(min(limit,256)):
            if n>3:v=rng.getrandbits(1<<n)
            order=list(range(n));rng.shuffle(order)
            cubes=cover(pin,mask,v,order)
            g=Graph(n)
            root,z=concrete(g,pin,cubes,mask)
            assert z==v
            total+=1
    applied=0
    for j in range(35):
        n=6+j%4
        g=Graph(n)
        for _ in range(42):
            a,b=rng.sample(range(1,len(g.gates)),2)
            rng.choice([g.AND,g.OR,g.XOR])(a*2+rng.randrange(2),b*2+rng.randrange(2))
        g.out=[rng.randrange(len(g.gates)*2) for _ in range(13)]
        g=g.prune()
        def values(h):
            m=(1<<(1<<n))-1
            truth=[0]+[(m//(1+(1<<(1<<i))))<<(1<<i) for i in range(n)]
            def read(v):return truth[v//2]^(m if v&1 else 0)
            for a,b in h.gates[n+1:]:truth.append(read(a)&read(b))
            return [read(v) for v in h.out]
        gold=values(g)
        for m in [0,1,2]:
            for policy in ['greedy','lookahead','equal']:
                h,stats=synthesize(g,policy,cover_mode=m)
                assert values(h)==gold
                applied+=stats.get('selected',0)
    assert applied and overflow and signatures
    print('matched exact',exact,'resource bounds',overflow,'symmetries',signatures,
           'covers',total,'rewrites',applied,'circuits',35*9)

if __name__=='__main__':check()

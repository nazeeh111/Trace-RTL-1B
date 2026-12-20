"""Independent checks on unreachable assignments and extracted programs."""
from crosscut import closure,Graph,expand,Counter,ROOT
from unify import Arena
from extract import realize,flow
from operand import Policy,torch
import random

def truth(g):
    extra=[2*k for k in range(1,g.n+1)]
    return g.tables(g.out+extra)[2][:len(g.out)]

def build(n,patterns,permutation):
    g=Graph(n)
    for raw in patterns:
        a,b,c,d,e=raw
        if permutation==0:
            v=g.AND(g.AND(a,b),g.OR(c,d))
        elif permutation==1:
            v=g.AND(a,g.OR(g.AND(b,c),g.AND(b,d)))
        else:
            v=g.AND(b,g.OR(g.AND(a,d),g.AND(a,c)))
        g.out.extend([g.XOR(v,e),g.AND(v,c^1),g.OR(v,d)])
    return g.prune()

def main():
    torch.set_num_threads(1)
    # Pin 3 is externally supplied, but also equals 1 AND 2. Enumerate
    # only the four possible assignments of the three-pin boundary.
    link={1:[(6,2,4),(8,2,7)]}
    sig,m=closure(link,[(2,170),(4,204),(6,240)],255,set())
    ok=sum(1<<i for i in range(8) if (i>>2)==int(i&3==3))
    assert m==ok and (sig[4]&m)==(170&~240&m)
    # Complemented representative, same invariant.
    _,z=closure({1:[(7,2,4)]},[(2,170),(4,204),(6,15)],255,set())
    assert z==m
    # Truncation can only keep extra assignments.
    _,z=closure(link,[(2,170),(4,204),(6,240)],255,{1})
    assert z&m==m
    rng=random.Random(2463)
    learned=Policy(ROOT/'weights/operand-early.safetensors',q8=True)
    count=Counter()
    for j in range(16):
        n=5+j%5
        patterns=[[2*k+rng.randint(0,1) for k in rng.sample(range(1,n+1),5)] for _ in range(4)]
        graphs=[build(n,patterns,k) for k in range(3)]
        ref=truth(graphs[0])
        assert all(truth(g)==ref for g in graphs)
        pool=Arena(n)
        try:
            for i,g in enumerate(graphs):assert pool.insert(g,str(i))==len(ref)
            for i,model in enumerate(['contract',learned] if j<3 else ['contract']):
                stats,new=expand(pool,graphs[i],pool.models[i],('contract',1,model),sites=16,borrow=3)
                assert stats.get('added',0)==len(new)
                count.update({k:v for k,v in stats.items() if k!='digest'})
                for rate in (.6,1.):
                    choices=flow(pool,rate)
                    result,bad=realize(pool,choices)
                    assert not bad and truth(result)==ref
                    count['extracted']+=1
                    count['selected']+=len(set(choices.items())&new)
        finally:pool.close()
    print(dict(count))
    assert count['new_choices'] and count['outside'] and count['solved']
if __name__=='__main__':main()

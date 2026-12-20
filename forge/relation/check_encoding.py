"""Test projection, coding, synthesis freedom and whole-graph composition."""
from encoding import (partitions,plans,alphabets,encodings,candidates,design,hard,
                      Graph,axes,np,product,ROOT)
from operand import Policy,torch
import random

def reference(n,ys,bound):
    free=tuple(j for j in range(n) if j not in bound)
    def spread(value,columns):return sum(((value>>i)&1)<<j for i,j in enumerate(columns))
    signatures={}
    tags=[]
    for x in range(1<<len(bound)):
        cofactor=tuple(sum((y>>(spread(x,bound)|spread(v,free))&1)<<v
                       for v in range(1<<len(free))) for y in ys)
        label=signatures.setdefault(cofactor,len(signatures))
        tags.append(label)
    groups=tuple(sum(1<<k for k,j in enumerate(tags) if j==i) for i in range(len(signatures)))
    return tuple(bound),free,groups,tuple(signatures)

def main():
    torch.set_num_threads(1)
    rng=random.Random(937)
    tested=alternatives=relaxed=0
    assert len(alphabets(2))==1 and len(alphabets(4))==3
    for n in range(4,10):
        mask,x=axes(n)
        inputs=[x[0]&x[1]&x[2],x[1]^x[2]]
        pairs=[((inputs[0]^x[-1]),(inputs[1]&x[-1])),(inputs[0]&x[-1],),
               ((x[0]^x[1]^x[2])^x[-1],(x[0]&x[1])^x[-1])]
        for roots in pairs:
            found=list(partitions(n,roots))
            assert found
            for part in rng.sample(found,min(4,len(found))):
                assert part==reference(n,roots,part[0])
                tested+=1
                for request in encodings(part):
                    p,right,w,a=request
                    relaxed+=int(not p.cartesian())
                    trials=list(candidates(n,roots,part,request,'diagram'))
                    assert len(trials)==sum(1 for _ in hard(p))
                    alternatives+=len(trials)
    assert relaxed>0
    model=Policy(ROOT/'weights'/'operand-early.safetensors')
    selected=0
    for n in range(5,10):
        g=Graph(n)
        z=[2*j+2 for j in range(n)]
        a,b,c,d,e=z[:5]
        t=g.AND(g.AND(a,b),c)
        g.out=[g.XOR(t,d),g.AND(e,t),g.MUX(t,d,e)]
        for j in range(27):
            i,k=rng.sample(z,2)
            z.append(rng.choice([g.AND,g.XOR,g.OR])(i^rng.randrange(2),k^rng.randrange(2)))
        g.out.extend(z[-3:]);g=g.prune()
        pins=[2*j+2 for j in range(n)]
        for method in ('diagram','contract',model):
            h,info=design(g,method,sites=14,limit=5,beam=2,capacity=min(8,n),growth=2.)
            assert g.tables(g.out+pins)==h.tables(h.out+pins)
            selected+=info.get('used',0)
    assert selected>0
    print('checked',tested,'cofactor matrices',alternatives,'realizations',relaxed,
          'non-Cartesian cases',selected,'complete subgraph changes')

if __name__=='__main__':main()

"""Independently execute every emitted action and alternative on small graphs."""
from invent import extend, catalogue, normalize, variants, pins, substitute, build
from actions import (Graph, Network, examples, cell, check, cpu, sys, INV, Path,
                     np, itertools)
from cost import Schedule
from check import net, table
import json


def main(n):
    t=cpu()
    rng=np.random.default_rng(9009)
    menus=0
    for size in (3,4):
        inputs=pins(size)
        mask=(1<<(1<<size))-1
        for goal,opts in catalogue(size,1).items():
            for value,which,inner,rest,outer in opts:
                mid=substitute(inner,[inputs[x] for x in which],mask)
                truth=substitute(outer,[mid]+[inputs[x] for x in rest],mask)
                check(truth==goal,'incorrect decomposition')
                menus+=1
    total=added=invented=choices=0
    for seed in range(n):
        source=net(71+seed,6+seed%16)
        base=Network(source)
        a=extend(base)[0]
        s=Schedule(a)
        # AIG literals need not agree structurally. Compare functions.
        def truth(trial):
            h=Graph(len(trial.input))
            ids=[2*j for j in range(h.n+1)]
            alternatives={}
            for j in range(h.n+1,trial.n):
                q=[]
                for r in trial.choices[j]:
                    check(all(0<=k<2*j for k in r.pins),'topological order')
                    q.append(cell(h,r.gate,[ids[k>>1]^(k&1) for k in r.pins])^r.phase)
                ids.append(q[0])
                alternatives[j]=q
            mask,_,values=h.tables([x for q in alternatives.values() for x in q]+[
                ids[k>>1]^(k&1) for k in trial.roots]+[2*j for j in range(1,h.n+1)])
            offset=0
            for q in alternatives.values():
                check(len(set(values[offset:offset+len(q)]))==1,'unverified alternative')
                offset+=len(q)
            return list(values[offset:offset+len(trial.roots)])
        expected=table(source)
        check(truth(base)==expected and truth(a)==expected,'incorrect expanded graph')
        for _ in range(6):
            p=rng.integers(np.maximum(1,np.diff(s.offset)))
            v=s.verify(p)
            c,_,real=a.walk(p,True)
            check(v==c and table(real)==expected,'false program')
            total+=1
        choices+=a.count
        added+=a.count-base.count
        invented+=len(a.aux)
    print(json.dumps(dict(networks=n,programs=total,actions=choices,added=added,aux=invented,
                          decompositions=menus,cpu=cpu()-t)))


if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 192)

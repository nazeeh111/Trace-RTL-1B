"""Exhaust all rows of actual internal edges, including unchosen alternatives."""
import observation as obs
from observation import (check,Path,Graph,torch,Counter,Program)
from specification import axes
from frontier_rtl import (Runner,crosscut,patch)
from unify import Arena
from study import abc
from extract import flow,realize
import random
import argparse


def circuit(seed):
    r=random.Random(seed)
    n=5+seed%4
    g=Graph(n)
    x=[2*j for j in range(1,n+1)]
    pool=x[:]
    for j in range(22+seed%9):
        a,b=r.sample(pool[-20:],2)
        u=a^r.randrange(2)
        v=b^r.randrange(2)
        h=g.XOR(u,v) if r.random()<.2 else g.AND(u,v)
        if h>=2:pool.append(h)
    g.out=pool[-3:]
    return g.prune()


def table(g):
    mask,cols=axes(g.n)
    signals=[0,*cols]
    def value(v):return signals[v>>1]^(mask if v&1 else 0)
    for x,y in g.gates[g.n+1:]:
        signals.append(value(x)&value(y))
    edges=0
    for k,options in getattr(g,'candidates',{}).items():
        for a,b,p in options:
            check(value(2*k+p)==(value(a)&value(b)),'invalid internal alternative')
            edges+=1
    return tuple(value(i) for i in g.out),edges


def run(a):
    torch.set_num_threads(1)
    net=Runner(a.policy)
    critic,_=obs.cost_model(a.critic)
    totals=Counter()
    for k in range(a.cases):
        g=circuit(k)
        spec=table(g)[0]
        pool=Arena(g.n)
        try:
            check(pool.insert(g,'original')==len(g.out),'source')
            if a.peer:
                other=abc(g,1)
                check(table(other)[0]==spec and pool.insert(other,'peer')==len(g.out),'peer')
            # Wrong observations cannot be used as replacements, even
            # when the number of input and output signals agrees.
            binding=crosscut.Binding(tuple(pool.out),tuple(range(2,2*g.n+1,2)),g.n,0,frozenset())
            g.out[0]^=1
            ok,unused=crosscut.install(pool,binding,Program(g),'negative')
            g.out[0]^=1
            check(not ok and spec==table(pool)[0],'mutant')
            net.stats=Counter()
            with patch.object(crosscut,'solve',net.decode):
                stats,moves=obs.expand(crosscut,pool,g,pool.models[0],('contract',1,net.policy),
                             sites=24,beam=4,limit=10,borrow=3*(k%2),depth=1+k%4,critic=critic)
            values,candidates=table(pool)
            check(values==spec and stats.get('aligned',0)==stats.get('tried',0),'unproved or changed')
            for price in (0.,1.,.5):
                result,cycle=realize(pool,flow(pool,price))
                check(not cycle and table(result)[0]==spec,'invalid graph')
            totals.update(cases=1,checks=candidates*(1<<g.n),new=len(moves),edges=candidates)
            totals.update({u:v for u,v in stats.items() if type(v) is int})
        finally:pool.close()
        if (k+1)%8==0:print(k+1,totals['edges'],totals['new'],totals['changed'])
    check(totals['new']>0 and totals['changed']>0,'insufficient examples')
    print(dict(totals))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--peer',action='store_true')
    p.add_argument('--cases',type=int,default=32)
    p.add_argument('--policy',default='cofactor@'+str(Path(__file__).parent/'results/cofactor/cells-663/best.safetensors'))
    p.add_argument('--critic',default='nominal')
    run(p.parse_args())

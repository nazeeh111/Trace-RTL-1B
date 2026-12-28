"""Exhaustive small-cofactor test and independent concrete simulation."""
from chain import (build,stride,choices,Graph,Chain,Stage,Counter,time,Universe,
                   require,tuples,full,Path,local)
from cofactor import variables,factor,primitives,Expr,realize,match,random
from check_cubes import split_code
from check_states import simulate
from buses import specifications,SPLIT,raw_chain,direct


def validate():
    tic=time.process_time()
    totals=Counter()
    gen=random.Random(877)
    for n in (1,2,3,4,5):
        mask,xs=variables(n)
        for q in primitives(n):
            g=Graph(n)
            g.out=[realize(g,list(range(2,2*n+1,2)),q,{})]
            y=sum(simulate(g,x)<<x for x in range(1<<n))
            require(y==q.mask,'term')
            totals.update(terms=1)
    for n in range(2,6):
        m,_=variables(n)
        for trial in range(300):
            a=gen.getrandbits(m.bit_length())
            b=gen.getrandbits(m.bit_length())&~a
            for i in range(n):
                q=factor((a,b),n,i)
                totals.update({q.kind:1})
    for index in range(16):
        for family in SPLIT['train']:
            params=specifications(family,index)
            c=raw_chain(*params)
            plans=[[full(m) for m in c.sizes],[split_code(m,gen) for m in c.sizes]]
            for seq in plans:
                first=None
                u=Universe(c.order,cap=200000)
                for mode in ('serial','hybrid','balanced','periodic','divide','sparse'):
                    q,z=build(c,seq,mode,block=4)
                    truth=u.load(q)
                    if first is None:first=truth
                    require(first==truth,'transport identity')
                    for _ in range(4):
                        word=gen.getrandbits(c.pins)
                        require(direct(params,word)==simulate(q,word),'independent simulation')
                    totals.update(implementations=1,sim=4,runs=len(z['runs']),spans=sum(
                        sum(v>1 for v in h['spans']) for h in z['runs']))
    require(totals['spans']>0,'no nontrivial summaries')
    print('PASS',dict(totals),round(time.process_time()-tic,3),flush=True)


if __name__=='__main__':validate()

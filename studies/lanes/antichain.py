"""Exact attainable envelopes for mode-dependent edge signs.

Group assignments that the same implementation can serve independently
for each mode. A cheaper implementation whose cube contains another
one can replace it under any consumer. This is exact for the additive
two-input formula library, which ignores the cost of shared controls.
"""
from treeplex import (np,raw,require,Counter,program,sha,Path,time,code as search,
                      library,Instance,analyze)
import ctypes as C
from functools import lru_cache


def code():
    p=Path(__file__)
    return sha(p.read_bytes()+p.with_suffix('.cpp').read_bytes()+search().encode())


@lru_cache(None)
def chart():
    op=C.CDLL(str(Path(__file__).with_name('_antichain.so'))).chart
    op.restype=C.c_int
    op.argtypes=[C.c_int]*4+[C.c_void_p]*7+[C.c_int]
    return op


@lru_cache(8)
def data(lib):
    seq=sorted(lib.bank,key=lambda s:(lib.known[s],-s.bit_count(),s))
    return np.array(seq,np.uint16),np.array([lib.known[t] for t in seq],np.uint8)


def plan(c,lib=None,limit=80000000):
    require(c.eligible and c.count<=32 and c.root.bit_count()>=2,'applicability')
    lib=lib or library()
    t=time.process_time()
    combs=sorted(c.terms,key=lambda x:x[0]|x[1])
    sets,costs=data(lib)
    active=np.array([c.active.get(i,0) for i in range(c.root+1)],np.uint32)
    bounds=np.array(combs,np.uint32)
    tables=np.array([[-1 if v is None else v for v in c.terms[k]] for k in combs],np.int8)
    out=np.zeros((c.d-1,6),np.uint32)
    info=np.zeros(5,np.uint64)
    n=chart()(c.count,c.root,len(combs),len(sets),
             *(a.ctypes.data for a in (active,bounds,tables,sets,costs,out,info)),limit)
    if n==-5:raise ValueError('cube budget')
    require(n==c.root.bit_count()-1,'failed chart '+str(n))
    trials,pairs,saved,cost,depth=info.tolist()
    policy={(u,z):(a,b,x,y) for u,z,a,b,x,y in out[:n].tolist()}
    path=c.trace(policy,lib)
    require(cost==sum(v['bill'] for v in path),'trace mismatch')
    return policy,dict(trace=path,cost=cost,depth=depth,decisions=saved,trials=trials,
                  pairs=pairs,method='antichain',cpu=time.process_time()-t)


def solve(c,lib=None):
    lib=lib or library()
    if c.root.bit_count()<2:return analyze(c,'neutral',lib)
    t=time.process_time()
    policy,notes=plan(c,lib)
    expr=c.materialize(policy,lib)
    notes.update(cpu=time.process_time()-t)
    return expr,notes


def test(a):
    from factorial import load,instance,get,connect,unpack,graph
    from stress import read,make
    lib=library()
    if a.oracle:
        import sqlite3
        db=sqlite3.connect(a.oracle.resolve().as_uri()+'?mode=ro',uri=True)
    book=load(a.book)
    for key in a.fold:
        scores=Counter()
        wide=key=='wide'
        rows=read(a.wide)['rows'] if wide else book['parts'][key]
        for j,r in enumerate(rows[:a.limit]):
            c=make(r) if wide else instance(r)
            if not wide and a.oracle:
                truth=get(db,key,j,r)
                y=truth['exact']
            elif not wide:_,y=analyze(c,'exact',lib,7500000)
            else:y=None
            expr,q=solve(c,lib)
            if y is not None:
                require(q['cost']==y['cost'],f'disagreement {key} {j} {q} {y}')
                scores.update(checked=1,same_depth=int(y['depth']==q['depth']),enumerated=y['trials'])
            if a.bits:graph(expr,c,r['width'])
            scores.update(total=1,cost=q['cost'],cpu=q['cpu'],trials=q['trials'],
                          pairs=q.get('pairs',0),saved=q['decisions'])
            if j==0 or (j+1)%128==0:print(key,j,dict(scores),flush=True)
        print('verified',key,dict(scores),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('--oracle',type=Path)
    p.add_argument('--wide',type=Path)
    p.add_argument('--fold',nargs='+',default=['selection'])
    p.add_argument('--limit',type=int,default=100000)
    p.add_argument('--bits',action='store_true')
    test(p.parse_args())


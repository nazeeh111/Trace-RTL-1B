"""Use a network to select one execution order for each program DAG.

The enumerator explores releases, surviving operand sets and signed
realizations. The priority of a primary operation is fixed before DFS.
Every returned witness, including a partial-horizon incumbent, goes
through function replay and a separate technology-mapping witness check.
"""
from pathlib import Path
import sys
import itertools
import random
import argparse
import time
import hashlib
import json
import gzip
from collections import defaultdict,Counter

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'expert'))
# Resolve the experiment's rollout before loading native cell bindings.
# The legacy relation package also contains a module named rollout.
import fast_policy
sys.path.insert(0,str(ROOT.parent/'expert'))
from dominance import (np,C,lru_cache,sha,check,truth_rows,contract,prices,axes,
                       parts,map_all,replay,Problem,Solution,synthesize,code as compare_code)
from write_audit import verify


def code():return sha(Path(__file__).read_bytes()+(ROOT/'ordered.cpp').read_bytes()+compare_code().encode())


@lru_cache(None)
def library():
    api=C.CDLL(str(ROOT/'_precedence.so'))
    arg=lambda t:np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS')
    api.scheduled_v2.argtypes=[C.c_int]*7+[C.c_uint64,C.c_uint64,arg(np.uint8),arg(np.float32),
                                            arg(np.int32),arg(np.int32),arg(np.uint64)]
    api.scheduled_v2.restype=C.c_int
    return api


def project(cases):
    n=len(cases[0].inputs)
    check(2<=n<=8 and all(len(p.inputs)==n for p in cases),'width')
    proj=[contract(p,p.inputs,False)[0] for p in cases]
    check(all(proj),'infeasible')
    return truth_rows(proj,n)


def schedule(rows,n,priority=None,*,cap=5000,limit=7,canonical=2,sweeps=True,monotone=False,nanos=0):
    b=len(rows)
    dimension=10*n*(n-1)
    check(0<cap<2**48 and 2<=n<=8 and 1<=b<=1024 and 0<=limit<=7 and
          rows.size==b*(1<<n),'solver settings')
    scores=np.zeros((b,dimension),np.float32) if priority is None else np.ascontiguousarray(
                priority,dtype=np.float32).reshape(b,dimension)
    status=np.empty((b,29),np.int32)
    stats=np.empty((b,12),np.uint64)
    check(library().scheduled_v2(b,n,limit,int(priority is not None),canonical,int(sweeps),
           int(monotone),cap,nanos,rows,scores,prices(),status,stats)==1,'solver')
    check((stats[:,0]<=cap).all() and (nanos>0 or not stats[:,11].any()) and
          np.array_equal(status[:,28]<limit,stats[:,10]>0),'cap')
    return status,stats


def unpack(row):
    d,q=map(int,row[:2])
    check(-1<=d<=7 and (d==-1)==(q==-1),'status')
    if d<0:return None
    return Solution(tuple(tuple(map(int,row[2+3*i:5+3*i])) for i in range(d)),tuple(map(int,row[23:25])))


def confirm(cases,status):
    check(len(cases)==len(status),'records')
    tasks=[]
    for p,row in zip(cases,status,strict=True):
        a=unpack(row)
        if a is None:continue
        n=len(p.inputs)
        a.verify(p)
        check(a.prune(n)==a,'unreferenced instruction')
        verify(p,a)
        if a.gates:
            i,j,k=a.gates[0]
            code=int(row[25])
            reads={r>>1 for r in a.roots if r>=0}
            reads.update(s for l,r,_ in a.gates[1:] for s in (l,r))
            needed=int(i in reads)+2*int(j in reads)
            check(code==4*(5*(i*(2*n-i-1)//2+j-i-1)+k)+needed,'inconsistent first action')
        else:check(row[25]==-1,'constant decision')
        tasks.append((p,a,int(row[1])))
    if tasks:
        pack=map_all([(len(p.inputs),a) for p,a,_ in tasks])
        for (p,a,v),item in zip(tasks,pack,strict=True):
            check(replay(p,a,item)==v,'incorrect charge')


def test():
    # Enumerate every pair of complete two-variable functions. Mix them
    # with arbitrary correlated specs that often have redundant inputs.
    start=time.process_time()
    rng=random.Random(4913)
    nr=np.random.default_rng(1987)
    metrics=Counter()
    for n,size,depth in ((2,120,3),(3,80,3),(4,60,3),(5,50,3),(6,20,4),(8,8,3)):
        mask,inputs=axes(n)
        batch=[]
        if n==2:
            batch+=[Problem(inputs,parts(i,j,mask),mask) for i in range(16) for j in range(16)]
        for _ in range(size):
            draws=[rng.randrange(1,16) for j in range(1<<n)]
            allowed=tuple(sum(((v>>i)&1)<<j for j,v in enumerate(draws)) for i in range(4))
            batch.append(Problem(inputs,allowed,mask))
        for j in range(16):
            m=n
            gates=[]
            for t in range(depth):
                l,r=sorted(rng.sample(range(m),2))
                gates.append((l,r,rng.randrange(5)))
                m+=1
            tmp=Problem(inputs,(mask,)*4,mask)
            a=Solution(tuple(gates),(2*(m-1),rng.randrange(-2,2*m)))
            batch.append(Problem(inputs,parts(*a.run(tmp),mask),mask))
        reference,_=synthesize(batch,depth,2500000,1500000)
        require=np.array([row[3] for row in reference])
        complete=np.array([row[4]==depth for row in reference])
        rows=project(batch)
        tests=[(None,2,True),(None,1,False)]
        for sym,layer in ((2,True),(2,False),(1,True),(0,False)):
            rank=nr.normal(size=(len(rows),10*n*(n-1))).astype(np.float32)
            tests.append((rank,sym,layer))
        for rank,sym,layer in tests:
            data,work=schedule(rows,n,rank,cap=2500000,limit=depth,canonical=sym,sweeps=layer)
            confirm(batch,data)
            both=complete&(data[:,28]==depth)
            check((require[both]==data[both,1]).all(),'different optimum')
            metrics.update(comparisons=int(both.sum()),trials=len(data),steps=int(work[:,0].sum()))
            small,truncated=schedule(rows,n,rank,cap=19,limit=depth,canonical=sym,sweeps=layer)
            confirm(batch,small)
            metrics.update(capped=len(small),cut=int(truncated[:,10].sum()))
        print('compared',n,len(batch),dict(metrics),round(time.process_time()-start,4),flush=True)
    check(metrics['comparisons']>3000 and metrics['cut']>0,'test coverage')


if __name__=='__main__':test()

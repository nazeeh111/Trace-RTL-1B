"""Rebind a deferred output to pairs of gates from a generated network.

Project the required ON and OFF sets through two candidate signals.
If two rows of one instruction collide while requiring different values,
that pair is unusable. For the others, solve an exact simultaneous cover
under the bounded two-input catalogue, without assigning unobserved
rows first. Controls are arbitrary functions of the instruction alone.
"""
from pathlib import Path
import sys,ctypes as C
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'closure'))
from commission import (Path,cpu,read,raw,sha,restore,library,arm,stamp,Counter,
     time,resource,require,reference,db_open,fetch,zlib,validate,outcome,argparse,gc,json,torch,
     Extended,code as base)
from complete_pair import (compile_queries,material,Demand,variable,scalar,semantic,
     parts,np,entries,space,inspect,composition,random)
from complete_pin import table,price,nibble,fill,product,lru_cache
from optimum import antichain
from dataclasses import replace
from itertools import permutations


def code():
    return sha(Path(__file__).read_bytes()+(HERE/'cover.cpp').read_bytes()+base().encode())


@lru_cache(1)
def solver():
    f=C.CDLL(str(HERE/'_cover.so')).covers
    f.argtypes=[C.c_int]*3+[C.c_void_p]*6
    f.restype=C.c_int
    return f


@lru_cache(2)
def catalogue(lib):
    bank,cost=antichain(lib)
    order=np.argsort(cost,kind='stable')
    return bank[order],cost[order]


def solve(lib,on,off,candidates):
    bank,cost=catalogue(lib)
    count,n=candidates.shape
    out=np.empty((count,count,n+1),dtype=np.int32)
    require(bank.dtype==np.uint16 and cost.dtype==np.int32 and
          on.dtype==off.dtype==candidates.dtype==np.uint8 and
          on.shape==off.shape==(n,) and cost.shape==bank.shape,'storage')
    args=(bank,cost,on,off,candidates,out)
    require(all(q.flags.c_contiguous for q in args),'noncontiguous')
    num=solver()(n,count,len(bank),*(x.ctypes.data for x in args))
    available=out[:,:,0]>=0
    require(num==available.sum() and num>=0,'cover engine rejected input')
    return out,available


def inverse(data,on,off):
    """Independent exhaustive reference, used only by the unit test."""
    a,b=data
    valid=0
    for f in range(16):
        t=sum((f>>((a>>i&1)+2*(b>>i&1))&1)<<i for i in range(4))
        if not ((on&~t)|(off&t)):valid|=1<<f
    return valid


def test(a):
    begin=cpu()
    lib=library()
    rng=np.random.default_rng(1480)
    z=Counter()
    bank,cost=catalogue(lib)
    print('codes',len(cost),flush=True)
    for i in range(a.count):
        # Form all three possibilities per data row, then perturb a
        # single required row to exercise the collision boundary.
        m=i%6
        n=1<<m
        rows=rng.integers(16,size=(6,n),dtype=np.uint8)
        rows[0]=10
        rows[1]=12
        mask=rng.integers(16,size=n,dtype=np.uint8)
        on=mask&rng.integers(16,size=n,dtype=np.uint8)
        off=mask^on
        out,ok=solve(lib,on,off,rows)
        for j,k in permutations(range(len(rows)),2):
            t=[inverse((int(x),int(y)),int(u),int(v))
               for x,y,u,v in zip(rows[j],rows[k],on,off,strict=True)]
            z['pairs']+=1
            require(ok[j,k]==all(t),'wrong collision test')
            if not ok[j,k]:continue
            z['works']+=1
            feasible=np.all(bank[:,None]&np.array(t,np.uint16),axis=1)
            need=cost[feasible].min()
            answer=out[j,k]
            require(cost[answer[0]]==need,'suboptimal two-input cover')
            require(all((int(bank[answer[0]])&d)>>int(f)&1 for f,d in zip(answer[1:],t,strict=True)),
                    'invalid table')
        require(ok[0,1],'primary inputs')
    print(dict(z),round(cpu()-begin,3),flush=True)


def demands(d,pair):
    m=d.rel.m
    x,y=[table(f,m) for f in pair]
    i,j=(k for k in range(3) if k!=d.omitted)
    n=1<<m
    on=np.zeros(n,np.uint8)
    off=np.zeros(n,np.uint8)
    for r,mask in enumerate(d.rows):
        h=(((x>>r)&1)<<i)|(((y>>r)&1)<<j)
        l=(mask>>h)&1
        u=(mask>>(h|(1<<d.omitted)))&1
        require(l or u,'impossible pair')
        if not l:on[r>>2]|=1<<(r&3)
        if not u:off[r>>2]|=1<<(r&3)
    return on,off


def signals(pair,m,reuse):
    hidden=parts(pair[0])|parts(pair[1])
    seen=set()
    pool=[]
    for e in (variable(0),variable(1),*sorted(hidden if reuse else (),key=lambda x:(len(parts(x)),x))):
        if e[0] in ('s','n'):continue
        values=semantic(e,2,m)
        if values in seen:continue
        seen.add(values)
        pool.append((e,values))
    return pool


def terms(d,pair,lib,reuse=True,cap=6):
    m=d.rel.m
    on,off=demands(d,pair)
    options=signals(pair,m,reuse)
    if len(options)>48:return
    patterns=np.array([v for e,v in options],np.uint8)
    rows,ok=solve(lib,on,off,patterns)
    bank,price_=catalogue(lib)
    left,right=np.where(ok)
    offered=[]
    best=1000
    for i,j in zip(left,right,strict=True):
        value=rows[i,j]
        cost=int(price_[value[0]])
        if cost<best:
            best=cost
            offered=[]
        if cost==best:offered.append((int(i),int(j),tuple(map(int,value[1:]))))
    require(offered,'no cover')
    results={}
    # Include at least one primary-input witness when it is competitive.
    for i,j,f in offered:
        t=lib.lower(f,m,(options[i][0],options[j][0]))
        if t in results:continue
        results[t]=dict(args=(i,j),available=len(options),rank=best,pairs=int(ok.sum()),
                    demand=sha(raw(f)),invented=int(max(i,j)>1))
        if len(results)>=cap:break
    for t,note in results.items():yield t,note


def expense(cols):
    pool=set().union(*map(parts,cols))
    return price(pool),sum(x[0]=='s' for x in pool),len(pool)


def install(d,pair,t):
    cols=list(pair)
    cols.insert(d.omitted,t)
    return inspect(d.rel,d.law,space()[d.decoder],tuple(cols),d.phase)


def stitch(d,pair,lib,reuse=True):
    proposal,metrics=d.finish(pair,reuse)
    start=expense(proposal.cols)
    choice=start
    manifest=dict(invented=int(metrics['reuse']>0),original=True)
    for f,q in terms(d,pair,lib,reuse):
        e=expense((*pair,f))
        if e>=choice:continue
        proposal=install(d,pair,f)
        choice=e
        manifest=dict(q,original=False)
    return proposal,dict(manifest,before=start,after=choice)


def cycle(d,b,lib):
    # A generated gate reused by another output remains a physical node
    # even when its old output is changed. Work with immutable expressions.
    edits=[]
    for _ in range(3):
        best=expense(b.cols)
        replacement=None
        for i in range(3):
            pair=tuple(v for j,v in enumerate(b.cols) if i!=j)
            sub=replace(d,omitted=i)
            for f,note in terms(sub,pair,lib):
                rank=expense((*pair,f))
                if rank<best:
                    best=rank
                    replacement=install(sub,pair,f),dict(note,slot=i,price=best)
        if not replacement:break
        b,stats=replacement
        edits.append(stats)
    return b,edits


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count',type=int,default=72)
    test(p.parse_args())


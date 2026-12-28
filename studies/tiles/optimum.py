"""An independent branch-and-bound reference for one fixed geometry.

This solves the auxiliary catalogue objective. Actual installed area,
delay, shared gates across columns, scalar controls and post-route cells
are separate outcomes. A node-limited run can leave an unresolved gap.
"""
from basis import (Relation,library,load,restore,np,C,lru_cache,Path,sha,raw,require,
            STYLES,SHAPES,ORDERS,low,costs,cpu,random,argparse,instructions,
            Counter,resource,equivalence,time,code as interpreter)
from pathlib import Path


def code():
    p=Path(__file__)
    return sha(p.read_bytes()+p.with_suffix('.cpp').read_bytes()+interpreter().encode())


@lru_cache(None)
def search():
    f=C.CDLL(str(Path(__file__).with_name('_optimum.so'))).minimum
    f.restype=C.c_int
    f.argtypes=[C.c_int]*4+[C.c_void_p]*6
    return f


@lru_cache(None)
def antichain(lib):
    bank,price=costs(lib)
    # Remove only masks that have a strictly larger superset at the same
    # or lower price. The incumbent is still free to use those masks.
    idx=[i for i,x in enumerate(bank) if not (((bank&x)==x)&(price<=price[i])&(bank!=x)).any()]
    keep=bank[idx]
    q=price[idx]
    for x,y in zip(bank,price,strict=True):
        require(np.any(((keep&x)==x)&(q<=y)),'lost palette')
    return keep,q


def permitted(rel,shape):
    q=np.zeros((rel.n,64,3),dtype=np.uint16)
    for i,alternatives in enumerate(rel.spec):
        for j,rows in enumerate(alternatives):
            if not all(rows):continue
            for k,wire in enumerate(shape):
                q[i,j*16:(j+1)*16,k]=[instructions(rows[k],wire,h) for h in range(16)]
    return q


def solve(dom,bank,prices,cutoff,cap=0):
    n=len(dom)
    require(dom.shape==(n,64,3) and len(bank)==len(prices),'dimensions')
    out=np.zeros(4,np.int32)
    witnesses=np.zeros(n,np.uint64)
    stats=np.zeros(3,np.int64)
    for q,dtype in ((dom,np.uint16),(bank,np.uint16),(prices,np.int32)):
        require(q.dtype==dtype and q.flags.c_contiguous,'layout')
    result=search()(n,len(bank),cutoff,cap,*(q.ctypes.data for q in
                              (dom,bank,prices,out,witnesses,stats)))
    require(0<=result<=cutoff,'solver '+str(result))
    if result<cutoff:
        require((witnesses!=0).all() and result==int(prices[out].sum()),'invalid optimum')
        return result,(tuple(map(int,bank[out])),tuple(map(int,witnesses))),stats.tolist()
    return result,None,stats.tolist()


def exact(rel,shape,lib,cap=0,prune=True):
    scores,ix,w=rel.solve(lib,[shape+o for o in ORDERS])
    j=int(scores.argmin())
    greedy=int(scores[j])
    masks,prices=antichain(lib) if prune else costs(lib)
    initial=(tuple(map(int,costs(lib)[0][ix[j]])),tuple(map(int,w[j])))
    if not greedy:return dict(reference=0,result=0,complete=True,calls=0,checks=0,pair=initial)
    result,extra,stats=solve(permitted(rel,shape),masks,prices,greedy,cap)
    pair=extra or initial
    rows=rel.bind(shape,pair[0],tuple(map(low,pair[1])))
    demand=[sum(1<<f for f in set(q)) for q in zip(*rows,strict=True)]
    require(sum(lib.cost[x] for x in demand)==result,'unreachable optimum')
    return dict(reference=greedy,result=result,complete=bool(stats[2]),calls=stats[0],checks=stats[1],pair=pair)


def check(book,lib,a):
    antichain(lib)
    t=cpu()
    totals=Counter()
    for i,row in enumerate(book['parts'][a.fold][:a.end]):
        rng=random.Random('synth.1.base'+row['digest'])
        rel=Relation(restore(row),rng.choice(STYLES))
        shape=rng.choice(SHAPES)
        q=exact(rel,shape,lib,a.cap)
        if i<a.check:
            r=exact(rel,shape,lib,0,False)
            require(r['result']<=q['result'] and (not q['complete'] or r['result']==q['result']),'pruning discrepancy')
        masks,live=q['pair']
        b=rel.program(lib,shape,masks,tuple(map(low,live)))
        g=b.graph(row['width'],'bk')
        if i<a.prove:equivalence(row,{sha(g.binary()):g})
        totals.update(n=1,won=int(q['result']<q['reference']),ref=q['reference'],
          best=q['result'],calls=q['calls'],checks=q['checks'],done=int(q['complete']))
        if i in (0,3,15) or i%96==95:print(i,dict(totals),round(cpu()-t,2),flush=True)
    print('done',dict(totals),round(cpu()-t,3),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('book',type=Path)
    p.add_argument('--fold',choices=('train','selection'),default='selection')
    for k,v in dict(end=384,cap=0,check=24,prove=32).items():p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    check(load(a.book),library(),a)

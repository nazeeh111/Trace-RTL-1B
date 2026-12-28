"""Cross-check native relation witnesses against executable circuits."""
from basis import (require,library,STYLES,SPECS,Relation,costs,low,np,Counter,
                   sha,raw,cpu,json,load,restore,Path,random,argparse,resource,
                   itertools,assign,ALL,equivalence,code as version)


def candidates(rel,lib,take=4):
    v,ix,rows=rel.solve(lib)
    bank,_=costs(lib)
    used=set()
    for idx in v.argsort(kind='stable'):
        cost=int(v[idx])
        if cost==10000:break
        masks=tuple(map(int,bank[ix[idx]]))
        choice=tuple(map(low,map(int,rows[idx])))
        shape=SPECS[idx][:3]
        key=(masks,choice,shape)
        if key in used:continue
        used.add(key)
        yield idx,cost,rel.program(lib,shape,masks,choice)
        if len(used)>=take:break


def check(rel,lib,count):
    rng=random.Random(381)
    v,p,rows=rel.solve(lib)
    bank,ws=costs(lib)
    hits=0
    for j in rng.sample(range(len(v)),count):
        shape=SPECS[j][:3]
        domains=[]
        for i,avail in enumerate(rel.ok):
            domains.append([h for h in range(64) if avail>>h&1 and
                    all(rel.plane(i,h,k,x) for k,x in enumerate(shape))])
        if not all(domains):
            require(v[j]==10000 and not rows[j].any(),'spurious native witness')
            continue
        for k in SPECS[j][3:]:
            def covers(i,h):
                if k==0:return 1<<(h&15)
                return rel.plane(i,h,k-1,shape[k-1])
            allowed=[]
            for i,d in enumerate(domains):
                mask=0
                for h in d:mask|=covers(i,h)
                allowed.append(mask)
            slot=next(n for n,t in enumerate(bank.tolist()) if all(t&x for x in allowed))
            require(slot==p[j,k],'cost projection')
            keep=int(bank[slot])
            domains=[[h for h in d if keep&covers(i,h)] for i,d in enumerate(domains)]
        require([sum(1<<h for h in d) for d in domains]==rows[j].tolist(),'lost witness')
        hits+=1
    return hits


def main(a):
    b=load(a.book)
    lib=library()
    t=cpu()
    s=Counter()
    for i,r in enumerate(b['parts']['train'][:a.end]):
        values=restore(r)
        pool={}
        for k in STYLES:
            rel=Relation(values,k)
            if i<4:s.update(slow=check(rel,lib,18))
            q=list(candidates(rel,lib,a.take))
            require(q,'no cover')
            for j,cost,block in q:
                for tree in ('linear','bk'):
                    g=block.graph(r['width'],tree)
                    pool[sha(g.binary())]=g
                s.update(cases=2)
            s.update({k:q[0][1]})
        s.update(n=1,graphs=len(pool),nodes=equivalence(r,pool))
        if i in (0,3,15) or i%50==49:print(i,dict(s),round(cpu()-t,3),flush=True)
    print('pass',dict(s),cpu()-t,resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('book',type=Path)
    p.add_argument('--end',type=int,default=30)
    p.add_argument('--take',type=int,default=4)
    main(p.parse_args())

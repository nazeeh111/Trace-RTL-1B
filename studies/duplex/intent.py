"""Relational synthesis curricula with whole orbits withheld before augmentation.

A task is an unordered conjunction of clauses on three probes. Each
clause lists acceptable truth functions for one operation. Generate a
set of partial clauses, ask the exact bounded teacher for a witness, and
retain it only on its original side of the language split.
"""
from trident import (Path,np,sha,raw,json,require,torch,resource,Counter,argparse,code as teacher,
        time,fee,defaultdict,dataclass,math,lru_cache,sqlite3,Library,Space,truth_set,masks,
        unpack_masks,header,OPS,ARITY,FEE,Macro,parse,kernel,product)
from itertools import permutations
from functools import reduce
import random
import operator
import gzip

FULL=(1<<256)-1
CAP=12
MAX=17


def code():return sha(Path(__file__).read_bytes()+teacher().encode())


def ones(q):
    while q:
        a=q&-q
        yield a.bit_length()-1
        q^=a


def relabel(perm,polarity,neg):
    rows=[sum((((i^polarity)>>k)&1)<<b for b,k in enumerate(perm)) for i in range(8)]
    return tuple(sum(((f>>j&1)^neg)<<i for i,j in enumerate(rows)) for f in range(256))


@lru_cache(None)
def symmetries():
    return tuple(relabel(p,s,k) for p in permutations(range(3)) for s in range(8) for k in range(2))


def orbit(v):
    terms=tuple(ones(v))
    return frozenset(sum(1<<f[t] for t in terms) for f in symmetries())


def partition(book):
    which={}
    members=set()
    roots=[]
    split=[]
    for row in book.rows:
        y=row.cover
        if y not in which:
            family=orbit(y)
            best=min(family)
            token=bytes.fromhex(sha(best.to_bytes(32,'little')))
            fold=int(token[0]<48)+int(token[0]<24)
            members.add(best)
            for h in family:
                require(h not in which,'overlapping orbits')
                which[h]=fold,best
        c,r=which[y]
        split.append(c)
        roots.append(r)
    return tuple(split),tuple(roots),len(members)


def independence(b):
    return sum(1<<j for j in range(256)
               if all((j>>i&1)==(j>>(i^(1<<b))&1) for i in range(8)))


OMIT=tuple(independence(b) for b in range(3))


def essential(demand):
    """For each probe some clause forces a real use. This prevents the
    teacher charging a 3-input price for work that needs fewer signals.
    """
    return all(any(not (mask&d) for d in demand) for mask in OMIT)


def cube(f,free):
    terms=0
    j=free
    while True:
        terms|=1<<(f^j)
        if not j:return terms
        j=(j-1)&free


def variants(cover,n,rng):
    choices=list(ones(cover))
    if len(choices)<=CAP:yield kernel([1<<t for t in choices])
    for i in range(n):
        # Include mixed products and unions, not just singletons or cubes.
        order=rng.sample(choices,min(len(choices),CAP))
        need=order[:rng.randint(max(1,len(order)//2),len(order))]
        query=set()
        for p in need:
            k=rng.choice([0,1,1,2,2,3,4])
            free=sum(1<<q for q in rng.sample(range(8),k))
            ok=cube(p,free)
            if rng.random()<.35:
                q=rng.randrange(256)
                ok|=cube(q,sum(1<<x for x in rng.sample(range(8),rng.randrange(4))))
            query.add(ok)
        yield kernel(query)


def oracle(book,requests):
    size=len(requests)
    table=np.zeros((size,8),np.uint8)
    terms=masks(d for q in requests for d in q+(FULL,)*(CAP-len(q))).reshape(size,CAP,4)
    x=Space(b'',tuple(range(CAP)),table,terms,size,size)
    result,stats=x.solve(book,MAX)
    require(len(result)==size and result[:,0].tolist()==list(range(size)),'missing original')
    return result[:,1].tolist(),stats


def write(a):
    torch.set_num_threads(1)
    start=time.process_time()
    book=Library.read(a.lib)
    split,roots,n=partition(book)
    print('families',n,Counter(split),'cost',round(time.process_time()-start,3),flush=True)
    rng=random.Random(a.seed)
    groups=defaultdict(list)
    for j,(s,r) in enumerate(zip(split,roots,strict=True)):
        groups[s,r].append(j)
    indices=sorted(j for family,idx in sorted(groups.items())
             for j in rng.sample(idx,min(len(idx),a.per_family)) if book.rows[j].price<=MAX)
    d=Counter()
    bank={}
    pop=[]
    for j in indices:
        row=book.rows[j]
        for q in variants(row.cover,a.variants,rng):
            d['generated']+=1
            if q in bank or not essential(q):continue
            bank[q]=j
            pop.append(q)
    print('selected',len(indices),'requests',len(pop),flush=True)
    rows=[]
    prices=Counter()
    for at in range(0,len(pop),2048):
        qs=pop[at:at+2048]
        ids,stats=oracle(book,qs)
        d.update(search=stats[0],filtered=stats[1])
        for query,w in zip(qs,ids,strict=True):
            j=bank[query]
            z=book.rows[w]
            require(z.price<=book.rows[j].price and all(h&z.cover for h in query),'teacher')
            if split[w]!=split[j]:
                d['crossed']+=1
                continue
            # Internal evaluation on exact withheld languages. Only
            # training sees the expanded covers and cheaper discoveries.
            if split[j] and roots[j]!=roots[w]:
                d['other']+=1
                continue
            rows.append((query,j,w,split[j]))
            prices[z.price]+=1
        if not at or at%32768==0:print(at,dict(d),round(time.process_time()-start,2),flush=True)
    sizes=Counter(q[-1] for q in rows)
    languages=[{roots[j] for q,j,w,k in rows if k==i} for i in range(3)]
    require(all(len(u) for u in languages) and sum(map(len,languages))==len(set.union(*languages)),
            'leakage')
    queries=masks(d for q,j,w,k in rows for d in q+(0,)*(CAP-len(q))).reshape(len(rows),CAP,4)
    labels=np.array([[j,w,k] for q,j,w,k in rows],np.int32)
    groups=masks(roots)
    cfg=dict(code=code(),lib=sha(a.lib.read_bytes()),variants=a.variants,per_family=a.per_family,
             seed=a.seed,families=n,rows=len(rows),split=[sizes[i] for i in range(3)],prices=dict(prices),
             profiles=[len(u) for u in languages],statistics=dict(d))
    tmp=a.out.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,q=queries,labels=labels,groups=groups,
                           split=np.array(split,np.uint8),cfg=np.frombuffer(raw(cfg),np.uint8))
    tmp.replace(a.out)
    print('written',sha(a.out.read_bytes()),cfg,round(time.process_time()-start,2),
          resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('lib','out'):p.add_argument(k,type=Path)
    p.add_argument('--seed',type=int,default=4531)
    p.add_argument('--variants',type=int,default=4)
    p.add_argument('--per-family',type=int,default=96)
    write(p.parse_args())

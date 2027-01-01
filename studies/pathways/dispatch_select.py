"""Exhaustive instruction retargeting of sparse-policy circuits.

Compute a certificate of code coverage before materializing decoder
logic. A lookup table for the 256 possible joint four-row tables lets
us try every input combination, including unused codes. A second scalar
checker validates each assembled program before word construction.
"""
from dispatch_query import (Law,Cell,domain,options,answers,assign,catalog,axes,mask,bit,
       product,combinations,dataclass,pack,Problem,Solution,lru_cache,Counter,json,raw,
       cpu,require,resource,torch,Path,sys,sha,argparse,asdict,Ask,requests)
from dispatch_cell import status
from collections import defaultdict


@lru_cache(4096)
def compatible(law,key,flips):
    hits=[[] for _ in range(256)]
    cases=options(law,key)
    for table in range(256):
        pair=[bit(table,j)+2*bit(table,j+4) for j in range(4)]
        for z in flips:
            for obs,cert in cases:
                if all(bit(r,pair[k^z]) for k,r in enumerate(obs)):
                    hits[table].append((*cert,z))
    return tuple(tuple(z) for z in hits)


@lru_cache(512)
def dictionary(law,flips,keys):
    active=tuple(compatible(law,k,flips) for k in keys)
    return tuple(mask(int(bool(y)) for y in group) for group in zip(*active,strict=True))


def profile(keys,q,sol):
    n=len(q.words)
    sol.verify(q.relation)
    a,b=sol.run(pack(n))
    scores=dictionary(q.law,q.flips,keys)
    rows=[]
    coverage=0
    for j in range(1<<n):
        t=(a&15)|((b&15)<<4)
        rows.append(t)
        coverage|=scores[t]
        a>>=4
        b>>=4
    missing=tuple(k for z,k in enumerate(keys) if not bit(coverage,z))
    require(set(q.given).isdisjoint(missing),'lost trained instruction')
    return tuple(rows),missing


def retarget(values,q,sol,rows,check_all=False):
    keys=tuple(map(status,values))
    codes={}
    for k in dict.fromkeys(keys):
        book=compatible(q.law,k,q.flips)
        codes[k]=tuple((j,*t) for j,x in enumerate(rows) for t in book[x])
    n=len(q.words)
    if check_all:
        require(codes==answers(q.law,sol,n,domain(values),q.flips),'second programming pass')
    return Cell(q.law,n,sol,assign(keys,codes,n),values).check()


def weight(q,sol,rows):
    # A rough prescreen only. No measured outcomes from this design.
    # Combine an AIG delay proxy with a low penalty on command wires.
    n=len(q.words)
    arrival=[(1 if any(v&(1<<k) for v in q.flips) else 0) for k in range(2)]+[1]*n
    for a,b,k in sol.gates:arrival.append(max(arrival[a],arrival[b])+(2 if k==4 else 1))
    length=max([0]+[arrival[i>>1] for i in sol.roots if i>=0])
    return (sol.charge()+5*length+3*n+8*(q.law.readout not in (3,5,10,12))+
            4*(q.law.k>2)+5*(q.law.mode!='hold'),length,-len(set(rows)))


def screen(values,queries,record,only='all'):
    keys=domain(values)
    seen=set()
    pool=[]
    counts=Counter()
    causes=Counter()
    for i,(q,group,meta) in enumerate(zip(queries,record['solutions'],record['roster'],strict=True)):
        for k,(gates,roots) in enumerate(group):
            source='forced' if k>=meta['initial'] else 'initial'
            if only not in ('all',source):continue
            sol=Solution(tuple(map(tuple,gates)),tuple(roots))
            key=q.law,q.flips,len(q.words),sol
            if key in seen:continue
            seen.add(key)
            rows,missing=profile(keys,q,sol)
            counts['answers']+=1
            if missing:
                causes[len(missing)]+=1
                continue
            counts[source]+=1
            score=weight(q,sol,rows)
            pool.append((score,i,k,q,sol,source,rows))
    pool.sort(key=lambda v:v[:3])
    return pool,dict(counts),dict(causes)


def shortlist(pool,take):
    # Use the first member of each different query before repeating.
    if len(pool)<=take:return pool
    first={}
    for entry in pool:first.setdefault(entry[1],entry)
    selected=list(first.values())[:take]
    if len(selected)<take:
        selected.extend(v for v in pool if first[v[1]]!=v)
    return selected[:take]


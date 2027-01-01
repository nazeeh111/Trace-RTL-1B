"""Exact construction from a learned cost per control truth-table column.

A row is a bitset of admissible words stored at positions 4*word, as in
closed_rebind. All columns are ordered by increasing instruction address.
Costs are signed integers, so the search certificate is independent of
floating-point summation order. No measured outcome enters this module.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import prod
from random import Random
from closed_rebind import (check,addresses,allows)


@lru_cache(8)
def planes(bits):
    check(1<=bits<=6,'number of controls')
    return tuple(sum(1<<(4*j) for j in range(1<<bits) if j>>b&1) for b in range(bits))


def columns(words,bits):
    return tuple(sum(((q>>b)&1)<<j for j,q in enumerate(words)) for b in range(bits))


def words(cols,n):
    return tuple(sum(((x>>j)&1)<<b for b,x in enumerate(cols)) for j in range(n))


def bounds(rows,plane):
    must=may=0
    for j,row in enumerate(rows):
        if row&plane:may|=1<<j
        if not row&~plane:must|=1<<j
    return must,may


def reachable(rows,bits):
    check(2<=len(rows)<=16 and all(type(r) is int and r>0 and
          r&~(((1<<(4<<bits))-1)//15)==0 for r in rows),'word domain')
    result=[]
    for plane in planes(bits):
        low,high=bounds(rows,plane)
        slack=low^high
        sub=slack
        options=[]
        while True:
            options.append(low|sub)
            if sub==0:break
            sub=(sub-1)&slack
        result.append(tuple(reversed(options)))
    return tuple(result)


@dataclass(frozen=True)
class Result:
    words:tuple
    columns:tuple
    value:int
    lower:int
    exact:bool
    states:int
    pruned:int
    relaxed:int
    leaves:int


def solve(rows,costs,seed=None,limit=50000):
    """Minimize summed integer column energy subject to all row domains.

    Stop on an explicit work limit and retain the best feasible incumbent
    with exact=False. No interval is used to authorize a logic change.
    """
    n=len(rows)
    bits=len(costs)
    possible=reachable(rows,bits)
    planes0=planes(bits)
    ordered=[]
    for given,allowed in zip(costs,possible,strict=True):
        check(set(given)==set(allowed) and all(type(y) is int for y in given.values()),
              'every reachable column needs a signed integer cost')
        ordered.append(sorted((y,x) for x,y in given.items()))
    check(limit>0,'search limit')
    if seed is None:seed=tuple(next(addresses(r)) for r in rows)
    check(all(0<=q<(1<<bits) for q in seed) and allows(rows,seed),'illegal incumbent')
    incumbent=columns(seed,bits)
    def score(value):return sum(d[z] for d,z in zip(costs,value,strict=True))
    best=score(incumbent)
    lower=sum(opts[0][0] for opts in ordered)
    states=pruned=relaxed=leaves=0
    exact=True
    solution=[0]*bits

    def search(remaining,domain,subtotal):
        nonlocal incumbent,best,states,pruned,relaxed,leaves,exact
        if not exact:return
        if states>=limit:
            exact=False
            return
        states+=1
        bound=subtotal
        branch=None
        for b in remaining:
            must,may=bounds(domain,planes0[b])
            options=[(cost,q) for cost,q in ordered[b] if (q&must)==must and (q&~may)==0]
            check(options,'empty column projection')
            price,chosen=options[0]
            bound+=price
            solution[b]=chosen
            if len(options)==1:continue
            key=(len(options),price-options[1][0],b)
            if branch is None or key<branch[0]:branch=(key,b,options)
        if bound>=best:
            pruned+=1
            return
        if allows(domain,words(solution,n)):
            relaxed+=1
            incumbent=tuple(solution)
            best=bound
            return
        check(branch is not None,'inconsistent projection')
        _,b,options=branch
        other=tuple(k for k in remaining if k!=b)
        plane=planes0[b]
        lo=bound-options[0][0]
        for i,(value,col) in enumerate(options):
            if value+lo>=best:
                pruned+=len(options)-i
                break
            subset=tuple(row&(plane if col>>j&1 else ~plane) for j,row in enumerate(domain))
            check(all(subset),'impossible partial code')
            solution[b]=col
            leaves+=1
            search(other,subset,subtotal+value)
            if not exact:return
    search(tuple(range(bits)),tuple(rows),0)
    assigned=words(incumbent,n)
    check(allows(rows,assigned) and score(incumbent)==best and lower<=best,
          'bad optimization witness')
    return Result(assigned,incumbent,best,lower,exact,states,pruned,relaxed,leaves)


def self_test():
    rng=Random(911347)
    tried=actual=branched=0
    for trial in range(360):
        n=2+rng.randrange(5)
        bits=1+rng.randrange(4)
        choices=[tuple(sorted(rng.sample(range(1<<bits),rng.randint(1,min(4,1<<bits)))))
                 for _ in range(n)]
        rows=tuple(sum(1<<(4*j) for j in s) for s in choices)
        tables=reachable(rows,bits)
        costs=[{m:rng.randint(-11,13) for m in entries} for entries in tables]
        seed=tuple(rng.choice(s) for s in choices)
        found=solve(rows,costs,seed)
        def compare(z):return sum(costs[i][m] for i,m in enumerate(columns(z,bits)))
        expected=min(compare(z) for z in product(*choices))
        check(found.value==expected==compare(found.words) and found.exact,'suboptimal assignment')
        coarse=solve(rows,costs,seed,limit=1)
        check(compare(coarse.words)==coarse.value>=expected and coarse.lower<=expected and
              (not coarse.exact or coarse.value==expected),'limit bounds')
        tried+=prod(len(q) for q in choices)
        actual+=found.states
        branched+=int(found.states>1)
    print('checked',trial+1,'tables',tried,'assignments',actual,'states',branched,'coupled')


if __name__=='__main__':self_test()

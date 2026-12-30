"""Certify whether a simultaneous change admits a monotone serial order.

The legal path family fixes both endpoints. Each affected output switches
its predecessor from the old value to the new one exactly once. No third
predecessor is allowed. The cost counts distinct unanchored intervals in
the prescription, before logic synthesis. For each block inspect *every*
subset of its changed outputs. A shortest path in the subset lattice
gives the minimum number of strictly rising steps over all permutations.

Blocks have disjoint suffix inventories. Interleaving edits of different
blocks cannot change the sign of a one-output bill. The per-block minima
for the number and total size of rising steps therefore add exactly.
This is a structural certificate only. Mapped area and timing need their
own independent interventions.
"""
from block_moves import Path, bundle, groups, lru_cache, require, sha, shift, code as geometry
from itertools import permutations


def code():
    return sha(Path(__file__).read_bytes()+geometry().encode())


def inventory(size, offset):
    before = shift(size,0)
    after = shift(size,offset)
    common = 0
    changes = []
    indices = []
    def bits(j,d):
        return sum(1<<((i-1)*size+k-1) for i,k in bundle(j-d+1,j))
    for j,(d,e) in enumerate(zip(before,after,strict=True),1):
        a,b = bits(j,d),bits(j,e)
        if a==b:
            common |= a
        else:
            changes.append((a,b))
            indices.append(j)
    count = 1<<len(changes)
    old,new = [common]*count,[common]*count
    for mask in range(1,count):
        low = mask & -mask
        a,b = changes[low.bit_length()-1]
        old[mask] = old[mask^low] | a
        new[mask] = new[mask^low] | b
    return indices,[(new[m] | old[count-1-m]).bit_count() for m in range(count)]


@lru_cache(None)
def barrier(size, offset):
    indices,value = inventory(size,offset)
    n = len(value)
    rises = [0]*n
    excess = [0]*n
    largest = [0]*n
    peak = [value[0]]*n
    witness = [0]*n
    for mask in range(1,n):
        best = total = jump = top = 10**9
        bits = mask
        while bits:
            bit = bits & -bits
            bits ^= bit
            prev = mask ^ bit
            delta = max(0,value[mask]-value[prev])
            score = rises[prev]+int(delta>0)
            if score<best:
                best = score
                witness[mask] = bit
            total = min(total,excess[prev]+delta)
            jump = min(jump,max(largest[prev],delta))
            top = min(top,max(peak[prev],value[mask]))
        rises[mask],excess[mask],largest[mask],peak[mask] = best,total,jump,top
    order = []
    levels = []
    mask = n-1
    while mask:
        levels.append(value[mask])
        bit = witness[mask]
        order.append(indices[bit.bit_length()-1])
        mask ^= bit
    levels.append(value[0])
    levels.reverse()
    order.reverse()
    require(sum(x<y for x,y in zip(levels,levels[1:]))==rises[-1],'invalid witness')
    return dict(width=size,offset=offset,states=n,edits=len(indices),start=value[0],end=value[-1],
                rises=rises[-1],sum_up=excess[-1],max_step=largest[-1],
                peak_over_start=peak[-1]-value[0],min_rises_order=order,
                min_rises_levels=levels)


@lru_cache(None)
def certificate(n, offsets):
    terms = [barrier(stop-start,t) for (start,stop),t in zip(groups(n),offsets,strict=True)]
    result = {k:sum(r[k] for r in terms) for k in
              ('states','edits','start','end','rises','sum_up')}
    return dict(result,max_step=max(r['max_step'] for r in terms),blocks=terms)


def check():
    tests = 0
    for size in range(2,9):
        for t in range(size):
            result = barrier(size,t)
            ids,cost = inventory(size,t)
            best = [10**9]*4
            for order in permutations(range(len(ids))):
                mask = 0
                changes = []
                high = cost[0]
                for i in order:
                    nxt = mask | (1<<i)
                    changes.append(max(0,cost[nxt]-cost[mask]))
                    high = max(high,cost[nxt])
                    mask = nxt
                stats = [sum(x>0 for x in changes),sum(changes),max([0]+changes),high-cost[0]]
                best = list(map(min,best,stats))
                tests += 1
            require(best==[result[k] for k in ('rises','sum_up','max_step','peak_over_start')],
                    'subset optimum differs from exhaustive orders')
    print('exhaustive serial orders',tests)
    for size in (4,8,16):
        for t in (1,3,5):
            if t<size:
                print(barrier(size,t),flush=True)


if __name__ == '__main__':
    check()

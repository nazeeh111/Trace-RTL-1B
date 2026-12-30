"""Prove variable movements which also read high count bits.

The original movement representation describes a modulo-width index.
Some instructions overshift to a constant or to the sign bit. A finite
low-count table is insufficient evidence for that case. Here the BDD for
every bit is compared with its decomposition over *all* high count bits.
The resulting guard is shared across directions and across opcodes.
"""
from dataclasses import replace
from contextlib import contextmanager
from unittest.mock import patch
import itertools


def movement(cof,sig,buses,active):
    from slices import barrel,Branch
    if len(active)!=2:return
    w=len(sig)
    if w<4 or w&(w-1):return
    k=(w-1).bit_length()
    u=cof.u
    for a,b in itertools.permutations(active):
        # Do not assume any value of the upper bits. First construct
        # a normal move as a hypothesis under the zero cofactor.
        deps=0
        for s in sig:deps|=u.dep[s>>1]
        rest=buses[b][k:]
        high=tuple(pin for pin in rest if (deps>>cof.rank[pin])&1)
        if not high:continue
        basis=cof.select(sig,high,0)
        if basis!=tuple(sig):
            q=barrel(cof,basis,buses,active)
            if q is None or (q.source,q.count)!=(a,b) or q.method=='rotate':continue
            big=u.ANY(u.pins[p] for p in high)
            for pad in (0,u.pins[buses[a][-1]]):
                if all(z==u.MUX(big,x,pad) for x,z in zip(basis,sig,strict=True)):
                    return Branch((),(),q,active),(tuple(buses[b].index(v) for v in high),bool(pad))


def enrich(word):
    from slices import Cofactors
    cof=Cofactors(word.u)
    memo={}
    by={0:0,1:1}
    for bus in word.c.operands:
        for pin in bus:
            signal=word.u.pins[pin]
            by[signal]=2*pin
            by[signal^1]=2*pin+1
    projections=[]
    shifts=[]
    rows=[]
    for sig,row in zip(word.targets,word.rows,strict=True):
        if row.kind()=='unknown' and sig not in memo:
            memo[sig]=movement(cof,sig,word.c.operands,row.active)
        b,rule=memo.get(sig) or (row,None)
        projection=None
        if b.kind()=='unknown' and all(q in by for q in sig):
            # A proved gather, scatter, permutation or complemented slice.
            # A zero result on this valuation is a residual requirement
            # for the recurrence. Its output joins the exact pin vector.
            from slices import Branch,Mode
            from compose import local
            projection=tuple(by[q] for q in sig)
            b=Branch((0,1),(Mode(0,False,local(0)),),None,())
        projections.append(projection)
        rows.append(b)
        shifts.append(rule)
    word.rows=rows
    word.projections=tuple(projections)
    word.overshift=tuple(shifts)
    return word


@contextmanager
def extend():
    import adapt_word,surfaces
    original=surfaces.shifted
    adjust=adapt_word.output_adjust

    class Flexible(adapt_word.Word):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            enrich(self)

    def corrected(g,ctrl,words,task):
        y=original(g,ctrl,words,task)
        conditions=getattr(task.word,'overshift',())
        if not any(conditions):return y
        a,b=words
        cache={}
        def solve(f):
            if not f:return 0
            high,sign=f
            if high not in cache:cache[high]=g.ANY(b[j] for j in high)
            return cache[high]
        big=ctrl.choose(solve(r) for r in conditions)
        saturated=ctrl.signal(bool(r and r[1]) for r in conditions)
        pad=g.AND(saturated,a[-1])
        return tuple(g.MUX(big,v,pad) for v in y)
    def join(task,ctrl,words,ys):
        out=adjust(task,ctrl,words,ys)
        wires=getattr(task.word,'projections',())
        if any(wires):
            for j,y in enumerate(out):
                part=ctrl.choose(0 if line is None else line[j] for line in wires)
                out[j]=ctrl.g.OR(y,part)
        return out
    with patch.object(adapt_word,'Word',Flexible),patch.object(surfaces,'shifted',corrected),\
         patch.object(adapt_word,'output_adjust',join):
        yield


def pattern(word):
    """Development-only summary of unmatched movement structures."""
    from slices import Cofactors
    cof=Cofactors(word.u)
    u=word.u
    memo={}
    for sig,row in zip(word.targets,word.rows,strict=True):
        if row.kind()!='unknown' or sig in memo:continue
        observations=[]
        for i,b in enumerate(word.c.operands):
            pins={0:0,1:1}
            for j,a in enumerate(word.c.operands):
                if j==i:continue
                pins.update({u.pins[x]:2+k for k,x in enumerate(a)})
            sample=[]
            for z in [0,1,2,4,31,32,33,-1]:
                v=cof.select(sig,b,z)
                vals=[pins.get(t,-1) for t in v]
                sample.append([vals[0],vals[1],vals[-1],vals.count(-1)])
            observations.append(sample)
        memo[sig]=observations
    return list(memo.values())

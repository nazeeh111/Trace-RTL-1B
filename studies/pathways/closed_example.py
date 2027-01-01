"""Small end-to-end checks for the standalone internal recoding operator.

No trained parameters are required. Both complete external opcode tables
use code 3 as an explicit alias of code 0. Internal control word 3 has no
meaning until a complete new instruction table assigns it.
"""
from collections import Counter
from dataclasses import replace
from itertools import product
from random import Random
import closed_provider as cp


def small():
    # Node ids 0=A, 1=B, 2=P0, 3=P1. Their positive signed literals
    # are 0,2,4,6. Gate 4 has positive literal 8, complemented literal 9.
    program=cp.from_signed(4,[
        ('xor',0,2), ('xor',8,4),
        ('and',0,2), ('xor',12,6),
    ],(10,14))
    # Bit j of each truth table is the response to row A+2*B=j.
    return cp.request(program,2,(0,1,2,0),[(6,8),(9,8),(6,7),(6,8)])


def ripple():
    # Pin order A,B,C,P0,P1. P0 xor P1 selects addition of B or ~B.
    # The incoming carry is unconstrained at each cell, including bit 0.
    program=cp.from_signed(5,[
        ('xor',6,8),    # 10   subtract
        ('xor',2,10),   # 12   B'
        ('xor',0,12),   # 14   propagate
        ('xor',4,14),   # 16   result
        ('and',0,12),   # 18   generate
        ('and',4,14),   # 20   carry propagated
        ('and',19,21),  # 22   complemented carry-out
    ],(16,23))
    def behavior(sub):
        z=[(v&1)+((v>>1&1)^sub)+(v>>2) for v in range(8)]
        return tuple(sum(((x>>k)&1)<<i for i,x in enumerate(z)) for k in (0,1))
    return cp.request(program,2,(0,1,2,0),[behavior(int(i in (1,2))) for i in range(4)],carry=True)


def run_aig(g,data):
    state=[0]+[data>>j&1 for j in range(g.n)]
    def get(r):return state[r>>1]^(r&1)
    for a,b in g.gates[g.n+1:]:state.append(get(a)&get(b))
    return sum(get(r)<<j for j,r in enumerate(g.out))


def check_chain(r,w,width):
    g,h=cp.graph(r,width=width),cp.graph(r,w,width)
    cp.check(g.n==h.n==2*width+3 and len(g.out)==len(h.out)==width+1,'interface')
    rng=Random(62013+width)
    cases=range(1<<g.n) if width<=4 else [rng.getrandbits(g.n) for _ in range(256)]
    for x in cases:
        lo=sum(((x>>(2*j))&1)<<j for j in range(width))
        hi=sum(((x>>(2*j+1))&1)<<j for j in range(width))
        carry=(x>>(2*width))&1
        if x>>(2*width+1) in (1,2):hi^=(1<<width)-1
        cp.check(run_aig(g,x)==run_aig(h,x)==lo+hi+carry,'arithmetic mismatch')
    return len(cases)


def reject(f):
    try:f()
    except (ArithmeticError,ValueError):return
    raise ValueError('invalid proposal accepted')


def run():
    # Exhaust equal/opposite inputs, constants and signed aliases.
    checks=0
    for op,x,y in product(('xor','and'),range(-2,8),range(-2,8)):
        cp.from_signed(4,[(op,x,y),('xor',8,8),('and',8,9)],(10,12))
        cp.from_signed(4,[(op,x,y),('xor',8,9),('and',9,9)],(10,12))
        checks+=2
    r=small()
    stats=Counter()
    candidates=list(cp.proposals(r,stats))
    z=next(p for p in candidates if p.stale and 3 in p.words)
    proof=cp.verify(r,z)
    g,h=cp.graph(r,width=1),cp.graph(r,z,width=1)
    cp.check(all(run_aig(g,i)==run_aig(h,i) for i in range(1<<g.n)),'truth')
    reject(lambda:cp.verify(r,replace(z,words=r.words)))
    reject(lambda:cp.request(r.program,2,(0,1,2)))
    reject(lambda:cp.request(r.program,2,r.words,r.expected[:-1]))
    reject(lambda:cp.verify(r,replace(z,term=(2*z.gate,))))
    print('scalar',checks,len(candidates),z.words,z.term,proof,flush=True)
    r=ripple()
    candidates=list(cp.proposals(r))
    z=next(p for p in candidates if p.stale)
    proof=cp.verify(r,z)
    counts={k:check_chain(r,z,k) for k in (1,4,16,32)}
    print('carry',len(candidates),z.words,z.term,proof,counts,flush=True)


if __name__=='__main__':run()

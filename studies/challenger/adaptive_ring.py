"""Signed digit assignments modulo the word width with movable pad cuts.

The groups hold independent permutation digits. A left shift can obtain
its +1 using prefix ORs (standard), or by overlapping a redundant symbol
with one group. Every group may exchange information with direction.
A pad cut labels its lanes by a backwards trace of the desired motion.
All control assignments receive an explicit implementation.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple
from adaptive_digits import DigitPlan,blocks,check,condense,cover,any_order
from itertools import permutations
from collections import Counter


@lru_cache(maxsize=8192)
def route(masks,debits,cut,prefix):
    w=1+sum(masks)
    pad=[0]*w
    for z in range(2*w):
        left,amount=divmod(z,w)
        target=amount if not left else -amount
        def stride(a,b):
            if prefix:return target&a
            return ((amount^(w-1 if left else 0))&a)-left*b
        stages=[stride(a,b) for a,b in zip(masks,debits,strict=True)]
        check((sum(stages)-target)%w==0,'alignment')
        delta=sum(stages[:cut])
        for r in range(w):
            if not 0<=r+target<w:
                pad[(r+delta)%w]|=1<<z
    return tuple(pad)


@dataclass(frozen=True)
class Ring:
    masks:Tuple[int,...]
    debits:Tuple[int,...]
    cut:int
    prefix:int=0
    order:int=0
    decode:int=0
    polarity:int=0
    fuse:int=0

    def validate(self,k):
        check(type(k) is int and 1<=k<=6,'width')
        w=1<<k
        check(len(self.masks)==len(self.debits) and 1<=len(self.masks)<=k+1,'groups')
        check(type(self.cut) is int and 0<=self.cut<=len(self.masks),'pad cut')
        used=0
        for a,b in zip(self.masks,self.debits,strict=True):
            check(type(a) is int and type(b) is int and a>=0 and (a|b)!=0 and
                  not used&a and abs(b)<w,'digit set')
            used|=a
        check(used==w-1,'mask union')
        check(self.prefix in (0,1,2),'prefix')
        if self.prefix:check(not any(self.debits),'zero debt in prefix mode')
        else:check(sum(self.debits)%w==w-1,'sum')
        check(self.order in (0,1,2) and self.decode in (0,1,2) and self.fuse in (0,1,2)
              and self.polarity in (0,1),'switch program')

    def depth(self):return 1

    def selectors(self,g,bits,left):
        if self.prefix:
            neg=[]
            low=0
            for i,x in enumerate(bits):
                q=g.AND(left,low)
                neg.append(g.XOR(x,q))
                low=g.OR(low,x if self.prefix==1 else g.AND(x,left))
            for a in self.masks:yield tuple(cover(g,neg,a))
            return
        p=DigitPlan(self.masks,self.debits,self.order,self.decode)
        w=1<<len(bits)
        for group in p.selectors(g,bits,left):
            by={}
            for j,v in group:by.setdefault(j%w,[]).append(v)
            yield tuple((i,any_order(g,vs,self.order)) for i,vs in sorted(by.items()))

    def build(self,g,x,amount,left,fill,small=0):
        from matrix import Control
        w=len(x)
        k=len(amount)
        check(w==1<<k,'operand shape')
        self.validate(k)
        amount=tuple(amount[:-1])+(g.AND(amount[-1],small^1),)
        state=tuple(g.MUX(small,q,fill) if j>=w//2 else q for j,q in enumerate(x))
        pad=route(self.masks,self.debits,self.cut,self.prefix)
        ctrl=Control(g,amount+(left,))
        select=tuple(ctrl.lower(v) for v in pad)
        stages=tuple(self.selectors(g,amount,left))
        def guard(state):
            return tuple(g.MUX(s,x,fill) for s,x in zip(select,state,strict=True))
        if len(stages)==self.cut:state=guard(state)
        for t in reversed(range(len(stages))):
            def switch(i):
                vs=[]
                flip=self.polarity
                fused=self.fuse if self.cut==t else 0
                for d,s in stages[t]:
                    if fused==1:s=g.AND(s,select[i]^1)
                    vs.append((s,state[(i+d)%w]^flip))
                if fused==1:vs.append((select[i],fill^flip))
                value=condense(g,vs,self.order)^flip
                if fused==2:
                    return g.OR(g.AND(select[i]^1,value),g.AND(select[i],fill))
                return value
            state=tuple(switch(i) for i in range(w))
            if t==self.cut and not self.fuse:state=guard(state)
        return state

    def layers(self,g,ctrl,words,d,*,serial=True):
        return DigitPlan.layers(self,g,ctrl,words,d,serial=serial)


def regular(k):
    """Structured partitions. Include binary rotation as a strict control."""
    full=(1<<k)-1
    for offset in (0,1):
        units=[1<<i for i in range(k)]
        pairs=[u+v for u,v in zip(units[offset::2],units[1+offset::2])]
        groups=units[:offset]+pairs+units[offset+2*len(pairs):]
        yield tuple(groups)
    yield tuple(units)
    for i in range(k-1):yield tuple(units[:i]+[3<<i]+units[i+2:])


def bank(k):
    for groups in regular(k):
        for line in (groups,groups[::-1]):
            for index in (-1,line.index(next(a for a in line if a&1))):
                debits=tuple(-int(i==index) for i in range(len(line)))
                for cut in range(len(line)+1):
                    yield Ring(line,debits,cut,prefix=int(index<0))


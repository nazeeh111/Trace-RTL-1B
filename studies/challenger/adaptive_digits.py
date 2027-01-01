"""Signed displacement programs for bidirectional padded movement.

For a w-bit word and a left flag L, the effective offset is
    (amount XOR {k{L}}) - L * (w - 1).
Split the complemented bits into groups, and split w-1 independently
into stage debits. Each stage selects from a sparse set of displacements.
The intermediate words can be wider than the original vector. A
transient spill must survive if a later stage can bring it back in range.
The decomposition uses no modular wrap or final word-wide pad selector.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations,product
from typing import Tuple
import random


def check(ok,why):
    if not ok:raise ValueError(why)


def any_order(g,x,style):
    """AIG shapes affect mapping even for the same binary operation."""
    if not x:return 0
    if style==0:return g.ANY(x)
    z=list(dict.fromkeys(x))
    if style==2:z.reverse()
    while len(z)>1:
        z=[g.OR(i,j) for i,j in zip(z[::2],z[1::2])]+(z[-1:] if len(z)&1 else [])
    return z[0]


def condense(g,items,style):
    # Sum-of-products with explicit sharing of repeated leaf values.
    by={}
    for s,v in items:
        if s:by.setdefault(v,[]).append(s)
    if len(by)==1:return next(iter(by))
    if len(by)==2:
        a,b=by
        return g.MUX(any_order(g,by[b],style),a,b)
    return any_order(g,[g.AND(v,any_order(g,c,style)) for v,c in by.items()],style)


def cover(g,inputs,mask):
    # Product decoder where each literal is complemented for zero.
    columns=[(0,1)]
    for j,x in enumerate(inputs):
        if mask>>j&1:
            columns=[(idx+(bit<<j),g.AND(v,x^(1-bit)))
                     for idx,v in columns for bit in (0,1)]
    return columns


@dataclass(frozen=True)
class DigitPlan:
    masks:Tuple[int,...]
    debits:Tuple[int,...]
    order:int=0
    decode:int=0
    pruning:int=1
    polarity:int=0

    def validate(self,k):
        check(type(k) is int and 1<=k<=6,'width')
        w=1<<k
        check(len(self.masks)==len(self.debits) and 1<=len(self.masks)<=k+1,'blocks')
        used=0
        for a,b in zip(self.masks,self.debits,strict=True):
            check(type(a) is int and type(b) is int and a>=0 and (a|b)!=0 and
                  not used&a and abs(b)<w,'digit set')
            used|=a
        check(used==w-1 and sum(self.debits)==w-1,'sum')
        check(self.order in (0,1,2) and self.decode in (0,1,2) and self.pruning in (0,1)
              and self.polarity in (0,1),'switch program')

    def depth(self):
        # The decomposition is a single vector operator to the external host.
        return 1

    def codemap(self,w):
        self.validate(w.bit_length()-1)
        check(w&(w-1)==0,'power of two')
        # Order is significant: the first group is closest to the output.
        return tuple(tuple(((i^(w-1 if left else 0))&a)-left*b
                          for left in (0,1) for i in range(w))
                     for a,b in zip(self.masks,self.debits,strict=True))

    def selectors(self,g,bits,left):
        code=[g.XOR(x,left) for x in bits]
        for a,b in zip(self.masks,self.debits,strict=True):
            group={}
            if not b:
                group={idx:[v] for idx,v in cover(g,code,a)}
            elif not a:
                group={0:[left^1],-b:[left]}
            else:
                for idx,v in cover(g,code if self.decode==1 else bits,a):
                    opposite=idx if self.decode==1 else a^idx
                    group.setdefault(idx,[]).append(g.AND(v,left^1))
                    group.setdefault(opposite-b,[]).append(g.AND(v,left))
            if self.decode==2 and b==a:
                # Zero in a signed stage is insensitive to direction.
                z=next(v for idx,v in cover(g,bits,a) if idx==0)
                group[0]=[z]
            yield tuple((i,any_order(g,vs,self.order)) for i,vs in sorted(group.items()))

    def build(self,g,x,amount,left,fill,small=0):
        w=len(x)
        k=len(amount)
        check(w==1<<k,'operand shape')
        self.validate(k)
        amount=tuple(amount[:-1])+(g.AND(amount[-1],small^1),)
        x=tuple(g.MUX(small,q,fill) if j>=w//2 else q for j,q in enumerate(x))
        stages=tuple(self.selectors(g,amount,left))
        # There are two possible global signs. Distinct words with the
        # same sign may differ independently at all source bits.
        lo=[0]
        hi=[0]
        for i,j in reversed(list(zip(self.masks,self.debits,strict=True))):
            lo.insert(0,lo[0]-j)
            hi.insert(0,hi[0]+i)
        check(lo[0]==1-w and hi[0]==w-1,'range')
        @lru_cache(None)
        def at(t,pos):
            if t==len(stages):
                return x[pos] if 0<=pos<w else fill
            a,b=lo[t],hi[t]
            if self.pruning and (pos+b+max(0,a)<0 or pos+min(0,a)>=w):
                return fill
            vs=[(s,at(t+1,pos+d)^self.polarity) for d,s in stages[t]]
            return condense(g,vs,self.order)^self.polarity
        return tuple(at(0,i) for i in range(w))

    def layers(self,g,ctrl,words,d,*,serial=True):
        x,y=words
        use=ctrl.signal(d.moves) if serial else 1
        left=ctrl.signal(t and not t.direction for t in d.moves)
        sign=ctrl.signal(t and t.method=='sign' for t in d.moves)
        narrow=ctrl.signal(t and n for t,n in zip(d.moves,d.narrow,strict=True))
        fill=g.AND(sign,g.MUX(narrow,x[-1],x[d.w//2-1]))
        amount=tuple(g.AND(y[j],use) for j in range(d.k))
        return (lambda incoming:self.build(g,tuple(incoming),amount,left,fill,narrow),)


def blocks(mask,mx=2):
    """Partitions with canonical group order. Each group has at most mx bits."""
    if not mask:
        yield ()
        return
    first=mask&-mask
    rest=mask^first
    bits=[1<<j for j in range(rest.bit_length()) if rest>>j&1]
    for count in range(min(len(bits),mx-1)+1):
        for group in combinations(bits,count):
            here=first+sum(group)
            for more in blocks(mask^here,mx):
                yield (here,)+more


def bank(k,wide=False):
    from itertools import permutations
    w=1<<k
    for partition in blocks(w-1,3 if wide else 2):
        if not wide and len(partition)>(k+2)//2:continue
        for line in permutations(partition):
            # The debit may be concentrated on a small group, folded
            # across all digits or handled by its own binary switch.
            for i in range(len(line)):
                yield DigitPlan(line,tuple((w-1)*int(i==j) for j in range(len(line))))
            if len(line)>1:yield DigitPlan(line,line,decode=2)
            for k0 in range(len(line)+1):
                yield DigitPlan(line[:k0]+(0,)+line[k0:],(0,)*k0+(w-1,)+(0,)*(len(line)-k0))


def standalone(plan,w,controls=False):
    from dual_word import Graph
    k=w.bit_length()-1
    g=Graph(w+k+3+int(controls))
    a=tuple(i*2+2 for i in range(w))
    b=tuple((w+j)*2+2 for j in range(k))
    left,sign,narrow=(2*(w+k+j+1) for j in range(3))
    if controls:
        on=g.n*2
        left=g.AND(on,left)
        sign=g.AND(on,sign)
        narrow=g.AND(on,narrow)
        b=tuple(g.AND(y,on) for y in b)
    fill=g.AND(sign,g.MUX(narrow,a[-1],a[w//2-1]))
    g.out=list(plan.build(g,a,b,left,fill,narrow))
    return g.prune()


def symbolic(g,w,controls=False,use_narrow=True):
    """Every input is either a constant or the full, unconstrained input bus.

    Reduce the network for every control assignment. Abort on any surviving
    dependence involving two distinct data bits and on every output mismatch.
    This is an exact check for these one-hot networks under binary inputs.
    """
    k=w.bit_length()-1
    check(g.n==w+k+3+int(controls) and len(g.out)==w,'ports')
    tested=0
    for j in range(1<<(g.n-w)):
        on=(j>>(k+3)) if controls else 1
        left=(j>>k)&1 if on else 0
        sign=(j>>(k+1))&1 if on else 0
        narrow=(j>>(k+2))&1 if on and use_narrow else 0
        n=w>>narrow
        displacement=(1-2*left)*(j%n) if on else 0
        pad=2*n*sign
        data=[0]+[2*i for i in range(1,w+1)]+[(j>>i)&1 for i in range(g.n-w)]
        def value(i):return data[i>>1]^(i&1)
        for s,t in g.gates[g.n+1:]:
            x,y=sorted((value(s),value(t)))
            if x==0 or x==y^1:v=0
            elif x==1 or x==y:v=y
            else:raise ArithmeticError('nonliteral data dependency')
            data.append(v)
        expected=[2*(i+1+displacement) if 0<=i+displacement<n else pad for i in range(w)]
        observed=list(map(value,g.out))
        check(observed==expected,'movement contract')
        tested+=1
    return tested

"""Join an arithmetic result to a bidirectional shifter, one wire at a time.

The column with coordinate i is interrupted at exactly one depth c[i].
Count depths from the output. At stage t the active stride is 2^(k-1-t).
The union of columns already interrupted must be invariant under this
stride. Then every path hits exactly one interruption under *every*
rotation. The unused input of the interrupting mux carries either the
arithmetic result or a sign/zero fill synthesized by the very same cell.

No synthesis tools, models or processor files are needed to check the
combinatorial certificate. A separate whole-circuit proof is required.
"""
from functools import lru_cache
from dataclasses import dataclass
from collections import Counter


def require(condition,note):
    if not condition:raise ValueError(note)


@lru_cache(None)
def count(k):
    require(isinstance(k,int) and 0<=k<=7,'size')
    return 1 if k==0 else 1+count(k-1)**2


def encode(cuts):
    """Zero is the terminal at the root. Lower choices split even/odd."""
    w=len(cuts)
    k=w.bit_length()-1
    require(w==1<<k,'power of two')
    if all(v==k for v in cuts):return 0
    require(k>0 and all(type(x) is int and 0<=x<k for x in cuts),'partial root')
    return 1+count(k-1)*encode(cuts[::2])+encode(cuts[1::2])


def decode(k,value):
    require(type(value) is int and 0<=value<count(k),'decision out of range')
    if not value:return (k,)*(1<<k)
    a,b=divmod(value-1,count(k-1))
    return tuple(x for z in zip(decode(k-1,a),decode(k-1,b),strict=True) for x in z)


def fixed(width,t):
    return (int(t),)*width


@lru_cache(16384)
def check(cuts):
    width=len(cuts)
    k=width.bit_length()-1
    require(4<=width<=128 and width==1<<k and all(type(x) is int and 0<=x<=k
                      for x in cuts),'boundary')
    for t in range(k):
        stride=1<<(k-1-t)
        for i,c in enumerate(cuts):
            require((c<=t)==(cuts[(i+stride)%width]<=t),'broken switch partition')
    require(decode(k,encode(cuts))==cuts,'not in decision grammar')
    return k


def slow(cuts):
    """Independent explicit all-path crossing counts."""
    w=len(cuts)
    k=w.bit_length()-1
    for mask in range(w):
        for start in range(w):
            pos=start
            visited=0
            for t in range(k+1):
                if cuts[pos]==t:visited+=1
                if t==k:break
                pos=(pos+(mask&(1<<(k-1-t))))%w
            if pos!=(start+mask)%w or visited!=1:return False
    return True


@dataclass(frozen=True)
class Tables:
    # Controls are count bits (lsb first), left and optional half.
    rotation:tuple
    pad:tuple
    valid:int


@lru_cache(24)
def tables(width,narrow):
    k=width.bit_length()-1
    require(4<=width<=128 and width==1<<k,'movement width')
    rotate=[0]*k
    pad=[[0]*width for _ in range(k+1)]
    n=width*2*(1+int(narrow))
    for i in range(n):
        half=bool(i&(width<<1))
        left=bool(i&width)
        span=width>>int(half)
        delta=i%span*(-1 if left else 1)
        offset=delta%width
        for t in range(k):
            if offset&(1<<(k-1-t)):rotate[t]|=1<<i
        for bit in range(width):
            # No upper lane can feed a lower lane in the result of
            # a half-width instruction. Define it here anyway.
            if bit<span and 0<=bit+delta<span:continue
            pos=bit
            for t in range(k+1):
                pad[t][pos]|=1<<i
                if t<k:pos=(pos+(offset&(1<<(k-1-t))))%width
    return Tables(tuple(rotate),tuple(map(tuple,pad)),(1<<n)-1)


def switch(g,words,result,amount,left,small,active,cuts,syntax='mux'):
    """When active is false, transmit result with no operand assumptions.

    When active is true, transmit the shift, filling every invalid lane
    from result. All fill lanes must have the same value in that case.
    """
    from matrix import Control
    k=check(cuts)
    width=len(cuts)
    require(len(words)==len(result)==width and len(amount)>=k and syntax in
             ('mux','mask','factor','select'),'bad interface')
    info=tables(width,bool(small))
    selector=Control(g,list(amount[:k])+[left]+([small] if small else []))
    xs=list(words)
    for t in range(k,-1,-1):
        if t<k:
            shift=1<<(k-1-t)
            rotate=selector.lower(info.rotation[t])
            enable=g.AND(rotate,active)
            xs=[g.MUX(enable if cuts[i]>t else rotate,v,xs[(i+shift)%width])
                    for i,v in enumerate(xs)]
        for i,d in enumerate(cuts):
            if d!=t:continue
            invalid=selector.lower(info.pad[t][i])
            take=g.AND(active,invalid^1)
            a,b=xs[i],result[i]
            if syntax=='mux':y=g.MUX(take,b,a)
            elif syntax=='mask':y=g.OR(g.AND(take,a),g.AND(take^1,b))
            elif syntax=='factor':y=g.XOR(b,g.AND(take,g.XOR(a,b)))
            else:y=g.MUX(take^1,a,b)
            xs[i]=y
    return xs


def tests():
    from itertools import product
    import random
    for k in range(2,7):
        rng=random.Random(k+9187)
        n=count(k)
        for i in range(n) if n<=1000 else [rng.randrange(n) for _ in range(72)]:
            z=decode(k,i)
            require(check(z)==k and slow(z) and encode(z)==i,'path count')
        if k==2:
            for v in product(range(3),repeat=4):
                try:check(v)
                except ValueError:require(not slow(v),'incomplete grammar')
                else:require(slow(v),'unsound')
        print(1<<k,n,'layouts',flush=True)


if __name__=='__main__':tests()

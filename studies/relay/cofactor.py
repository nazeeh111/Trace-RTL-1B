"""Discover and factor composable unary transitions in arbitrary code bases.

A stage exposes no word-level operators. Each visible output and each
new internal bit is a Boolean function on the valid rows of the previous
code and a new symbol. For a prospective chain variable C we ask for a
pair P,V such that f = P ? (C xor phase) : V on *all* valid rows. V is
unconstrained where P passes the chain variable. The algorithm infers
these masks directly and does not match an adder template.
"""
from pathlib import Path
import sys,time,itertools
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/'cubes'))
from relational import (Graph,Chain,Stage,Universe,sha,raw,require,full,legal,local,digest,extract,
                        lru_cache,Counter,random,math,tuples,code as baseline)
from dataclasses import dataclass


def code():return sha(Path(__file__).read_bytes()+baseline().encode())


@lru_cache(None)
def variables(n):
    require(0<=n<=8,'support')
    return ((1<<(1<<n))-1,tuple(sum(((x>>i)&1)<<x for x in range(1<<n)) for i in range(n)))


def match(word,lo,hi):return not (word&lo or ~word&hi)


@dataclass(frozen=True,slots=True)
class Expr:
    price:int
    depth:int
    mask:int
    op:str
    args:tuple


def choose(g,key,candidate):
    old=g.get(key)
    if old is not None and (old.price,old.depth)<=(candidate.price,candidate.depth):return False
    g[key]=candidate
    return True


def neg(q,allones):
    if q.op=='not':return q.args[0]
    return Expr(q.price,q.depth,allones^q.mask,'not',(q,))


def gate(op,x,y):
    if op=='and':return Expr(x.price+y.price+3,1+max(x.depth,y.depth),x.mask&y.mask,op,(x,y))
    if op=='xor':return Expr(x.price+y.price+6,2+max(x.depth,y.depth),x.mask^y.mask,op,(x,y))
    raise ValueError('gate')


def mux(x,y,z):
    return Expr(x.price+y.price+z.price+7,2+max(x.depth,y.depth,z.depth),(~x.mask&y.mask)|(x.mask&z.mask),
                'mux',(x,y,z))


@lru_cache(8)
def primitives(n):
    """Enumerate small, inexpensive formulae including parity bases."""
    require(1<=n<=5,'window too wide')
    allbits,xs=variables(n)
    g={}
    def put(q):
        if choose(g,q.mask,q):
            y=neg(q,allbits)
            g[y.mask]=y
    put(Expr(0,0,0,'zero',()))
    for j,x in enumerate(xs):put(Expr(0,0,x,'input',(j,)))
    pins=list(g.values())[2:]
    for a,b in itertools.combinations(pins,2):
        put(gate('and',a,b))
        put(gate('xor',a,b))
    for a,b,c in itertools.permutations(pins,3):put(mux(a,b,c))
    # Two joined subformulas for small windows. For large ones keep a
    # restricted grammar, with Shannon expansion as a total fallback.
    if n<=4:
        terms=[q for q in g.values() if q.price<=6]
        for a,b in itertools.combinations(terms,2):
            put(gate('and',a,b))
            if a.price+b.price<=6:put(gate('xor',a,b))
    if n<=3:
        # Saturate the small truth library. Equal-price ties are stable.
        for _ in range(4):
            prior=sum(1+x.price for x in g.values())
            size=len(g)
            for a,b in itertools.combinations(list(g.values()),2):
                put(gate('and',a,b));put(gate('xor',a,b))
            if len(g)==size and sum(1+x.price for x in g.values())==prior:break
        require(len(g)==1<<(1<<n),'incomplete library')
    return tuple(sorted(g.values(),key=lambda q:(q.price,q.depth,q.mask)))


@lru_cache(32768)
def fit(n,lo,hi):
    allbits,xs=variables(n)
    require(not lo&hi and not (lo|hi)&~allbits,'invalid target')
    for q in primitives(n):
        if match(q.mask,lo,hi):return q
    # Select a splitting variable with literals on the smaller side
    # where possible. Each child has strictly fewer specified rows.
    best=None
    for j,x in enumerate(xs):
        a=(lo|hi)&x
        b=(lo|hi)&~x
        if not a or not b:continue
        score=(int(bool(a&lo and a&hi))+int(bool(b&lo and b&hi)),abs(a.bit_count()-b.bit_count()),j)
        if best is None or score<best:best=score
    require(best is not None,'unsplittable target')
    j=best[-1];x=xs[j]
    q=mux(Expr(0,0,x,'input',(j,)),fit(n,lo&~x,hi&~x),fit(n,lo&x,hi&x))
    require(match(q.mask,lo,hi),'truth mismatch')
    return q


def realize(g,wires,expr,memo):
    if expr in memo:return memo[expr]
    op=expr.op
    if op=='input':v=wires[expr.args[0]]
    elif op=='zero':v=0
    else:
        args=[realize(g,wires,q,memo) for q in expr.args]
        if op=='not':v=args[0]^1
        elif op=='and':v=g.AND(*args)
        elif op=='xor':v=g.XOR(*args)
        elif op=='mux':v=g.MUX(*args)
        else:raise ValueError('expression')
    memo[expr]=v
    return v


@lru_cache(8192)
def rows(m,n,source,column):
    """Expand the source cubes against all physical values of their wires."""
    lo,hi=column
    require(not lo&hi and m<<n<=64 and len(source)+n<=6,'row size')
    a=b=0
    for state in range(m):
        for j in range(1<<len(source)):
            if any((z if (j>>k)&1 else o)>>state&1 for k,(z,o) in enumerate(source)):continue
            vals=(1<<(1<<n))-1
            a|=((lo>>(state<<n))&vals)<<(j<<n)
            b|=((hi>>(state<<n))&vals)<<(j<<n)
    require(not a&b,'conflicting cubes')
    return a,b


def remove(word,k,n):
    full,xs=variables(n)
    step=1<<k
    sub=(1<<step)-1
    return sum(((word>>(q*2*step))&sub)<<(q*step) for q in range(1<<(n-1-k)))


def branches(care,n,index):
    return tuple(tuple(remove(v>>(bit<<index),index,n) for v in care) for bit in (0,1))


@dataclass(frozen=True,slots=True)
class Response:
    kind:str
    phase:int
    value:Expr
    enable:Expr|None

    def price(self):
        return self.value.price+(self.enable.price if self.enable else 0)+dict(
             fixed=0,flip=6,passbit=7,general=9)[self.kind]


@lru_cache(16384)
def factor(care,n,index):
    (l0,h0),(l1,h1)=branches(care,n,index)
    positive=l0&h1
    negative=h0&l1
    k=n-1
    allbits,_=variables(k)
    if not positive|negative:
        q=Response('fixed',0,fit(k,l0|l1,h0|h1),None)
    elif not (l0&l1 or h0&h1):
        q=Response('flip',0,fit(k,l0|h1,h0|l1),None)
    elif not (positive and negative):
        # A one-sided obligation permits pass-through if that agrees
        # with the defined branch. Use whichever completion is cheaper.
        phase=int(bool(negative))
        on=positive|negative
        off=(l0|h1) if phase else (h0|l1)
        p=fit(k,off,on)
        v=fit(k,(l0|l1)&~p.mask,(h0|h1)&~p.mask)
        q=Response('passbit',phase,v,p)
    else:
        p=fit(k,(l0&l1)|(h0&h1),positive|negative)
        h=h0|(h1&~p.mask)|(l1&p.mask)
        l=l0|(l1&~p.mask)|(h1&p.mask)
        q=Response('general',0,fit(k,l,h),p)
    for x,(a,b) in enumerate(((l0,h0),(l1,h1))):
        v=q.value.mask
        p=q.enable.mask if q.enable else 0
        if q.kind=='passbit':v=(v&~p)|(p if x^q.phase else 0)
        if q.kind=='flip':v^=allbits if x else 0
        if q.kind=='general':v^=p if x else 0
        require(match(v,a,b),'unary factorization')
    return q


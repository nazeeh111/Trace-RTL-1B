"""Finite symbolic language for control-dependent bitwise circuits.

The same local expression is instantiated on every data lane. A truth
vector over the global inputs can be a leaf, lowered once and shared
across lanes. All child expressions denote total Boolean functions.
"""
from frames import (basis,Frame,lru_cache,Counter,Path,raw,sha,require,Graph,itertools,
                    time,math,dataclass,code as extraction)


def code():return sha(Path(__file__).read_bytes()+extraction().encode())


def variable(i):return ('x',i)


def scalar(word):return ('s',word)


def flip(a,high):
    if a[0]=='s':return scalar(high^a[1])
    if a[0]=='n':return a[1]
    return ('n',a)


def op(key,high,a,b,c=None):
    if key=='mux':
        require(c is not None,'unfilled arm')
        if b==c:return b
        if a==scalar(0):return b
        if a==scalar(high):return c
        if b==flip(c,high):return op('xor',high,a,b)
        if b==scalar(0):return op('and',high,a,c)
        if c==scalar(0):return op('and',high,flip(a,high),b)
        if b==scalar(high):return op('or',high,flip(a,high),c)
        if c==scalar(high):return op('or',high,a,b)
        if all(z[0]=='s' for z in (a,b,c)):
            return scalar((~a[1]&b[1])|(a[1]&c[1]))
        if a[0]=='n':return key,a[1],c,b
        return key,a,b,c
    require(key in ('and','or','xor'),'gate')
    if a==b:return scalar(0) if key=='xor' else a
    if a==flip(b,high):return scalar(0 if key=='and' else high)
    if a[0]=='s' and b[0]=='s':
        p,q=a[1],b[1]
        return scalar({'and':p&q,'or':p|q,'xor':p^q}[key])
    if a[0]=='s':a,b=b,a
    if b==scalar(0):return b if key=='and' else a
    if b==scalar(high):return a if key=='and' else b if key=='or' else flip(a,high)
    if b<a:a,b=b,a
    return key,a,b


def parts(expr):
    stack=[expr]
    seen=set()
    while stack:
        term=stack.pop()
        if term in seen:continue
        seen.add(term)
        if term[0] not in ('x','s'):stack.extend(term[1:])
    return seen


def semantic(expr,d,m):
    q,xs=basis(d)
    full=(q,)*(1<<m)
    memo={}
    def rec(e):
        if e in memo:return memo[e]
        key=e[0]
        if key=='s':ret=tuple(q if e[1]>>i&1 else 0 for i in range(1<<m))
        elif key=='x':ret=(xs[e[1]],)*(1<<m)
        else:
            args=[rec(h) for h in e[1:]]
            if key=='n':ret=tuple(q^v for v in args[0])
            elif key=='mux':ret=tuple((~s&a)|(s&b) for s,a,b in zip(*args,strict=True))
            elif key=='and':ret=tuple(a&b for a,b in zip(*args,strict=True))
            elif key=='or':ret=tuple(a|b for a,b in zip(*args,strict=True))
            elif key=='xor':ret=tuple(a^b for a,b in zip(*args,strict=True))
            else:raise ValueError('unknown expression')
        memo[e]=ret
        return ret
    return rec(expr)


def validate(expr,d,m,rows):
    results=semantic(expr,d,m)
    require(all(not ((lo&t)|(hi&~t)) for (lo,hi),t in zip(rows,results,strict=True)),
            'unmet lane constraints')


@lru_cache(maxsize=131072)
def cof(d,t,i):
    _,xs=basis(d)
    k=1<<i
    a,b=t&~xs[i],t&xs[i]
    return a|(a<<k),b|(b>>k)


@lru_cache(maxsize=131072)
def support(d,t):
    return sum(1<<j for j in range(d) if distinct(*cof(d,t,j)))


def distinct(a,b):return a!=b


@lru_cache(maxsize=65536)
def project(d,t,hide,kind):
    if not hide:return t
    j=(hide&-hide).bit_length()-1
    x,y=cof(d,t,j)
    v={'min':x&y,'max':x|y,'base':x}[kind]
    return project(d,v,hide^(1<<j),kind)


def reduce_support(d,lo,hi):
    mask=0
    for i in range(d):
        a,b=cof(d,lo,i)
        c,e=cof(d,hi,i)
        if not (a&e or b&c):lo=a|b;hi=c|e
        else:mask|=1<<i
    return hi


def complete(d,rows):
    q,xs=basis(d)
    options=set((0,q,*xs,*(x^q for x in xs)))
    choices={}
    for a,b in dict.fromkeys(rows):
        require(not (a&b) and not ((a|b)&~q),'care width')
        options.update([b,q^a,reduce_support(d,a,b),q^reduce_support(d,b,a)])
    counts=Counter(b for a,b in rows if a|b==q)
    for a,b in dict.fromkeys(rows):
        choices[a,b]=min((x for x in options if not (x&a or ~x&b)),
                    key=lambda x:(support(d,x).bit_count(),-counts[x],x))
    return tuple(choices[r] for r in rows)


class Shared:
    """Deterministic shared control logic, using Shannon cofactors."""
    def __init__(self,m,order=()):
        self.m=m
        self.full,self.xs=basis(m)
        self.rank={v:i for i,v in enumerate(order)}
        self.memo={0:scalar(0),self.full:scalar(self.full)}
        for i,x in enumerate(self.xs):
            self.memo[x]=variable(i)
            self.memo[self.full^x]=flip(variable(i),self.full)

    def lower(self,t):
        if t in self.memo:return self.memo[t]
        def key(i):
            a,b=cof(self.m,t,i)
            done=sum(v in self.memo for v in (a,b))
            size=sum(support(self.m,v).bit_count() for v in (a,b))
            return self.rank.get(i,self.m),-done,size,i
        choices=[i for i in range(self.m) if support(self.m,t)>>i&1]
        require(choices,'constant missed')
        i=min(choices,key=key)
        lo,hi=cof(self.m,t,i)
        z=op('mux',self.full,variable(i),self.lower(lo),self.lower(hi))
        self.memo[t]=z
        self.memo[t^self.full]=flip(z,self.full)
        return z


def emit(g,expr,local,global_,memo):
    if expr in memo:return memo[expr]
    key=expr[0]
    if key=='x':v=local[expr[1]]
    elif key=='s':v=global_[expr[1]]
    else:
        args=[emit(g,x,local,global_,memo) for x in expr[1:]]
        if key=='n':v=args[0]^1
        elif key=='mux':v=g.MUX(*args)
        elif key=='and':v=g.AND(*args)
        elif key=='or':v=g.OR(*args)
        elif key=='xor':v=g.XOR(*args)
        else:raise ValueError('gate')
    memo[expr]=v
    return v


def implement(g,expr,controls,words,order=()):
    m=len(controls)
    leaves=sorted(t[1] for t in parts(expr) if t[0]=='s')
    logic=Shared(m,order)
    fixed={0:0,logic.full:1}
    memo={}
    scalars={r:emit(g,logic.lower(r),controls,fixed,memo) for r in leaves}
    return [emit(g,expr,data,scalars,{}) for data in zip(*words,strict=True)]

"""Exact tuple constraints for two replacement signals.

A row may permit *several* of the four output vectors. Masks enumerate
legal rows of each code, indexed by low + 2*high. Treating the two
projections as independent can lose both soundness and good rewrites.
"""
from dataclasses import dataclass
from itertools import combinations
from functools import lru_cache
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for folder in ('agent','recover','credit','engine'):
    if str(ROOT/folder) not in sys.path:sys.path.append(str(ROOT/folder))
from graph import Graph

@lru_cache(None)
def axes(n):
    if not 1<=n<=12:raise ValueError('dimension')
    mask=(1<<(1<<n))-1
    return mask,tuple((mask//((1<<(1<<i))+1))<<(1<<i) for i in range(n))

def parts(a,b,m):
    return m^(a|b),a&~b,b&~a,a&b

def corr(r):
    # Cartesian iff neither diagonal of forbidden corners has an
    # allowed witness in both projections.
    a,b,c,d=r
    return (a&d&~(b&c))|(b&c&~(a&d))

def residual(r,x):
    # Rows which still permit y=0 and y=1, respectively, after binding x.
    a,b,c,d=r
    return (a&~x)|(b&x),(c&~x)|(d&x)

def signed(v,m):
    return v if v<m^v else m^v

def signal(code,x,m):
    return (x[code>>1] if code>=0 else 0)^(m if code&1 else 0)

def step(i,j,k,x,m):
    if k==4:return x[i]^x[j]
    return (x[i]^(m if k&1 else 0))&(x[j]^(m if k&2 else 0))

@dataclass(frozen=True)
class Problem:
    inputs:tuple
    allowed:tuple
    mask:int
    def __post_init__(self):
        a,b,c,d=self.allowed
        if a|b|c|d!=self.mask or min(self.allowed)<0 or self.mask<=0:raise ValueError('incomplete relation')
        if not self.inputs or any(x<0 or x&~self.mask for x in self.inputs):raise ValueError('signals')
    def valid(self,x,y):
        u,v=residual(self.allowed,x)
        return ((u&~y)|(v&y))==self.mask
    def exact(self):
        a,b,c,d=self.allowed
        return not ((a&b)|(c&d)|((a|b)&(c|d)))
    def cartesian(self):
        return not corr(self.allowed)

@dataclass(frozen=True)
class Solution:
    gates:tuple
    roots:tuple
    def run(self,p):
        x=list(p.inputs)
        for i,j,k in self.gates:
            if not (0<=i<j<len(x) and 0<=k<5):raise ValueError('bad gate')
            x.append(step(i,j,k,x,p.mask))
        if len(self.roots)!=2 or any(not -2<=i<2*len(x) for i in self.roots):raise ValueError('bad outputs')
        return tuple(signal(i,x,p.mask) for i in self.roots)
    def verify(self,p):
        if not p.valid(*self.run(p)):raise ArithmeticError('tuple violates contract')
        return self
    def prune(self,n):
        used={r>>1 for r in self.roots if r>=0}
        for k in range(len(self.gates)-1,-1,-1):
            if k+n in used:used.update(self.gates[k][:2])
        table={i:i for i in range(-1,n)}
        gates=[]
        for k,(i,j,v) in enumerate(self.gates,n):
            if k in used:
                table[k]=len(gates)+n
                gates.append((table[i],table[j],v))
        return Solution(tuple(gates),tuple((table[k>>1]<<1)^(k&1) for k in self.roots))
    def charge(self):
        return sum(17 if k==4 else 10 for i,j,k in self.gates)
    def emit(self,graph,cols):
        live=list(cols)
        for i,j,k in self.gates:
            a,b=live[i],live[j]
            live.append(graph.XOR(a,b) if k==4 else graph.AND(a^(k&1),b^(k>>1)))
        return tuple(signal(i,live,1) for i in self.roots)

def options(x,m):
    yield -2,0
    yield -1,m
    for i,v in enumerate(x):
        yield 2*i,v
        yield 2*i+1,m^v

def close(x,p):
    m=p.mask
    for i,u in options(x,m):
        a,b=residual(p.allowed,u)
        if a|b!=m:continue
        care=a^b
        on=b&care
        if on==0:return i,-2
        if on==care:return i,-1
        for j,v in enumerate(x):
            z=v&care
            if z==on:return i,2*j
            if z==a&care:return i,2*j+1
    return None

def candidates(x,m,first=0):
    known={0,m,*x,*(m^v for v in x)}
    for i,j in combinations(range(len(x)),2):
        if j<first:continue
        for k in range(5):
            v=step(i,j,k,x,m)
            if v in known:continue
            known.add(v);known.add(v^m)
            yield v,(i,j,k)

def finish(x,p):
    # All networks costing at most one more AND or XOR. Serve both
    # outputs, including the case where a new gate is used twice.
    roots=close(x,p)
    if roots is not None:return (),roots
    best=None
    for v,g in candidates(x,p.mask):
        for bit in range(2):
            a=v^(p.mask if bit else 0)
            c=2*len(x)+bit
            lo,hi=residual(p.allowed,a)
            if lo|hi==p.mask:
                care=lo^hi
                for j,w in options(x+(v,),p.mask):
                    if not (w^hi)&care:
                        best=(g,),(c,j)
                        break
            if best is None or best[0][0][2]==4:
                aa,bb,cc,dd=p.allowed
                lo,hi=residual((aa,cc,bb,dd),a)
                if lo|hi==p.mask:
                    care=lo^hi
                    for i,w in options(x,p.mask):
                        if not (w^hi)&care:
                            best=(g,),(i,c)
                            break
            if best and best[0][0][2]!=4:return best
    return best


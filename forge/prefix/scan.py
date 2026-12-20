"""Generate ordered parallel scans with independently coded carry rails.

Represent each bit interval by the two Boolean images of its carry-in
and an exact propagation predicate. Every image can use a different
factorization. Only the requested images are generated. No variable is
introduced on the RTL boundary.
"""
from functools import lru_cache
from pathlib import Path
import hashlib,sys,random,math
ROOT=Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT/'agent'))
from graph import Graph

def stamp():
    return hashlib.sha256(Path(__file__).read_bytes()+(ROOT/'agent/graph.py').read_bytes()).hexdigest()

def span(k,style):
    """Number of bits in the high interval, before the incoming prefix."""
    if k==1:return 1
    power=1<<((k-1).bit_length()-1)
    if style=='ripple':return 1
    if style=='brent':return min(k&-k,power)
    if style=='kogge':return power
    if style=='sklansky':return k-power
    if style=='balanced':return k//2
    if style=='han':return 1 if k%2 else (1 if k==2 else 2*span(k//2,'kogge'))
    if style.startswith('chain'):
        z=int(style[5:])
        return min(z,k) if k%z==0 else 1
    if style.startswith('block'):
        z=int(style[5:])
        return z*span(k//z,'brent') if k%z==0 else 1
    raise ValueError('tree')

TREES=('ripple','brent','kogge','sklansky','balanced','han','chain3','chain5','block2','block3','block4','block6')
RAILS=5

def schedule(n,tree,rail):
    if not 0<=rail<RAILS:raise ValueError('rail')
    return tuple((span(k,tree),rail,rail,0) for k in range(1,n+1))

def mutate(plan,r):
    """New segment boundaries, recoding, and subtree exchange."""
    n=len(plan)
    x=list(plan)
    for _ in range(1+r.randrange(4)):
        i=r.randrange(n)
        j=min(n,i+r.choice([1,1,2,3,4,8,16,n]))
        edit=r.randrange(6)
        rail=r.randrange(RAILS)
        subtree=r.randrange(4)
        tree=r.choice(TREES)
        period=r.randrange(1,min(n,10)+1)
        for k in range(i,j):
            dist,a,b,c=x[k]
            if edit==0:dist=span(k+1,tree)
            if edit==1:dist=min(k+1,1+r.randrange(1+min(k,12)))
            if edit==2:a=rail
            if edit==3:b,c=rail,subtree
            if edit==4:a=b=rail
            if edit==5:dist=min(k+1,period) if (k+1)%period==0 else 1
            x[k]=(dist,a,b,c)
    return tuple(x)

def realize(g,a,b,cin,plan,sub=None):
    """Sum and carry-out. In dual mode return a borrow when sub is high.

    Leaves in dual mode use a XOR sub as the first operand to majority.
    (a XOR sub) + b propagates carries of a+b for addition and borrows
    of a-b for subtraction. The visible sum uses the original a in both.
    """
    n=len(a)
    if not n or n!=len(b) or len(plan)!=n:raise ValueError('width')
    if any(not 1<=d<=i or not 0<=u<RAILS or not 0<=v<RAILS or not 0<=s<4
           for i,(d,u,v,s) in enumerate(plan,1)):raise ValueError('topology')
    p=[g.XOR(x,y) for x,y in zip(a,b)]
    def cut(lo,hi):
        width=hi-lo
        if width<2:raise ValueError('leaf')
        t=plan[hi-1][3]
        size=(width//2,span(width,'kogge'),1,span(width,'sklansky'))[t]
        return hi-size
    @lru_cache(None)
    def rail(lo,hi,mode):
        # modes 0, 1 and 2 are F(0), F(1) and exact propagation
        if hi-lo==1:
            if mode==2:return g.XOR(p[lo],sub) if sub is not None else p[lo]
            x=g.XOR(a[lo],sub) if sub is not None else a[lo]
            return (g.OR if mode else g.AND)(x,b[lo])
        mid=cut(lo,hi)
        low=rail(lo,mid,mode)
        if mode==2:return g.AND(low,rail(mid,hi,2))
        return transfer(mid,hi,low,plan[hi-1][2])
    def transfer(lo,hi,x,style):
        if x in (0,1):return rail(lo,hi,x)
        if style==0:
            return g.OR(rail(lo,hi,0),g.AND(x,rail(lo,hi,2)))
        if style==1:
            return g.OR(rail(lo,hi,0),g.AND(x,rail(lo,hi,1)))
        if style==2:
            return g.AND(rail(lo,hi,1),g.OR(x,rail(lo,hi,0)))
        if style==3:
            equal=b[lo] if hi==lo+1 else rail(lo,hi,0)
            return g.MUX(rail(lo,hi,2),equal,x)
        return g.AND(rail(lo,hi,1),g.OR(x,rail(lo,hi,2)^1))
    carry=[cin]
    try:
        for i,(d,v,_,_) in enumerate(plan,1):
            carry.append(transfer(i-d,i,carry[i-d],v))
        return [g.XOR(x,y) for x,y in zip(p,carry)],carry[-1]
    finally:rail.cache_clear()

def digest(b):return hashlib.sha256(b).hexdigest()

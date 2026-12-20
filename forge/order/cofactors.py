"""Eliminate a variable across signed truth tables, sharing all cofactors."""
from pathlib import Path
from functools import lru_cache
import ctypes,hashlib,numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
FIELDS=16

@lru_cache(None)
def library():
    fn=ctypes.CDLL(str(HERE/'orders.so')).measures
    fn.argtypes=[ctypes.c_int,ctypes.c_int,np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS'),
                 ctypes.c_int,np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')]
    fn.restype=ctypes.c_int
    return fn

def key(*extra):
    h=hashlib.sha256()
    for f in (Path(__file__),HERE/'orders.cpp',*extra):h.update(Path(f).read_bytes())
    return h.hexdigest()

def records(n,roots,full=False):
    if (not 2<=n<=14 or full and n>10 or not 1<=len(roots)<=192 or
        any(x<0 or x.bit_length()>1<<n for x in roots)):raise ValueError('cofactor input')
    width=((1<<n)+7)//8
    a=np.frombuffer(b''.join(x.to_bytes(width,'little') for x in roots),np.uint8).reshape(len(roots),width)
    src=np.unpackbits(a,axis=1,count=1<<n,bitorder='little')
    values=np.zeros((1<<n if full else 1+n,n,FIELDS),np.int32)
    if library()(n,len(roots),np.ascontiguousarray(src),int(full),values):raise ArithmeticError('cofactor lattice')
    return values

@lru_cache(None)
def axes(n):
    m=(1<<(1<<n))-1
    pins=[]
    for k in range(n):
        v=1<<(1<<k)
        pins.append((m//(v+1))*v)
    return m,tuple(pins)

def canonical(n,roots):
    m,pins=axes(n)
    return tuple(sorted({min(x,x^m) for x in roots}-{0,*(x^m for x in pins)}))

def project(x,j,n):
    m,pins=axes(n)
    s=1<<j
    a=x&~pins[j]
    b=(x>>s)&~pins[j]
    # Compact pairs of consecutive blocks, removing one input dimension.
    for k in range(j+1,n):
        low=m^pins[k]
        mask=low&~pins[k-1]
        high=pins[k]&~pins[k-1]
        a=(a&mask)|((a&high)>>(1<<(k-1)))
        b=(b&mask)|((b&high)>>(1<<(k-1)))
    return a,b

def split(n,roots,j):
    if not 0<=j<n:raise ValueError('axis')
    m,_=axes(n-1)
    total=0;terms=[]
    for root in canonical(n,roots):
        a,b=project(root,j,n)
        terms.extend((a,b))
        if a==b:continue
        if a in (0,m) or b in (0,m):total+=4
        elif a^b==m:total+=6
        else:total+=7
    return total,canonical(n-1,terms)

@lru_cache(None)
def layout(n):
    return [np.array([[s]+[s|1<<j for j in range(n) if not s>>j&1]
                  for s in range(1<<n) if s.bit_count()==n-k],np.int32) for k in range(1,n+1)]

def solve(matrix):
    end,n,_=matrix.shape
    if end!=1<<n:raise ValueError('need full lattice')
    cost=matrix[:,:,14]
    value=np.zeros(end,np.int32)
    choices=np.full_like(cost,-1)
    for block in layout(n):
        head=block[:,0]
        todo=block[:,1:]
        axes=np.where(((head[:,None]>>np.arange(n))&1)==0)[1].reshape(todo.shape)
        index=head[:,None],axes
        q=cost[index]+value[todo]
        value[head]=q.min(1)
        choices[index]=q
    return value,choices

def gather(matrix,mask):
    n=matrix.shape[1]
    idx=np.flatnonzero((mask>>np.arange(n)&1)==0)
    rows=[mask]+[mask|1<<int(k) for k in idx]
    return matrix[rows][:,idx]

def walk(matrix,order):
    n=matrix.shape[1]
    if sorted(order)!=list(range(n)):raise ValueError('order')
    cost=mask=0
    for i in order:
        cost+=int(matrix[mask,i,14]);mask|=1<<int(i)
    return cost

def trail(n,roots,order):
    if sorted(order)!=list(range(n)):raise ValueError('plan')
    inputs=list(range(n))
    result=0
    for k in order:
        i=inputs.index(k)
        score,roots=split(len(inputs),roots,i)
        result+=score
        inputs.remove(k)
    return result

def construct(g,pins,roots,order):
    """Materialize an ordered cofactor DAG. Reuse signed intermediate nodes."""
    n=len(pins)
    if sorted(order)!=list(range(n)):raise ValueError('plan')
    at=list(range(n));positions=[]
    for j in order:
        positions.append(at.index(j));at.remove(j)
    @lru_cache(None)
    def emit(depth,v):
        width=n-depth
        m,axes_=axes(width)
        if v==0:return 0
        if v>v^m:return emit(depth,v^m)^1
        if v^m in axes_:
            k=axes_.index(v^m)
            return pins[sorted(order[depth:])[k]]^1
        i=positions[depth]
        a,b=project(v,i,width)
        lo=emit(depth+1,a)
        return lo if a==b else g.MUX(pins[order[depth]],lo,emit(depth+1,b))
    try:return [emit(0,v) for v in roots]
    finally:emit.cache_clear()

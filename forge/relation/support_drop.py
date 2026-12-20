"""Find joint interventions that can remove different dependencies.

A legal code names two replacement bits. To forget input i at the
first root and j at the second, the four rows of each i,j square must
share two horizontal and two vertical edge values. Test all sixteen
assignments in parallel across squares. Return the exact projection
onto each separate row, keeping every code with a synchronized witness.

After projection the decoder need not preserve equality across rows.
It must change at least one of the inner functions, and still satisfy
the entire original intervention relation. Only external outputs matter.
"""
from functools import lru_cache
from itertools import product

@lru_cache(None)
def masks(n):
    if not 1<=n<=10:raise ValueError('support width')
    m=(1<<(1<<n))-1
    return m,tuple((1<<i,m//((1<<(1<<i))+1)) for i in range(n))

def other(y,axis):
    s,w=axis
    return ((y>>s)&w)|((y&w)<<s)

def project(allowed,axes,i,j):
    def across(k,table):return tuple(other(y,axes[k]) for y in table)
    if i is None or j is None:
        z=across(j if i is None else i,allowed)
        delta=1 if i is None else 2
        return tuple(y&(z[k]|z[k^delta]) for k,y in enumerate(allowed))
    xi=across(i,allowed)
    if i==j:return tuple(y&z for y,z in zip(allowed,xi,strict=True))
    yj=across(j,allowed)
    diag=across(j,xi)
    result=[0]*4
    for a,b,c,d in product((0,1),repeat=4):
        # Code a+2*b here, a+2*d at i, c+2*b at j and c+2*d opposite.
        result[a+2*b]|=allowed[a+2*b]&xi[a+2*d]&yj[c+2*b]&diag[c+2*d]
    return tuple(result)

def merge(rows):
    a,b,c,d=rows
    return a|b|c|d

def intervene(n,allowed,goal,*,mode='square'):
    if mode not in ('square','single','point','plain'):raise ValueError('projection')
    m,axes=masks(n)
    x,y=goal
    original=(m^(x|y),x&~y,y&~x,x&y)
    if merge(allowed)!=m or min(allowed)<0 or any(v&~z for v,z in zip(original,allowed)):
        raise ValueError('old assignment')
    choices=tuple(v&~z for v,z in zip(allowed,original))
    if mode=='plain' or not merge(choices):return allowed,dict(closed=not bool(merge(choices)))
    vital=[[k for k,axis in enumerate(axes) if other(w,axis)!=w] for w in goal]
    def try_axes(pair):
        a,b=pair
        row=project(allowed,axes,a,b)
        if merge(row)!=m:return
        # A synchronized completion exists everywhere. Drop the incumbent
        # on a row admitting a non-incumbent witness if it still survives.
        forced=merge(tuple(v&~z for v,z in zip(original,row)))
        t=sum(r.bit_count() for r in row)
        flex=sum((v&~k).bit_count() for v,k in zip(row,original))
        return (int(bool(forced)),t,flex),row,pair
    best=None
    groups=[]
    if mode=='square':groups.append(product(*vital))
    if mode in ('single','square'):
        groups.append([(k,None) for k in vital[0]]+[(None,k) for k in vital[1]])
    for group in groups:
        best=max((q for pair in group if (q:=try_axes(pair))),key=lambda q:q[0],default=None)
        if best is not None:break
    _,row,(a,b)=best or ((),allowed,(None,None))
    forced=merge(tuple(v&~z for v,z in zip(original,row)))
    if not forced:
        possible=merge(tuple(v&~k for v,k in zip(row,original)))
        if not possible:raise ArithmeticError('lost novel code')
        # Choose a row on a disappearing dependency whenever available.
        border=0
        for word,i in zip(goal,(a,b)):
            if i is not None:border|=word^other(word,axes[i])
        possible=(possible&border) or possible
        pick=possible&-possible
        row=tuple(v&~(k&pick) for v,k in zip(row,original))
    if merge(row)!=m or any(v&~z for v,z in zip(row,allowed)) or all(not (z&~v) for v,z in zip(row,original)):
        raise ArithmeticError('invalid intervention')
    return row,dict(restricted=True,paired=int(a is not None and b is not None),
                    axes=int(a is not None)+int(b is not None),forced=forced.bit_count())


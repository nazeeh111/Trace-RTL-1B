"""Expose the internal pair that should be rewritten next.

The input is a verified program for a two-output relation. A decision can
replace any two of its gates, including an ancestor and descendant, by a
common new signal and two expressions using it. Replay the *whole*
relation, including all reconvergent fanout. No independent per-output
don't-cares or external assumptions. Every join is independently checked
on the original rows after reconstruction.
"""
from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from collections import Counter
import ctypes as C
import hashlib
import sys

HERE=Path(__file__).resolve().parent
RELATION=HERE.parents[1]/'forge'/'relation'
if str(RELATION) not in sys.path:sys.path.append(str(RELATION))
from specification import Problem,Solution,step,signal,parts,corr

AUX=20
ABSENT=-3


def code():
    return hashlib.sha256(Path(__file__).read_bytes()+(HERE/'exchange.cpp').read_bytes()+
             (RELATION/'specification.py').read_bytes()).hexdigest()


def check(ok,msg):
    if not ok:raise ValueError(msg)


def replay(p,w,fixed):
    values=list(p.inputs)
    for j,(a,b,k) in enumerate(w.gates,len(values)):
        values.append(fixed[j] if j in fixed else step(a,b,k,values,p.mask))
    return tuple(signal(r,values,p.mask) for r in w.roots),tuple(values)


def valid_bits(permit,x,y):
    a,b,c,d=permit
    return (a&~x&~y)|(b&x&~y)|(c&~x&y)|(d&x&y)


@dataclass(frozen=True)
class Opening:
    i:int
    j:int
    labels:tuple
    relation:Problem
    old:tuple
    removed:int
    freedom:int
    coupled:int

    def flags(self,u,v):
        ok=self.relation.valid
        a,b=self.old
        return int(not ok(u,b))+2*int(not ok(a,v))+4*int(u!=a)+8*int(v!=b)


def openings(p,w):
    """Exact relation on a pair of gates, keeping every unaffected wire."""
    w.verify(p)
    n=len(p.inputs)
    check(2<=n<=10 and len(w.gates)<=10 and p.mask.bit_length()<=256,'width')
    check(w==w.prune(n),'dead input program')
    _,x=replay(p,w,{})
    reach=[1<<k for k in range(n)]
    for j,(a,b,k) in enumerate(w.gates,n):
        reach.append((1<<j)|reach[a]|reach[b])
    for i,j in combinations(range(n,len(x)),2):
        allowed=[]
        for h in range(4):
            y,_=replay(p,w,{i:p.mask if h&1 else 0,j:p.mask if h&2 else 0})
            allowed.append(valid_bits(p.allowed,*y))
        cut=(1<<i)|(1<<j)
        labels=tuple(k for k,z in enumerate(reach) if not z&cut)
        r=Problem(tuple(x[k] for k in labels),tuple(allowed),p.mask)
        old=(x[i],x[j])
        check(r.valid(*old),'old values not feasible')
        live={v>>1 for v in w.roots if v>=0}
        for k in reversed(range(n,len(x))):
            if k!=i and k!=j and k in live:live.update(w.gates[k-n][:2])
        removed=sum(t in (i,j) or t not in live for t in range(n,len(x)))
        free=sum(v.bit_count() for v in allowed)-p.mask.bit_count()
        yield Opening(i,j,labels,r,old,removed,free,corr(allowed).bit_count())


@lru_cache(1)
def engine():
    lib=C.CDLL(str(HERE/'_exchange.so'))
    pi,pu=C.POINTER(C.c_int),C.POINTER(C.c_uint64)
    lib.exchange.argtypes=[C.c_int]*4+[C.c_uint64,pi,pu,pi,pi]
    lib.exchange.restype=C.c_int
    return lib


def joined(h,flavor=3,cap=6,seed=0):
    r=h.relation
    n=len(h.labels)
    check(n==len(r.inputs) and 1<=n<=20 and 0<r.mask.bit_length()<=256 and
          1<=cap<=16384 and 1<=flavor<=3 and r.valid(*h.old),'join domain')
    length=1 if r.mask.bit_length()<=64 else 2 if r.mask.bit_length()<=128 else 4
    values=(r.mask,*r.allowed,*h.old,*r.inputs)
    binary=b''.join(x.to_bytes(32,'little') for x in values)
    check(sys.byteorder=='little','native bit order')
    buf=(C.c_uint64*(4*len(values))).from_buffer_copy(binary)
    labels=(C.c_int*n)(*h.labels)
    result=(C.c_int*(16*cap))()
    counts=(C.c_int*4)()
    m=engine().exchange(length,n,flavor,cap,seed,labels,buf,result,counts)
    check(0<=m<=4*cap and m==sum(min(d,cap) for d in counts),'join implementation')
    return tuple(tuple(result[i:i+4]) for i in range(0,4*m,4)),tuple(counts)


def unpack(q):
    check(2048<=q<12288,'operator encoding')
    op=q//2048-1
    a,b=q//64%32,q//2%32
    check(0<=a<b<=AUX and 0<=op<=4,'operands')
    return a,b,op,q&1


def semantics(h,move):
    """Evaluate a candidate in the original, uncompacted observation rows."""
    aux,u,v,flags=move
    r=h.relation
    values=dict(zip(h.labels,r.inputs,strict=True))
    def expr(q):
        if q<2048:
            check(-2<=q<2*AUX+2,'reference')
            value=0 if q<0 else values[q>>1]
            return value^(r.mask if q&1 else 0)
        a,b,op,pol=unpack(q)
        return step(a,b,op,values,r.mask)^(r.mask if pol else 0)
    if aux!=ABSENT:values[AUX]=expr(aux)
    pair=expr(u),expr(v)
    check(r.valid(*pair) and flags==h.flags(*pair),'illegal replacement')
    return pair


class Builder:
    """Signed structural hashing. Constants use the program's -2, -1 pins."""
    def __init__(self,n):
        self.n=n
        self.gates={}
    def put(self,x,y,xor):
        if x>y:x,y=y,x
        if xor:
            if x<0:return y^(x&1)
            if x>>1==y>>1:return -2^(x^y)
            k=4
            sign=(x^y)&1
        else:
            if x==-2 or x==y^1:return -2
            if x==-1 or x==y:return y
            k=(x&1)+2*(y&1)
            sign=0
        g=(x>>1,y>>1,k)
        check(0<=g[0]<g[1]<self.n+len(self.gates),'gate order')
        return 2*self.gates.setdefault(g,self.n+len(self.gates))+sign
    def gate(self,x,y,k):
        if k==4:return self.put(x,y,True)
        return self.put(x^(k&1),y^(k>>1),False)
    def finish(self,roots):
        return Solution(tuple(self.gates),tuple(roots)).prune(self.n)


def splice(p,w,h,move,strict=True):
    """Construct from independent columns first, then evaluate descendants."""
    n=len(p.inputs)
    mk=Builder(n)
    ids={k:2*k for k in range(n)}
    aux,u,v,flags=move
    if strict:pair=semantics(h,move)
    def expr(q):
        if q<0:
            check(q in (-1,-2),'constant')
            return q
        if q<2048:return ids[q>>1]^(q&1)
        a,b,k,s=unpack(q)
        return mk.gate(ids[a],ids[b],k)^s
    def retain(j):
        a,b,k=w.gates[j-n]
        ids[j]=mk.gate(ids[a],ids[b],k)
    for j in h.labels:
        if j>=n:retain(j)
    if aux!=ABSENT:ids[AUX]=expr(aux)
    ids[h.i],ids[h.j]=expr(u),expr(v)
    for j in range(n,n+len(w.gates)):
        if j not in ids:retain(j)
    final=mk.finish([expr(q) for q in w.roots]).verify(p)
    if strict:
        wanted,_=replay(p,w,dict(zip((h.i,h.j),pair,strict=True)))
        check(final.run(p)==wanted,'substitution changed semantics')
    return final


def fingerprint(n,w):
    """Ordered outputs. Ignore interleavings of independent gates."""
    next_id={}
    def visit(q):
        if q<2*n:return q
        j=q>>1
        if j not in next_id:
            a,b,k=w.gates[j-n]
            u=visit(2*a)
            v=visit(2*b)
            next_id[j]=(u,v,k)
        return next_id[j],q&1
    return tuple(visit(q) for q in w.roots)


def proposals(p,w,limit=10,flavor=3,cap=3,seed=0,audit=False,stats=None):
    """Primitive neighborhoods. A hash cap bounds each edit type per pair."""
    check(2<=len(w.gates)<=limit<=10,'neighborhood bound')
    if stats is None:stats=Counter()
    seen={fingerprint(len(p.inputs),w)}
    for h in openings(p,w):
        records,counts=joined(h,flavor,cap,seed)
        stats.update(pairs=1,rows=h.relation.mask.bit_count(),tested=sum(counts),
                     loose=int(bool(h.freedom)),joint=int(bool(h.coupled)),
                     strict=counts[1]+counts[3],sampled=len(records))
        for move in records:
            z=splice(p,w,h,move,audit)
            if len(z.gates)>limit:continue
            k=fingerprint(len(p.inputs),z)
            if k in seen:continue
            seen.add(k)
            stats.update(distinct=1,shared=int(move[0]!=ABSENT),both=int(move[-1]&3==3),
                         longer=int(len(z.gates)>len(w.gates)),dearer=int(z.charge()>w.charge()))
            yield h,move,z


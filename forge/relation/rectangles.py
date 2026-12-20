"""A program grammar for broadcast logic.

An instruction emits a private Boolean atom d and a set of column
assignments b. The product b AND d contributes to identical functions
of separate private pins. Program overlap is free, over-coverage illegal.
After selecting the phase every instruction must cover a new cell. The
stopping condition is exact, independent of the action distribution.
"""
from sheets import (dictionary,Graph,Lane,Cone,decoder,emit,project,cover,axes)
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import hashlib,math

def fingerprint():
    d=Path(__file__).parent
    return hashlib.sha256(b''.join((d/f).read_bytes() for f in
        ('rectangles.py','sheets.py','specification.py','../agent/graph.py'))).hexdigest()

def tiled(d,b,width):
    value=0
    while b:
        i=b&-b;b-=i
        value|=d<<((i.bit_length()-1)*width)
    return value

def control_cost(c,m):
    mask,z=axes(c)
    if m in (0,mask):return 0
    if m in dictionary(c):return dictionary(c)[m][0]
    changes=sum((m&col)!=((m&~col)<<(1<<i)) for i,col in enumerate(z))
    return max(0,changes-1)+min((m.bit_count()-1),(mask^m).bit_count()-1)*.35

@dataclass(frozen=True)
class Term:
    d:int
    b:int
    cells:int
    cost:int
    fixed:float

@dataclass(frozen=True)
class Matrix:
    c:int
    p:int
    target:tuple
    lanes:int
    def __post_init__(self):
        if (not 1<=self.p<=5 or not 2<=self.c<=6 or self.p+self.c>9
             or len(self.target)!=1<<self.c or not 1<=self.lanes<=256
             or any(x<0 or x>axes(self.p)[0] for x in self.target)):
            raise ValueError('matrix shape')
    def active(self,inv):
        mask=axes(self.p)[0]
        return tuple(v^(inv*mask) for v in self.target)
    def residual(self,inv):
        width=1<<self.p
        return sum(v<<(i*width) for i,v in enumerate(self.active(inv)))

@lru_cache(4096)
def options(c,p,target):
    allcols,axis=axes(c);whole=axes(p)[0]
    cheap=(*axis,*(x^allcols for x in axis))
    choices=[]
    for d,shape in dictionary(p).items():
        maximal=sum(1<<j for j,v in enumerate(target) if d&~v==0)
        if not maximal:continue
        # In addition to the largest legal mask, expose cheaper signals
        # that are large enough to pay for a second term.
        cols=[maximal]
        if maximal!=allcols:
            cols.extend(v for v in cheap if v!=maximal and v&~maximal==0)
        for mask in cols:
            cost=1+shape[0]+int(mask!=allcols and d!=whole)
            choices.append(Term(d,mask,tiled(d,mask,1<<p),cost,control_cost(c,mask)))
    return tuple(choices)

def catalog(task,inv):
    target=task.active(inv)
    items=options(task.c,task.p,target)
    total=0
    for item in items:total|=item.cells
    if total!=task.residual(inv):return ()
    return items

def original(task):
    choices=[]
    for phase in (0,1):
        z=cover(task.p,task.active(phase))
        if z is None or not z[1]:continue
        cost,terms=z
        items=catalog(task,phase)
        index={(v.d,v.b):i for i,v in enumerate(items)}
        choices.append((cost,len(terms),phase,tuple(sorted(index[pair] for pair in terms))))
    if not choices:return
    return min(choices)[2:]

def lane(task,program,q=None,x=None,y=None):
    inv,seq=program
    if inv not in (0,1) or not seq or len(seq)!=len(set(seq)):raise ValueError('program')
    choices=catalog(task,inv)
    if min(seq)<0 or max(seq)>=len(choices):raise ValueError('atom')
    terms=tuple((choices[i].d,choices[i].b) for i in seq)
    row=Lane(q,x or tuple(range(1,task.c+1)),y or tuple(range(task.c+1,task.c+task.p+1)),
             inv,task.active(inv),terms,sum(choices[i].cost for i in seq)-1)
    project([row],{})
    return row

def realize(task,program):
    sample=lane(task,program)
    g=Graph(task.c+task.p*task.lanes)
    pins=[v*2 for v in sample.address]
    controls=decoder(g,pins,task.c,[b for _,b in sample.terms],())
    for i in range(task.lanes):
        local={v:2*(v+i*task.p) for v in sample.local}
        g.out.append(emit(g,local,sample,controls))
    return g.prune()

def check_graph(task,g):
    """Check the entire support of every output, even for very wide banks."""
    if g.n!=task.c+task.p*task.lanes or len(g.out)!=task.lanes:raise ValueError('I/O')
    mask,z=axes(task.c+task.p)
    wanted=task.residual(0)
    for i,root in enumerate(g.out):
        vals={0:0}
        vals.update({t+1:z[task.p+t] for t in range(task.c)})
        vals.update({task.c+1+i*task.p+t:z[t] for t in range(task.p)})
        def read(lit):
            k=lit>>1
            if k not in vals:
                if k<=g.n:raise ArithmeticError('foreign lane')
                a,b=g.gates[k]
                vals[k]=read(a)&read(b)
            return vals[k]^(mask if lit&1 else 0)
        if read(root)!=wanted:raise ArithmeticError('incorrect bank implementation')

def prune(program,task):
    phase,seq=program
    items=catalog(task,phase)
    result=set(seq)
    for i in sorted(seq,key=lambda j:-(items[j].cost+items[j].fixed/task.lanes)):
        rest=items[i].cells
        for k in result-{i}:rest&=~items[k].cells
        if not rest:result.remove(i)
    return phase,tuple(sorted(result))

def proxies(task,program):
    phase,seq=program
    items=catalog(task,phase)
    selected=[items[i] for i in seq]
    local=task.lanes*(sum(x.cost for x in selected)-1)
    dec=sum(control_cost(task.c,i) for i in set(x.b for x in selected))
    return local+dec,local


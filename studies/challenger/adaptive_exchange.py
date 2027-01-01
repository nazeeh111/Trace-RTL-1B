"""Share the zero coarse displacement with the arithmetic decoder.

Split the count at bit r. For a right shift use a residual right shift
by l followed by a coarse displacement q*2**r. For a left shift one
valid residual is a right shift by (2**r-1)-l followed by the displacement
-q*2**r-(2**r-1). The lower lanes of this intermediate bus must survive
below position zero. Another option uses signed residuals and no spill.

The arithmetic cell can provide a term at the zero coarse displacement.
Its existing response controls then encode the zero symbol on a live
shift and sign fill on a coarse overflow. All nonzero displacements run
beside the carry path and are silent on non-shift operations.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from adaptive_digits import condense,cover,any_order
from adaptive_joint import (Factored,Graph,Control,require,sha,mask,padded,combine)
from motion import component


def code():return sha(Path(__file__).read_bytes())


@dataclass(frozen=True)
class CoarseCell(Factored):
    selectors:tuple
    pad:tuple

    def table(self,ctrl,overrides=None,emitted=None):
        require(type(overrides) is int and 0<=overrides<len(self.pad),'coarse lane')
        g=ctrl.g
        z=[g.OR(ctrl.lower(v),q) for v,q in zip(self.packed,self.selectors,strict=True)]
        for j in (4,5):z[j]=g.OR(z[j],self.pad[overrides])
        return z


def residual(g,x,low,left,fill,biased,order):
    """Carry an extended word for the biased program and trim only safe wires."""
    zero=(1<<len(low))-1 if biased else 0
    w=len(x)
    @lru_cache(None)
    def signals(j):
        amount=low[j]
        if biased:return g.XOR(amount,left)
        return amount^1,g.AND(left,amount),g.AND(left^1,amount)
    @lru_cache(None)
    def at(j,i):
        if j==len(low):return x[i] if 0<=i<w else fill
        step=1<<j
        if biased:
            if i>=w or i< -zero:return fill
            return g.MUX(signals(j),at(j+1,i),at(j+1,i+step))
        if not 0<=i<w:return fill
        hold,down,up=signals(j)
        return condense(g,[(hold,at(j+1,i)),(down,at(j+1,i-step)),(up,at(j+1,i+step))],order)
    return {i:at(0,i) for i in range(-zero,w)}


def integrate(block,d,g,ctrl,words,tree,bus,pass_signal,pad,position,span):
    """Deliver each coarse group's sign or data through a single response."""
    ov={i:i//span for i in range(d.w)}
    if isinstance(block,Factored):
        style='term' if position==0 else 'before'
        b,pos=component(block,d,style)
        all_moves=mask(bool(t) for t in d.moves)
        custom=[]
        for q in b.packed:
            require(q&all_moves in (0,all_moves),'movement encoding')
            custom.append(pass_signal if q&all_moves else 0)
        masked=tuple(q&~all_moves for q in b.packed)
        c=CoarseCell(**{**vars(b),'packed':masked},selectors=tuple(custom),pad=pad)
        active=bus if pos>=0 else tuple(g.AND(pass_signal,q) for q in bus)
        p=pos if position<2 else -2
        return c.wires(ctrl,words,tree,extensions=ov,feed=(active,p))[0]
    # The two-cofactor cell does not generally expose a projection term.
    # It can still run beside the shift datapath.
    y=padded(block,d,0).wires(ctrl,words,tree)[0]
    return [g.OR(z,g.OR(g.AND(pass_signal,q),pad[i//span]))
            for i,(z,q) in enumerate(zip(y,bus,strict=True))]


@dataclass
class Exchange:
    d:object
    block:object
    tree:object
    shape:int
    position:int

    def insert(self,g,ctrl,words,net,order):
        require(not order and net is None,'internal switches')
        d=self.d
        x,y=words
        live=ctrl.signal(d.moves)
        left=ctrl.signal(t and not t.direction for t in d.moves)
        sign=ctrl.signal(t and t.method=='sign' for t in d.moves)
        small=ctrl.signal(t and n for t,n in zip(d.moves,d.narrow,strict=True))
        right=g.AND(live,left^1)
        w=d.w
        fill=g.AND(sign,g.MUX(small,x[-1],x[w//2-1]))
        x=tuple(g.MUX(small,q,fill) if j>=w//2 else q for j,q in enumerate(x))
        require(self.shape in range(5) and self.position in (0,1,2),'displacement program')
        high=(1,2,1,2,2)[self.shape]
        biased=self.shape in (2,3,4)
        r=d.k-high
        span=1<<r
        count=1<<high
        # A projection used outside a movement must see the unshifted bus.
        low=tuple(g.AND(q,live) for q in y[:r]) if self.position==0 else tuple(y[:r])
        upper=tuple(y[r:d.k-1])+(g.AND(y[d.k-1],small^1),)
        levels=dict(cover(g,upper,count-1))
        on=g.AND(levels[0],right if biased else live)
        pads=tuple(g.AND(fill,g.ANY([levels[q] for q in range(count-b,count)])) if b else 0
                   for b in range(count))
        u=residual(g,x,low,left,fill,biased,self.shape%3)
        ordinary=integrate(self.block,d,g,ctrl,words,self.tree,tuple(u[j] for j in range(w)),
                     on,pads,self.position,span)
        result=[]
        for i,z in enumerate(ordinary):
            b=i//span
            terms=[z]
            for q in range(1,count-b):
                gate=g.AND(right,levels[q])
                terms.append(g.AND(gate,u[i+span*q]))
            for q in range(int(not biased),b+1):
                gate=g.AND(left,levels[q])
                index=i-span*q-(span-1 if biased else 0)
                terms.append(g.AND(gate,u[index]))
            result.append(any_order(g,terms,2 if self.shape==4 else self.position))
        return tuple(result)

    def graph(self):
        a,b,c=self.d.axes()
        g=Graph(self.d.m+2*self.d.w)
        ctrl=Control(g,tuple(i*2 for i in c))
        words=tuple(tuple(i*2 for i in row) for row in (a,b))
        g.out=list(self.insert(g,ctrl,words,None,()))
        return g.prune()


def build(site,block,tree,shape,position):
    unit=Exchange(site.d,block,tree,shape,position)
    return combine(site.rec,unit,None,())[0] if site.rec else unit.graph()


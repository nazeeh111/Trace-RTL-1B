"""Factor an arithmetic transition and a logic readout into two cofactors.

Let X and Y be a signed permutation of the local operand bits. For a
controller valuation j let L(Y) and H(Y) be the zero-state response at
X=0,1. The disjoint terms D=~X & ~L and U=X & ~H then give the response
~(D|U). They may simultaneously serve as kill and generate for a carry,
even when a pure logic instruction needs neither. The compiler checks
whether this joint interpretation works for each instruction and phase.

Two kinds of exception matter. An equality test can read a reduction
of the response before it is gated. A flag-only transition may be
incompatible with the displayed value. In that case let a separate
pair of cofactors produce the transition, share them where possible,
and pass the observed phase through to the external flag logic.
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'whole'))
from whole_word import (Site, base, sha, raw, require, read, restore, cpu, reference,
    time, resource, json, argparse, Counter, dataclass, np, outcome, processor,
    verify, rtl, measure, library, complete, Bind, methods, combine, Assembly,
    probes, torch, stamp)
from submission import safe_verify
from members import (all_codes, Bypass, forward_pack, published_pattern, Mosaic,
    normalize, rebuild, sign)
from algebra import carries, execute, Block, lut
from matrix import Control, Graph
from workloads import invert
from experiments import ports
from functools import lru_cache
from dataclasses import replace, asdict
from itertools import product
import math, random


def code():
    return sha(Path(__file__).read_bytes())


def bit(t, index):
    return t >> index & 1


def mask(booleans):
    return sum(int(t)<<i for i,t in enumerate(booleans))


@dataclass(frozen=True)
class Orientation:
    axis: int
    neg: int

    def index(self, x, y):
        return ((x^self.neg)<<self.axis) | (y<<(1-self.axis))

    def values(self, inputs):
        return tuple(u^self.neg for u in inputs[self.axis]),inputs[1-self.axis]

    def switch(self, truth):
        return tuple(mask(bit(truth,self.index(x,y)) for y in (0,1)) for x in (0,1))


@dataclass(frozen=True)
class Demand:
    init: int
    phase: int
    carry: tuple
    display: tuple
    enable: int
    end: object
    equality: object
    reverse: int=0

    @property
    def shares(self):
        return self.carry == self.display


@lru_cache(4096)
def resolve(t, o, eq, phasecode):
    """Return one exact interpretation, never inferring from an instruction name."""
    lo, hi = t.emit&15, t.emit>>4
    require(lo^hi in (0,15) and (not t.flag or t.emit==0), 'non-affine response')
    if not t.transition:
        require(lo==hi and not t.flag,'no carry input')
        inv=0
        if phasecode in (1,2,3,4):
            i=phasecode-1
            inv=bit(lo,o.index(i&1,i>>1))^(i&1)^(i>>1)
        elif phasecode==5:
            inv=int(lo.bit_count()>2)
        if inv:lo^=15
        side = o.switch(lo)
        return Demand(0,0,side,side,0,None,None,inv)
    # Equality or inequality with a zero-initialized OR of bit mismatches.
    for phase in (0,1):
        q = invert(t) if phase else t
        if q.flag and not q.origin and q.transition==246 and q.end in (246,9):
            side = o.switch(6 if eq else 9)
            return Demand(0,phase,side,side,0,None,int(q.end==9))
    ok = []
    for phase in (0,1):
        q = invert(t) if phase else t
        # A disjoint U and D exist iff a rise from state zero can only
        # happen with X=1, and a fall from state one only with X=0.
        low, high = o.switch(q.transition&15),o.switch(q.transition>>4)
        if low[0] or high[1]!=3: continue
        side = high[0], low[1]^3
        z = side if t.flag else o.switch(q.emit&15)
        reverse=int(not t.flag and lo!=hi and tuple(i^3 for i in z)==side)
        if reverse:z=side
        for x,y,c in product((0,1),repeat=3):
            i=o.index(x,y)
            d=not x and not bit(side[0],y)
            u=x and not bit(side[1],y)
            require(int(u or (not d and c))==bit(q.transition,4*c+i),'wrong transition')
            if not t.flag:
                require(bit(z[x],y)^reverse^((lo!=hi) and c)==bit(q.emit,4*c+i),'wrong output')
        ok.append(Demand(q.origin,phase,side,z,int(lo!=hi),q.end if t.flag else None,None,reverse))
    require(bool(ok),'no compatible carry orientation')
    return min(ok,key=lambda v:(not v.shares,v.phase))


def masks(pairs):
    return tuple(mask(bit(pair[x],y) for pair in pairs) for x,y in product((0,1),repeat=2))


@dataclass(frozen=True)
class Choice:
    axis:int=0
    neg:int=0
    algebra:int=1
    drive:int=0
    equal:int=0
    last:int=1
    decoder:int=0
    polarity:int=0
    phasecode:int=0

    def key(self):
        return tuple(asdict(self).values())


@dataclass(frozen=True)
class Dual:
    values:tuple
    choice:Choice
    demands:tuple
    initial:tuple
    terminal:tuple

    @classmethod
    def construct(cls, values, choice):
        o=Orientation(choice.axis,choice.neg)
        p=tuple(resolve(t,o,choice.equal,choice.phasecode) for t in values)
        if len({u.reverse for u in p if u.enable})>1:
            p=tuple(replace(t,reverse=0,display=tuple(k^3 for k in t.display))
                    if t.enable and t.reverse else t for t in p)
        return cls(values,choice,p,tuple(d.init for d in p),tuple(d.end for d in p))

    @property
    def encoding(self):
        return self.choice.algebra

    def choose_masks(self, ctrl, entries):
        """The four shared controls only depend on the instruction decoder."""
        return tuple(ctrl.lower(v) for v in masks(entries))

    def logic(self,g,x,y,cmd):
        """Expose the same two cofactors through either product polarity."""
        def unary(a,b):
            if self.choice.decoder==1:
                return g.MUX(y,a^1,b^1)^1
            if self.choice.decoder==2:
                return g.XOR(a,g.AND(y,g.XOR(a,b)))
            if self.choice.decoder==3:
                return g.XOR(b,g.AND(y^1,g.XOR(a,b)))
            return g.MUX(y,a,b)
        l=unary(*cmd[:2])
        h=unary(*cmd[2:])
        down=g.AND(x^1,l^1)
        up=g.AND(x,h^1)
        z=g.AND(down^1,up^1)
        return down,up,z

    def controls(self,ctrl):
        show = self.choose_masks(ctrl,[d.display for d in self.demands])
        if all(d.shares for d in self.demands):
            return show,show
        return show,self.choose_masks(ctrl,[d.carry for d in self.demands])

    def wires(self,ctrl,inputs,tree,extensions=None):
        g=ctrl.g
        o=Orientation(self.choice.axis,self.choice.neg)
        x,y=o.values(inputs)
        show,drive=self.controls(ctrl)
        first=ctrl.signal(self.initial)
        enabled=ctrl.signal(d.enable for d in self.demands)
        phases={d.reverse for d in self.demands if d.enable}
        require(len(phases)<=1,'mixed carry readout')
        phase=next(iter(phases),0)
        inv=ctrl.signal(d.reverse and not d.enable for d in self.demands)
        gate=ctrl.signal(not t.flag for t in self.values)
        op=self.choice
        size=len(x)
        outputs=[]
        p,v,z=[],[],[]
        for j,(a,b) in enumerate(zip(x,y,strict=True)):
            d,u,r=self.logic(g,a,b,drive)
            if op.algebra==1:
                p.append(d^1 if op.drive==0 else r)
                v.append(u)
            elif op.algebra==2:
                p.append(u if op.drive==0 else r^1)
                v.append(d^1)
            elif op.algebra==0:
                p.append(r)
                v.append(a)
            else:
                raise ValueError('unsupported code')
            z.append(r if show==drive else self.logic(g,a,b,show)[2])
        state=carries(g,first,p[:-1],v[:-1],tree,op.algebra)
        special={}
        for j,(a,b,r,c) in enumerate(zip(x,y,z,state,strict=True)):
            if extensions is not None and j in extensions:
                # Inject a shared sign or zero directly into the four
                # controls. It costs no extra output multiplexer per bit.
                prior=extensions[j]
                if prior not in special:
                    keep=ctrl.signal(t is None for t in prior)
                    fill=ctrl.choose(0 if t is None or t<0 else outputs[t] for t in prior)
                    adjusted=tuple(g.OR(g.AND(keep,q),fill) for q in show)
                    special[prior]=adjusted
                r=self.logic(g,a,b,special[prior])[2]
            active=g.MUX(enabled,inv,c^phase)
            if op.polarity==0:
                out=g.AND(gate,g.XOR(r,active))
            elif op.polarity==1:
                out=g.XOR(g.AND(gate,r),active)
            else:
                raise ValueError('readout polarity')
            outputs.append(out)
        if any(t.flag for t in self.values):
            self.finish(ctrl,inputs,state,z,outputs)
        return outputs,p,v,state

    def finish(self,ctrl,inputs,state,z,out):
        """Either mux between complete terminal responses, or decode separately."""
        g=ctrl.g
        a,b=inputs
        eq=(g.ANY(z)^1 if self.choice.equal else g.ALL(z))
        def terminal(c):
            pin=(a[-1],b[-1],c)
            cached={}
            def evaluate(d):
                if d.equality is not None:return eq^int(not d.equality)
                if d.end is None:return 0
                if d.end not in cached:cached[d.end]=lut(g,d.end,pin)
                return cached[d.end]
            return ctrl.choose(evaluate(d) for d in self.demands)
        c=state[-1]
        if self.choice.last==0:
            last=terminal(c)
        elif self.choice.last==1:
            last=g.MUX(c,terminal(0),terminal(1))
        elif self.choice.last==2:
            out[0]=g.MUX(c,g.OR(out[0],terminal(0)),g.OR(out[0],terminal(1)))
            return
        else:
            raise ValueError('unknown terminal')
        out[0]=g.OR(out[0],last)

    def render(self,ctrl,words,tree,policy=None,extra=None):
        require(not policy,'unknown override')
        ys=self.wires(ctrl,words,tree)[0]
        if extra is not None:
            gate=ctrl.choose(extra)
            ys=[ctrl.g.AND(gate,t) for t in ys]
        return ys

    def graph(self,n,tree):
        return Block.graph(self,n,tree,None)


def embedded(site,block,tree):
    """Extend a logic result while preserving an independent arithmetic carry."""
    from adapt_word import roles,reuse
    t=site.rec.subject.primary
    c=t.word.c
    s=site.rec.subject
    taps=site.taps
    n=site.w
    require(taps and not any(t.high) and not any(q.move for q in t.rows)
        and not any(row.flag for row in block.values),'extension contract')
    g=Graph(s.g.n)
    g.out=[None]*len(s.g.out)
    pins=tuple(2*i for i in range(g.n+1))
    ctrl=Control(g,[pins[i] for i in c.ctrl])
    buses=tuple(tuple(pins[i] for i in row) for row in c.operands)
    inputs=tuple(tuple(ctrl.choose(buses[i][j] for i in row) for j in range(n))
        for row in site.rec.keys)
    words=roles(ctrl,inputs,t,s.modes)
    edits={}
    for j in range(n):
        targets=[]
        for q,small,row in zip(site.rec.tails,t.narrow,block.demands,strict=True):
            if q and j>=q[0]: target=q[0]-1 if q[1] else -1
            elif small and j>=n//2: target=n//2-1
            else:target=None
            if target is not None:require(not row.enable,'arithmetic extension')
            targets.append(target)
        if any(k is not None for k in targets):edits[j]=tuple(targets)
    ys,p,v,states=block.wires(ctrl,words,tree,edits)
    for i,y in zip(c.result,ys,strict=True):g.out[i]=y
    reuse(site.rec,g,ys)
    prev=states[-1]
    final=execute(g,block.encoding,p[-1],v[-1],prev)
    phase=ctrl.signal(t.phase for t in block.demands)
    values=(0,g.XOR(final,phase),g.XOR(prev,phase),g.XOR(prev,final))
    side=Control(g,[pins[i] for i in c.extra])
    for j,idx in enumerate(taps['pins']):
        def resolve_at(m,l):
            d=m[j+l*len(taps['pins'])]
            return values[d>>1]^(d&1)
        g.out[idx]=side.choose(ctrl.choose(resolve_at(row,l) for row in taps['signals'])
                    for l in range(1<<len(c.extra)))
    require(all(v is not None for v in g.out),'incomplete flag taps')
    return g.prune()


def test(book,first,stop):
    rows=read(book)['parts']['train']
    count=0
    proven=0
    start=cpu()
    for i in range(first,stop):
        row=rows[i]
        v=restore(row)
        w=row['width']
        u,ref=reference(v,w)
        for j,(a,n,k,e,last) in enumerate(product(range(2),range(2),(0,1,2),range(2),range(3))):
            q=Choice(a,n,k,(j//2)%2,e,last,j%4,j%2,j%6)
            block=Dual.construct(v,q)
            g=block.graph(w,base(w-1,'linear' if j%2 else 'bk'))
            if len(u.nodes)>250000:u,ref=reference(v,w)
            require(u.load(g)==ref,'whole contract')
            proven+=1
        count+=1
        print(i,w,row['family'],count,proven,round(cpu()-start,3),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--stop',type=int,default=4)
    a=p.parse_args()
    test(a.book,a.start,a.stop)


"""Synthesize the result, comparison and shift fill on a common graph.

Mode 0 denotes the exact arithmetic program for an instruction. Modes
1, 2 and 3 denote left, right, and signed right shifts. A negative mode
activates overshift behavior for *all* upper count bits. The actual
processor adapter accepts arbitrary independently verified overflow
guards. These synthetic tests also exercise narrow sign-extension.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
sys.path.insert(0,str(STUDY/'foundry'))
from wordcraft import (Policy,Author,raw,json,cpu,torch,time,require,sha,Counter,digest,
         validate,boot,gen,restore,np,bind,tree,factors,Scan,signature,read,resource)
from twoport import Graph,Control,Instantiated
from workloads import local
from experiments import ports,Universe,lut
from rollouts import outcome,stamp
from slices import clone
from intersections import fixed,decode,encode,count,check,switch
from dataclasses import dataclass,asdict,replace
from functools import lru_cache
import argparse,random


@dataclass(frozen=True)
class Moves:
    kind:tuple
    half:tuple
    high:tuple

    def guard(self,w):
        k=w.bit_length()-1
        n=len(self.kind)
        require(4<=w<=64 and w==1<<k and 2<=n<=256 and not n&(n-1)
          and len(self.half)==len(self.high)==n and any(self.kind)
          and all(d in (0,1,2,3) and (d or not (small or overflow))
          and all(k<=v<w for v in overflow)
          for d,small,overflow in zip(self.kind,self.half,self.high,strict=True)),'movement interface')
        return k

    @classmethod
    def make(cls,width,directions,half=()):
        k=width.bit_length()-1
        return cls(tuple(map(abs,directions)),tuple(half) or (False,)*len(directions),
                   tuple(tuple(range(k,width)) if v<0 else () for v in directions))

    def demands(self,values,mode):
        require(len(values)==len(self.kind),'instruction set')
        def row(j,s):
            op=self.kind[j]
            return values[j] if not op else local(15 if s and op==3 else 0)
        rows=tuple(row(j,False) for j in range(len(values)))
        if mode=='carry' and 3 in self.kind:
            rows+=tuple(row(j,True) for j in range(len(values)))
        if mode=='pass':
            rows=tuple(t if not d else local(10) for t,d in zip(rows,self.kind,strict=True))
        return rows

    def controls(self,ctrl,a,b):
        g=ctrl.g
        w=len(a)
        k=self.guard(w)
        on=ctrl.signal(self.kind)
        small=ctrl.signal(self.half)
        left=ctrl.signal(v==1 for v in self.kind)
        sign=ctrl.signal(v==3 for v in self.kind)
        saturation=ctrl.choose(g.ANY(b[i] for i in high) if high else 0 for high in self.high)
        msb=g.MUX(small,a[-1],a[w//2-1])
        fill=g.AND(sign,msb)
        return on,left,small,fill,msb,saturation


def facts(step,position):
    return dict(graph=sha(step.binary()),size=list(step.score()),cut=encode(position) if position else None)


def gates(rule,layout,w,offset=0):
    steps=len(factors(rule.rule))
    require(0<=offset<=steps,'carry boundary')
    z=Scan(rule,steps-offset,1) if steps else rule
    return z,tree(w-1,layout)


def classic(g,a,b,left,small,fill,active):
    width=len(a)
    k=width.bit_length()-1
    h=width//2
    def orient(q):return [g.MUX(left,x,y) for x,y in zip(q,reversed(q),strict=True)]
    y=orient([x if i<h else g.MUX(small,x,fill) for i,x in enumerate(a)])
    for j in range(k):
        delta=1<<j
        shift=g.AND(b[j],small^1) if delta==h else b[j]
        shift=g.AND(active,shift)
        y=[g.MUX(shift,x,z) for x,z in zip(y,y[delta:]+[fill]*delta,strict=True)]
    return orient(y)


def join(ctrl,inputs,words,block,layout,moves,boundary,mode,extra=None,states=False,syntax='mux'):
    """Emit all modes before attaching scalar aliases and extension bits."""
    g=ctrl.g
    a,b=inputs
    w=len(a)
    on,left,small,fill,msb,big=moves.controls(ctrl,a,b)
    live=g.AND(on,big^1)
    columns=ctrl
    if mode=='carry' and 3 in moves.kind:
        columns=Control(g,[*ctrl.inputs,msb])
        if extra is not None:extra=tuple(extra)*2
    if states:
        require(extra is None,'unexpected conditional carry')
        values,transitions=block.wires(columns,words,layout)
    else:
        values=block.render(columns,words,layout,None,extra)
        transitions=None
    if mode=='reverse':
        x=classic(g,a,b,left,small,fill,1)
        x=[g.MUX(big,y,fill) for y in x]
        result=[g.OR(y,g.AND(on,t)) for y,t in zip(values,x,strict=True)]
    elif mode=='pass':
        # All switches bypass during arithmetic, including reversal
        # and half-word logic (which both require movement opcodes).
        result=classic(g,values,b,left,small,fill,on)
        result=[g.MUX(big,y,fill) for y in result]
    elif mode in ('carry','inject','separate'):
        check(boundary)
        if mode=='carry':bus=values
        elif mode=='inject':bus=[g.OR(y,fill) for y in values]
        else:bus=[fill]*w
        result=switch(g,a,bus,b,left,small,live if mode!='separate' else 1,boundary,syntax)
        if mode=='separate':
            result=[g.OR(y,g.MUX(big,g.AND(on,t),fill)) for y,t in zip(values,result,strict=True)]
    else:raise ValueError('unknown junction')
    return result,transitions


def build(values,moves,block,layout,w,boundary,mode,syntax='mux'):
    m=(len(values)-1).bit_length()
    a,b,c=ports(m,w)
    g=Graph(m+2*w)
    ctrl=Control(g,[i*2 for i in c])
    inputs=tuple(tuple(2*i for i in row) for row in (a,b))
    y,_=join(ctrl,inputs,inputs,block,layout,moves,boundary,mode,syntax=syntax)
    h=w//2
    small=ctrl.signal(moves.half)
    y[h:]=[g.MUX(small,x,y[h-1]) for x in y[h:]]
    g.out=y
    return g.prune()

def oracle(values,moves,w):
    """Literal independent relation. No rotations, cuts or shared result."""
    m=(len(values)-1).bit_length()
    a,b,c=ports(m,w)
    k=moves.guard(w)
    lower=b[:k]
    permutation=list(c)+list(lower)+[t for pair in zip(a,b,strict=True) for t in pair if t not in lower]
    u=Universe(tuple(permutation),cap=1000000)
    x,y,z=([u.pins[i] for i in v] for v in (a,b,c))
    def mux(f,data):
        for bit in f:
            data=[u.MUX(bit,l,r) for l,r in zip(data[::2],data[1::2],strict=True)]
        require(len(data)==1,'projection')
        return data[0]
    lines=[]
    cache={}
    for op,d,half,high in zip(values,moves.kind,moves.half,moves.high,strict=True):
        key=(op if not d else None,d,half,high)
        if key in cache:lines.append(cache[key]);continue
        if not d:
            state=op.origin
            line=[]
            for i,j in zip(x,y,strict=True):
                q=(i,j,state)
                line.append(lut(u,op.emit,q))
                state=lut(u,op.transition,q)
            if op.flag:line[0]=lut(u,op.end,q)
        else:
            width=w//(1+int(half))
            line=[]
            fill=x[width-1] if d==3 else 0
            extra=u.ANY(y[i] for i in high) if high else 0
            for i in range(width):
                indexes=[i+(-r if d==1 else r) for r in range(width)]
                ordinary=mux(y[:k-int(half)],[x[j] if 0<=j<width else fill for j in indexes])
                line.append(u.MUX(extra,ordinary,fill))
            if half:line+=line[-1:]*(w//2)
        lines.append(line)
        cache[key]=line
    expected=tuple(mux(z,list(xs)) for xs in zip(*lines,strict=True))
    return u,expected


def certify(expected,graph):
    u,bits=expected
    result=clone(graph,u,graph.out,u.pins)
    require(len(result)==len(bits) and result==bits,'full-word miter')
    return len(u.dep)


def fixture(width):
    from workloads import state
    alu=(state(6,10,6,0),state(9,10,9,1),local(6),local(14),
         local(8),local(0),local(0),local(0))
    moves=Moves.make(width,[0]*5+[-1,2,-3],[False]*6+[True,False])
    return alu,moves


def trial(a):
    w=a.width
    k=w.bit_length()-1
    boot()
    t=cpu()
    inputs,moves=fixture(w)
    dc=Author(a.file,Policy(source=a.source,width=32,limit=4))
    ref=oracle(inputs,moves,w)
    print('oracle',len(ref[0].dep),cpu()-t,flush=True)
    tested={}
    usage={}
    for mode in ['reverse','separate','carry','inject','pass']:
        values=moves.demands(inputs,mode)
        pool,stats=dc.decode(values,w,True)
        print('mode',mode,len(values),len(pool),stats.get('states'),cpu()-t,flush=True)
        if not pool:continue
        key=pool[0][0]
        inst,meta=bind(values,key)
        block,layout=gates(inst,'2',w)
        choices=[fixed(w,k//2)]
        if mode in ('inject','carry'):
            choices=[fixed(w,j) for j in range(k+1)]+[decode(k,count(k)//2),decode(k,count(k)//3)]
        for i,cut in enumerate(choices):
            g=build(inputs,moves,block,layout,w,cut,mode)
            h=sha(g.binary())
            proof=certify(ref,g)
            name=f'{mode}.{i}'
            tested[h]=g
            usage[name]=h
            print(name,g.score(),proof,round(cpu()-t,3),h[:12],flush=True)
    require(len(tested)>4 and any(s.startswith('carry.') for s in usage),'no fill options')
    test=next(iter(tested.values()))
    test.out[0]^=1
    try:
        try:certify(ref,test)
        except ValueError as exc:require(str(exc)=='full-word miter','bad negative test')
        else:raise ValueError('mutation escaped')
    finally:test.out[0]^=1
    if a.map:
        prices=outcome(tested)
        for key,h in usage.items():print(key,prices[h]['area'],prices[h]['slack'],flush=True)
    print('done',cpu()-t,resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('file',type=Path)
    p.add_argument('--source',default='write')
    p.add_argument('--width',type=int,default=16)
    p.add_argument('--map',action='store_true')
    trial(p.parse_args())

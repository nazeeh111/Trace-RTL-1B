"""Make variable permutations flow through a circuit's internal wires.

At movement opcodes we ask the synthesizer for one ordinary instruction,
copy A. Lines inside the resulting graph can then carry the in-flight
word. A schedule can move individual switch planes across those lines,
so long as data travel in the required order. All other instructions
see identity switches, including arithmetic, flags and illegal opcodes
with specified behavior. The full output proof is mandatory.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'readout'))
from foldout import (sha,raw,require,cpu,time,Counter,json,library,read,restore,stamp,composition,
                 contract,arm,static,generate,Task,Relation,gate_seeds,PATHS,db_open,fetch,
                 resource,zlib,outcome,random,reference,argparse,np,code as compiler)
from processor_shift import Graph,Control,clone,base,measure,rtl,verify
from matrix import lut
from experiments import ports
from workloads import local
from slices import Universe,shift,Move
from circuit import Plan,shifts,build,Select,code as movement
from dataclasses import dataclass,replace
from functools import lru_cache
import itertools


def code():return sha(Path(__file__).read_bytes()+(compiler()+movement()).encode())


@dataclass(frozen=True)
class Operator:
    values:tuple
    moves:tuple
    narrow:tuple
    w:int

    def __post_init__(self):
        w=self.w
        require(w in (4,8,16,32,64) and len(self.values)==len(self.moves)==len(self.narrow)==1<<self.m,
                'instruction layout')
        require(any(self.moves) and all(not t or (t.source==0 and t.count==1 and
             t.method in ('zero','sign') and (t.method=='zero' or t.direction))
                   for t in self.moves),'unsupported permutation')

    @property
    def m(self):return (len(self.values)-1).bit_length()

    @property
    def k(self):return self.w.bit_length()-1

    def specification(self,flow=True):
        return tuple((local(10 if flow else 0) if m else v)
                 for v,m in zip(self.values,self.moves,strict=True))

    def axes(self):
        a,b,c=ports(self.m,self.w)
        return a,b,c


def schedule_op(row):
    """Attach a deterministic movement bank only after allocating parents.

    Preserve the entire original instruction map in the first half.
    Every extended opcode has a specified value. No two original parents
    with different arithmetic semantics can collapse into the same pair.
    """
    vals=restore(row)
    r=random.Random('interleave.1/'+row['digest'])
    w=1<<(row['width']-1).bit_length()
    shift_ops=(Move(0,1,0,'zero'),Move(0,1,1,'zero'),Move(0,1,1,'sign'))
    added=list(shift_ops)
    while len(added)<len(vals):added.append(r.choice(shift_ops+(None,None)))
    if r.randrange(2):r.shuffle(added)
    others=[r.choice(vals) if not x else local(0) for x in added]
    moves=(None,)*len(vals)+tuple(added)
    return Operator(vals+tuple(others),moves,(0,)*len(moves),w)


@lru_cache(maxsize=200)
def mask_plan(w,narrow,order,cut,merge):
    s=shifts(w,narrow)
    p=Plan(order,(1,)*s.k,cut,merge=merge)
    return p,build(s,p)


@dataclass(frozen=True)
class Network:
    kind:str
    order:tuple
    cut:int
    merge:str='mux'

    def depth(self):return len(self.order)+(2 if self.kind=='reverse' else 1)

    def layers(self,g,ctrl,words,d,*,serial=True):
        a,b=words
        w=d.w
        h=w//2
        k=d.k
        require(sorted(self.order)==list(range(k)) and len(a)==len(b)==w,'stage order')
        mask=ctrl.signal(d.moves) if serial else 1
        left=ctrl.signal(x and not x.direction for x in d.moves)
        sign=ctrl.signal(x and x.method=='sign' for x in d.moves)
        small=ctrl.signal(x and y for x,y in zip(d.moves,d.narrow,strict=True))
        fill=g.AND(sign,g.MUX(small,a[-1],a[h-1]))
        amount=tuple(g.AND(v,mask) for v in b[:k])
        if self.kind=='reverse':
            def reverse(v):return tuple(g.MUX(left,x,y) for x,y in zip(v,v[::-1],strict=True))
            def before(v):
                return reverse(v[:h]+tuple(g.MUX(small,y,fill) for y in v[h:]))
            def move(v,i):
                sel=g.AND(amount[i],1^small) if i==k-1 else amount[i]
                n=1<<i
                return tuple(g.MUX(sel,x,y) for x,y in zip(v,v[n:]+(fill,)*n,strict=True))
            return (before,)+tuple(lambda v,i=i:move(v,i) for i in self.order)+(reverse,)
        require(self.kind=='rotate','unknown shift family')
        p,r=mask_plan(w,bool(small),self.order,self.cut,self.merge)
        select=Select(g,amount+(left,)+((small,) if small else ()),p.decode,Counter())
        def before(v):
            return tuple(g.MUX(select.mask(r.input_pad[j],r.input_free[j]),v[t],fill)
                         for j,t in enumerate(r.leaves))
        def play(v,step):
            return tuple(select.gate(v[i],v[j],step.right[i],step.pad[i],step.free[i],fill,p.merge)
                           for i,j in enumerate(step.alternate))
        return (before,)+tuple(lambda v,r=t:play(v,r) for t in reversed(r.layers))


def methods(k):
    up=tuple(range(k))
    for j,order in enumerate((up,up[::-1])):
        yield 'reverse'+str(j),Network('reverse',order,0)
        for pos in range(k+1):yield f'rotate{j}.{pos}',Network('rotate',order,pos)


def value(table,x):
    return table[x>>1]^(x&1)


def simulate(g,target,pins,fix=None):
    """Intern the graph, replacing chosen *drivers*, never their consumers."""
    table=list(pins)
    if fix:
        for j,t in fix.items():
            if j<=g.n:table[j]=t
    for i in range(g.n+1,len(g.gates)):
        if fix and i in fix:
            table.append(fix[i])
            continue
        a,b=g.gates[i]
        table.append(target.AND(value(table,a),value(table,b)))
    return table


def channel(g,table,a,x):
    """Return the literals in the unique, locally sensitized path, when found."""
    want=2*a
    if value(table,x)!=want:return ()
    path=[x]
    while x>>1>g.n:
        l,r=g.gates[x>>1]
        if value(table,l)==1:x=r^(x&1)
        elif value(table,r)==1:x=l^(x&1)
        else:break
        require(value(table,x)==want,'bad cofactor')
        path.append(x)
    return tuple(reversed(path))


def probes(g,d):
    a,b,c=d.axes()
    require(g.n==d.m+2*d.w and len(g.out)==d.w,'width mismatch')
    choices=None
    modes=[j for j,m in enumerate(d.moves) if m]
    for j in modes:
        interp=Graph(g.n)
        pins=[2*i for i in range(g.n+1)]
        for i,v in enumerate(c):pins[v]=j>>i&1
        table=simulate(g,interp,pins)
        live=[channel(g,table,lane,t) for lane,t in zip(a,g.out,strict=True)]
        if choices is None:choices=live
        else:choices=[tuple(x for x in u if x in v) for u,v in zip(choices,live,strict=True)]
    front=tuple(x*2 for x in a)
    rear=tuple(g.out)
    paths=[]
    for i,p in enumerate(choices):
        paths.append(tuple(dict.fromkeys((front[i],)+p+(rear[i],))))
    moves=[]
    for j in range(max(map(len,paths))-1):
        line=tuple(t[min(j,len(t)-1)] for t in paths)
        if len({v>>1 for v in line})==d.w:moves.append(line)
    return tuple(dict.fromkeys([front,*moves,rear]))


def graft(core,target,pins,sites,planes,actions):
    """Transport a vector through arbitrary cuts without creating a cycle.

    Rebuild an upstream cone before every cut, then leave that snapshot
    immutable. Each subsequent cone sees new values at the replaced
    drivers. Reconvergence can cause duplication. Count and price it.
    """
    require(len(actions)==len(planes) and list(actions)==sorted(actions)
                 and all(0<=v<len(sites) for v in actions),'placement')
    fix={}
    for key,sequence in itertools.groupby(zip(actions,planes,strict=True),lambda t:t[0]):
        cut=sites[key]
        require(len({t>>1 for t in cut})==len(cut) and all(t>>1 for t in cut),'aliased cut')
        table=simulate(core,target,pins,fix)
        state=tuple(value(table,v) for v in cut)
        for _,f in sequence:state=f(state)
        for x,v in zip(cut,state,strict=True):fix[x>>1]=v^(x&1)
    table=simulate(core,target,pins,fix)
    return tuple(value(table,x) for x in core.out)


def specification(d):
    """One independent Shannon expansion for every control and count."""
    require(not any(d.narrow),'synthetic references have full-width shifts')
    a,b,c=d.axes()
    u=Universe(c+tuple(itertools.chain.from_iterable(zip(a,b,strict=True))),cap=1400000)
    def fuse(bits,outputs):
        for k in reversed(bits):
            h=len(outputs)//2
            outputs=[tuple(u.MUX(u.pins[k],x,y) for x,y in zip(l,r,strict=True))
                            for l,r in zip(outputs[:h],outputs[h:],strict=True)]
        require(len(outputs)==1,'multiplexer count')
        return outputs[0]
    traces=[]
    for rule,m in zip(d.values,d.moves,strict=True):
        if m:
            src=tuple(u.pins[i] for i in a)
            shifts_=[shift(j,src,m.direction,m.method) for j in range(d.w)]
            traces.append(fuse(b[:d.k],shifts_))
        else:
            state=rule.origin
            xs=[]
            for x,y in zip(a,b,strict=True):
                pins=(u.pins[x],u.pins[y],state)
                xs.append(lut(u,rule.emit,pins))
                state=lut(u,rule.transition,pins)
            if rule.flag:xs[0]=lut(u,rule.end,pins)
            traces.append(tuple(xs))
    return u,fuse(c,traces)


def resolve(d,lib,style,flow,tree='bk',controller=None):
    words=d.specification(flow)
    rel=Relation(words,'free')
    if style=='static':p,b=static(rel,lib)
    elif style=='catalogue':b=generate(Task(rel,lib),d.w,'catalogue',None,None)[0][0][1]
    elif style.startswith('k'):
        k=int(style[1:])
        blocks=gate_seeds(contract(words,'free',k,lib),list(PATHS),d.w,5)
        b=min(blocks,key=lambda t:t[1]['proxy'])[0]
    else:b=controller(words,d.w,lib)
    g=b.graph(d.w,tree)
    tag=sha(raw([b.cols,b.witness,b.initial,b.gate,b.enable,b.terminal]))
    return g,tag


@dataclass
class Assembly:
    d:Operator
    core:Graph
    sites:tuple
    name:str
    identity:str
    direct:bool

    @classmethod
    def synth(cls,d,lib,name,flow,tree='bk',controller=None):
        q,tag=resolve(d,lib,name,flow,tree,controller)
        return cls(d,q,probes(q,d) if flow else (),name,tag,not flow)

    def insert(self,g,ctrl,words,net,order):
        planes=net.layers(g,ctrl,words,self.d,serial=not self.direct)
        pins=(0,*ctrl.inputs,*words[0],*words[1])
        if not self.direct:
            return graft(self.core,g,pins,self.sites,planes,order)
        require(not order,'parallel placement')
        table=simulate(self.core,g,pins)
        signs=[value(table,t) for t in self.core.out]
        state=tuple(words[0])
        for f in planes:state=f(state)
        active=ctrl.signal(self.d.moves)
        return tuple(g.OR(x,g.AND(active,y)) for x,y in zip(signs,state,strict=True))

    def graph(self,net,order):
        a,b,c=self.d.axes()
        g=Graph(self.core.n)
        ctrl=Control(g,tuple(i*2 for i in c))
        words=tuple(tuple(i*2 for i in row) for row in (a,b))
        g.out=list(self.insert(g,ctrl,words,net,order))
        return g.prune()


def proposals(n,k):
    # Small deterministic battery for checking the circuit generator.
    for j in range(n):yield (j,)*k
    for x in range(1,k):yield (0,)*x+(n-1,)*(k-x)
    for j in range(1,n-1):
        lo=k//3
        hi=k-lo
        yield (0,)*lo+(j,)*(hi-lo)+(n-1,)*(k-hi)
    yield tuple(j*(n-1)//(k-1) for j in range(k))


def test(a):
    lib=library()
    data=read(a.book)
    for j in range(a.start,a.end):
        t=cpu()
        row=data['parts']['train'][j]
        d=schedule_op(row)
        u,spec=specification(d)
        for method in a.select:
            for serial in (False,True):
                design=Assembly.synth(d,lib,method,serial)
                z=Counter()
                scores=[]
                pool={}
                for k,net in methods(d.k):
                    if a.network and k not in a.network:continue
                    plans=dict.fromkeys(proposals(len(design.sites),net.depth())) if serial else [()]
                    for order in plans:
                        g=design.graph(net,order)
                        z['attempts']+=1
                        h=sha(g.binary())
                        if h in pool:continue
                        pool[h]=g
                        try:
                            require(u.load(g)==spec,'identity channel did not survive')
                            z['proved']+=1
                        except ValueError:
                            print('reject',j,method,k,order,flush=True)
                            z['rejected']+=1
                            if a.strict:raise
                        scores.append((g.score(),k,order))
                print(j,d.w,method,serial,len(design.sites),design.core.score(),dict(z),
                      min(scores,default=None),min(scores,key=lambda r:r[0][1],default=None),
                      len(u.nodes),round(cpu()-t,3),resource.getrusage(0).ru_maxrss,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=2)
    p.add_argument('--select',nargs='+',default=['k2','static'])
    p.add_argument('--network',nargs='+')
    p.add_argument('--strict',action='store_true')
    test(p.parse_args())


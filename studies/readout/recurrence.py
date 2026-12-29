"""Jointly write next state and word data with a two-output network.

The synthesized state update may read the current state directly.
Compile cofactors only where the prefix graph needs an unknown entry
state. A unary Boolean map is encoded by its two outputs. Composition
is closed even for decreasing maps. Nothing requires the data readout
to be xor, or the unit on a non-arithmetic instruction to be monotone.
"""
from reverse import (sha,raw,require,cpu,time,Path,json,read,library,restore,composition,resource,
        argparse,dataclass,Counter,GATES,Relation,Task,contract,gate_seeds,op,scalar,
        variable,semantic,basis,base,lut,invert,reference,np,random,code as parent)
from symbols import parts,flip
from basis import Graph,Control,ports
from hidden import reduce_problem,pack,code as reduction
from collections import defaultdict
from math import ceil


def code():return sha(Path(__file__).read_bytes()+(parent()+reduction()).encode())


def scan(ctrl,inputs,initial,expr,tree,mode):
    # Compose all four unary Boolean maps, allowing polarity inversions.
    # Directly reuse the written program for an anchored single bit.
    g=ctrl.g
    a,b=inputs
    n=len(a)-1
    net=base(n,tree) if isinstance(tree,str) else tree
    require(net.n==n and mode in ('direct','cofactors','high','low'),'tree context')
    graph=net.graph()
    out={(0,0):initial}
    for k in range(2):
        result,=ctrl.column((expr,),(a,b,[k]*(n+1)))
        for j,x in enumerate(result[:-1],1):
            key=j,j
            out[key]=(*out.get(key,()),x)
    def visit(key):
        if key in out:return out[key]
        lo,hi=graph[key]
        low=visit(lo)
        if not key[0] and hi[0]==hi[1] and mode=='direct':
            j=hi[0]-1
            x,=ctrl.column((expr,),([a[j]],[b[j]],[low]))
            answer=x[0]
        else:
            u,v=visit(hi)
            def link(x):
                if mode=='high':
                    # OR cannot manufacture a new carry on a decreasing
                    # map. Only used after checking the two cofactors.
                    return g.OR(u,g.AND(v,x))
                if mode=='low':return g.AND(v,g.OR(u,x))
                return g.MUX(x,u,v)
            answer=link(low) if not key[0] else tuple(map(link,low))
        out[key]=answer
        return answer
    return [visit((0,i)) for i in range(n+1)]


@dataclass(frozen=True,slots=True)
class Cell:
    next:tuple
    data:tuple
    initial:tuple
    terminal:tuple
    gate:tuple
    monotone:bool
    style:str

    def render(self,ctrl,inputs,tree,policy=None,extra=None):
        require(not policy and (self.monotone or self.style in ('direct','cofactors')),'state representation')
        g=ctrl.g
        states=scan(ctrl,inputs,ctrl.signal(self.initial),self.next,tree,self.style)
        a,b=inputs
        ys,=ctrl.column((self.data,),(a,b,states))
        enable=ctrl.signal(self.gate) if extra is None else ctrl.choose(
            t*x for t,x in zip(self.gate,extra,strict=True))
        result=[g.AND(enable,y) for y in ys]
        if any(t is not None for t in self.terminal):
            pins=a[-1],b[-1],states[-1]
            last=ctrl.choose(lut(g,t,pins) if t is not None else 0 for t in self.terminal)
            result[0]=g.OR(result[0],last)
        return result

    def graph(self,w,tree,policy=None):
        m=(len(self.gate)-1).bit_length()
        a,b,c=ports(m,w)
        g=Graph(2*w+m)
        ctrl=Control(g,[2*i for i in c])
        data=tuple([2*i for i in z] for z in (a,b))
        g.out=self.render(ctrl,data,tree,policy)
        return g.prune()


def synthesize(signals,solution,m):
    high=basis(m)[0]
    values=list(signals)
    def lit(i):
        require(-2<=i<2*len(values),'address')
        e=values[i>>1] if i>=0 else scalar(0)
        return flip(e,high) if i&1 else e
    for i,j,k in solution['gates']:
        require(0<=i<j<len(values) and 0<=k<=4,'instruction')
        values.append(op('xor' if k==4 else 'and',high,lit(2*i+(k&1)),lit(2*j+((k>>1)&1))))
    return tuple(map(lit,solution['roots']))


@dataclass(frozen=True,slots=True)
class Problem:
    rules:tuple
    gate:tuple
    invariant:int

    @property
    def m(self):return (len(self.rules)-1).bit_length()

    @property
    def initial(self):return tuple(t.origin if t.transition else self.invariant&1 for t in self.rules)

    def allowed(self):
        masks=[]
        for t,enable in zip(self.rules,self.gate,strict=True):
            for j in range(8):
                mask=0
                for answer in range(4):
                    f,y=answer&1,(answer>>1)&enable
                    if t.transition:
                        if f!=(t.transition>>j&1) or y!=(t.emit>>j&1):continue
                    elif self.invariant==2:
                        if y!=(t.emit>>j&1):continue
                    elif j>>2==self.invariant and (f!=self.invariant or y!=(t.emit>>j&1)):continue
                    mask|=1<<answer
                require(mask>0,'overconstraint')
                masks.append(mask)
        return masks

    def check(self,terms,mode='direct'):
        f,y=terms
        future=semantic(f,3,self.m)
        out=semantic(y,3,self.m)
        for rule,enable,c,t,i in zip(self.rules,self.gate,future,out,self.initial,strict=True):
            effective=t*enable
            if rule.transition:
                require(c==rule.transition and effective==rule.emit,'recurrent semantics')
            elif self.invariant==2:require(effective==rule.emit,'independence')
            else:
                require(c>>(4*i)&15==i*15 and ((effective^rule.emit)>>(4*i)&15)==0,'inductive step')
        monotone=all((t&15)&~(t>>4)==0 for t in future)
        return Cell(f,y,self.initial,tuple(t.end if t.flag else None for t in self.rules),
                     self.gate,monotone,mode)


def candidates(problem,terms=(),policy='values',order=0):
    # Scalar variables can depend on every opcode bit. No scalar is
    # ever made a function of A, B or the incoming state.
    vals=problem.rules
    n=len(vals)
    m=problem.m
    featurize=[
        pack(t.origin for t in vals),pack(t.flag for t in vals),
        pack(bool(t.transition) for t in vals),pack((t.emit&15)!=(t.emit>>4) for t in vals)]
    for k in range(8):
        featurize.extend([pack((t.transition>>k)&1 for t in vals),pack((t.emit>>k)&1 for t in vals)])
    wires=[variable(i) for i in range(3)]
    fixed=sorted(set(t for u in terms for t in parts(u)),key=lambda t:(-len(parts(t)),t))
    bits=list(basis(m)[1])
    if order:
        rng=random.Random(order)
        rng.shuffle(featurize)
        rng.shuffle(fixed)
    if policy=='values':items=[*map(scalar,featurize),*map(scalar,bits)]
    elif policy=='pin':items=[*map(scalar,bits),*map(scalar,featurize)]
    elif policy=='reuse':items=[*fixed,*map(scalar,featurize),*map(scalar,bits)]
    elif policy=='embed':
        ctrls=[x for x in fixed if x[0]=='s']
        items=[*ctrls,*fixed,*map(scalar,featurize),*map(scalar,bits)]
    else:raise ValueError('policy')
    mask=(1<<(8*n))-1
    used={0,mask}
    pool=[]
    for expr in wires+items:
        x=sum(t<<(8*i) for i,t in enumerate(semantic(expr,3,m)))
        if x in used:continue
        used.update((x,x^mask))
        pool.append((expr,x))
    return pool


@dataclass(frozen=True,slots=True)
class Request:
    problem:Problem
    signals:tuple
    task:tuple
    context:tuple

    @property
    def id(self):return sha(raw(self.task))

    def materialize(self,result):
        return self.problem.check(synthesize(self.signals,result,self.problem.m))


def requests(rows,lib,w,limit=9,orders=1):
    require(0<len(rows)==1<<(len(rows)-1).bit_length(),'not a complete decoder')
    native=tuple(rows)
    masks=tuple(int(not t.flag) for t in rows)
    selectors=tuple([1]*len(rows))
    cases=[('raw',native,())]
    paths=[()]+[(j,) for j in range(len(GATES))]
    for k in (2,0):
        q=contract(rows,'free',k,lib)
        pool=gate_seeds(q,paths,w,5)
        if pool:
            b,_=min(pool,key=lambda item:item[1]['proxy'])
            oriented=tuple(t if not t.transition or t.origin==i else invert(t)
                           for t,i in zip(rows,b.initial,strict=True))
            cases.append((str(k),oriented,b.cols))
    seen=set()
    for variant in (2,0,1):
        for name,r,terms in cases:
            for gate in dict.fromkeys([masks,selectors]):
                problem=Problem(r,gate,variant)
                table=problem.allowed()
                for p in (('values','pin') if not terms else ('reuse','embed')):
                    for order in range(orders):
                        inputs=candidates(problem,terms,p,order)
                        task=reduce_problem(table,inputs,limit)
                        if task is None:continue
                        sig=task[0],task[1],problem
                        if sig in seen:continue
                        seen.add(sig)
                        yield Request(problem,*task,(variant,name,gate==selectors,p,order))

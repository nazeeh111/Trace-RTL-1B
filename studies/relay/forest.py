"""Assemble a prefix circuit on a discovered unary lane.

Both the state basis and the decomposition graph are variable. The
transport phase of each step is absorbed into an independently chosen
orientation of the initial state. A prefix node can carry its settle bit
under a don't-care (a multiplexer) or in canonical disjoint form (OR of
products). The resulting graphs can implement the same transfer with
different gate count, arrival profile, fanout and opportunities to share.
"""
from prefix import (Network,base,catalogue,Path,Counter,require,sha,raw,
                    code as topo,dataclass)
from chain import (runs,local,Graph,code as core,evaluate,output,realize,time)
from cofactor import fit,variables


def code():return sha(Path(__file__).read_bytes()+(topo()+core()).encode())


@dataclass(frozen=True,slots=True)
class Scheme:
    graph:Network
    initial:int
    disjoint:tuple

    def validate(self):
        n=self.graph.n
        require(self.initial in (0,1),'phase')
        require(set(self.disjoint)<={*self.graph.parts,*((i,i) for i in range(1,n+1))},'cell mode')
        self.graph.graph()

    def freeze(self):
        return dict(n=self.graph.n,cells=self.graph.parts,phase=self.initial,mask=self.disjoint)


def restore(q):
    g=Network(q['n'],tuple(map(tuple,q['cells'])))
    s=Scheme(g,q['phase'],tuple(map(tuple,q['mask'])))
    s.validate()
    return s


def uniform(net,mode):
    n=net.n
    legal=[(i,i) for i in range(1,n+1)]+list(net.parts)
    kind=mode.rstrip('!')
    if kind=='mux':cells=[]
    elif kind=='or':cells=legal
    elif kind=='apply':cells=[p for p in legal if not p[0]]
    elif kind=='join':cells=[p for p in legal if p[0]]
    else:raise ValueError('construction')
    return Scheme(net,int(mode.endswith('!')),tuple(cells))


@dataclass(frozen=True,slots=True)
class Pair:
    value:int
    active:int
    disjoint:bool

    def extend(self,g,previous,canonical):
        # If the right operand passes its input on to the result, the
        # alternative output may be arbitrary. If one input is fixed
        # there is no need to construct a new enable function.
        if canonical:
            hi=self.value if self.disjoint else g.AND(self.active^1,self.value)
            lo=previous.value if previous.disjoint else g.AND(previous.active^1,previous.value)
            v=g.OR(hi,g.AND(self.active,lo))
        else:v=g.MUX(self.active,self.value,previous.value)
        return Pair(v,g.AND(self.active,previous.active),canonical)


def generate(g,stages,steps,path,words,scheme):
    scheme.validate()
    recipe=scheme.graph.graph()
    n=len(steps)
    require(scheme.graph.n==n==len(stages),'run length')
    disjoint=set(scheme.disjoint)
    words=list(words)
    phase=scheme.initial
    cells={(0,0):Pair(words[steps[0].start]^phase,0,True)}
    def value(p):
        if p not in cells:
            low,high=recipe[p]
            cells[p]=value(high).extend(g,value(low),p in disjoint)
        return cells[p]
    for j,(stage,opt) in enumerate(zip(stages,steps,strict=True),1):
        state=words[opt.start]
        require(state==cells[0,j-1].value^phase,'lost state')
        wires=[2*p for p in stage.inputs]+[v for k,v in enumerate(words) if k!=opt.start]
        memo={}
        inputs=[]
        for idx,f in enumerate(opt.outputs):
            if idx==len(stage.ports)+opt.end:
                require(f.kind=='passbit','non-unary transport')
                phase^=f.phase
                p=realize(g,wires,f.enable,memo)
                flag=(j,j) in disjoint
                if flag:
                    full,_=variables(len(wires))
                    one=(f.value.mask^(full if phase else 0))&~f.enable.mask
                    tr=fit(len(wires),one^full,one)
                    v=realize(g,wires,tr,memo)
                else:v=realize(g,wires,f.value,memo)^phase
                cells[j,j]=Pair(v,p,flag)
                result=value((0,j))
                require(result.active==0,'state unresolved')
                x=result.value^phase
            else:
                require(idx<len(stage.ports) or f.kind=='fixed','unprotected chain')
                v,p=evaluate(g,wires,f,memo)
                x=output(g,f,v,p,state)
            inputs.append(x)
        words=inputs[len(stage.ports):]
        require(len(words)==len(path[j]),'decoded width')
        for k,port in enumerate(stage.ports):g.out[port]=inputs[k]
    return words


def materialize(c,plan,policy,effort=1):
    start=time.process_time()
    c.validate()
    segments=runs(c,plan)
    require(set(segments)==set(policy),'missing run')
    g=Graph(c.pins)
    g.out=[None]*c.outputs
    words=[]
    i=0
    while i<len(c.stages):
        if i in segments:
            seq=segments[i]
            k=len(seq)
            words=generate(g,c.stages[i:i+k],seq,plan[i:i+k+1],words,policy[i])
            i+=k
        else:
            t=c.stages[i]
            y,_,_=local(t,plan[i],plan[i+1],words,g,effort)
            for port,v in zip(t.ports,y[:len(t.ports)],strict=True):g.out[port]=v
            words=y[len(t.ports):]
            i+=1
    require(all(x is not None for x in g.out) and not words,'unresolved terminal')
    g=g.prune()
    size,levels=g.score()
    return g,dict(aig=size,depth=levels,graph=sha(g.binary()),cpu=time.process_time()-start,
                  schemes={str(i):policy[i].freeze() for i in segments})

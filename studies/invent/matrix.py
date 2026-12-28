"""Conditional three-output dataflow on aligned primary buses.

Each column is a program over two local inputs producing three signals.
Global controls may specialize a gate, but each gate must have the same
fanins and the same implementation across all modes. The three outputs
are the transfer condition, settling value, and zero-state readout.
"""
from infer import (sys,HERE,Path,require,sha,time,raw,json,Counter,itertools,lru_cache,
        Rule,Mode,Graph,Problem,dataclass,lut,evaluate,align,vars_,
        members,write,cpu,tempfile,argparse,Universe,code as parser)
from catalogue import library,basis,scalar,variable,op,flip,code as formulas
from symbols import implement,semantic,emit,parts,Shared
sys.path.append(str(HERE.parent/'relay'))
from prefix import base,code as shapes


def code():return sha(Path(__file__).read_bytes()+(parser()+formulas()+shapes()).encode())


def outputs(t):
    """(forced zero, forced one) at each of the three targets."""
    l,h=t.transition&15,t.transition>>4
    v,w=t.emit&15,t.emit>>4
    if not t.transition:
        require(w==v and not t.flag,'external recurrence')
        return (0,0),(0,0),(15^v,v)
    require(l&~h==0 and v^w in (0,15),'outside affine readout domain')
    mask=h^l
    return ((15^mask,mask),(15^h,l),(0,0) if t.flag else (15^v,v))


def bindings(options,key=0):
    regular=[]
    for v in options:
        try:constraints=outputs(v.rule)
        except ValueError:continue
        regular.append(v)
    require(regular,'unsupported transition')
    return regular[key%len(regular)]


def codes(modes):
    return tuple(outputs(z.rule) for z in modes)


def tight(values):
    first=set(values)
    possible=[t for t in range(16) if all(not(a&t or b&~t) for a,b in first)]
    if possible:return tuple(possible)
    return ()


def check(column,demands):
    require(len(column)==len(demands) and all(not (a&v or b&~v)
               for v,(a,b) in zip(column,demands,strict=True)),'demand violation')


def quality(c):
    return (c.bit_count(),c)


def satisfy(demands,lib):
    # Minimize one table, treating each unforced response independently.
    def options(t):return sum(1<<x for x in range(16) if not(x&t[0] or ~x&t[1]))
    allowed=list(map(options,demands))
    frozen=set(allowed)
    witness=min((s for s in lib.bank if all(s&v for v in frozen)),
                 key=lambda s:(lib.known[s],s.bit_count(),s))
    order=sorted(range(16),key=lambda i:(-sum(v==1<<i for v in allowed),i))
    chosen=tuple(next(i for i in order if v&witness&(1<<i)) for v in allowed)
    check(chosen,demands)
    return chosen


def disjoint(modes,lib):
    m=(len(modes)-1).bit_length()
    return tuple(lib.lower(satisfy(table,lib),m) for table in zip(*codes(modes),strict=True))


def merge(g,items):
    vals=list(items)
    if not vals:return 0
    while len(vals)>1:
        vals=[g.OR(a,b) for a,b in zip(vals[::2],vals[1::2])]+([vals[-1]] if len(vals)&1 else [])
    return vals[0]


class Control:
    def __init__(self,g,inputs,order=()):
        self.g=g
        self.inputs=inputs
        self.logic=Shared(len(inputs),order)
        self.memo={}
        self.fixed={0:0,self.logic.full:1}

    def lower(self,t):
        return emit(self.g,self.logic.lower(t),self.inputs,self.fixed,self.memo)

    def signal(self,terms):
        return self.lower(sum(bool(t)<<i for i,t in enumerate(terms)))

    def choose(self,values):
        by={}
        for i,t in enumerate(values):
            by[t]=by.get(t,0)|(1<<i)
        if len(by)==1:return next(iter(by))
        if len(by)==2:
            a,b=by
            return self.g.MUX(self.lower(by[b]),a,b)
        return merge(self.g,[self.g.AND(v,self.lower(t)) for v,t in by.items()])

    def column(self,signals,words):
        leaves=sorted({t[1] for z in signals for t in parts(z) if t[0]=='s'})
        shared={t:self.lower(t) for t in leaves}
        values=[]
        for row in zip(*words,strict=True):
            memo={}
            values.append(tuple(emit(self.g,z,row,shared,memo) for z in signals))
        return tuple(zip(*values,strict=True))


def realize(u,g,bit,pins,memo):
    if bit<2:return bit
    a=bit&~1
    if a not in memo:
        i,l,h=u.split(a)
        q=realize(u,g,l,pins,memo)
        v=realize(u,g,h,pins,memo)
        memo[a]=g.MUX(pins[u.order[i]],q,v)
    return memo[a]^(bit&1)


def operands(ctrl,modes,a,b):
    a,b=tuple(a),tuple(b)
    roles=[(a,align(b,s.shift)) if s.reverse else (align(a,s.shift),b) for s in modes]
    return [[ctrl.choose(col) for col in zip(*stack,strict=True)] for stack in zip(*roles,strict=True)]


def carries(g,initial,p,v,tree='bk',method='mux',policy=None):
    n=len(p)
    net=base(n,tree) if isinstance(tree,str) else tree
    require(net.n==n and n==len(v),'prefix size')
    steps=net.graph()
    cache={(0,0):(0,initial,True)}
    for i,(q,b) in enumerate(zip(p,v,strict=True),1):cache[i,i]=(q,b,False)
    def visit(loc):
        if loc not in cache:
            lo,hi=steps[loc]
            x,a,r=visit(lo)
            y,b,s=visit(hi)
            form=policy[loc] if policy is not None else method
            take=form=='generate' or (form=='groups' and loc[0]>0) or (form=='prefix' and loc[0]==0)
            if take:z=g.OR(b if s else g.AND(y^1,b),g.AND(y,a if r else g.AND(x^1,a)))
            else:z=g.MUX(y,b,a)
            cache[loc]=(g.AND(x,y),z,take)
        return cache[loc]
    return [visit((0,i))[1] for i in range(n+1)]

def validate(modes,signals):
    n=len(modes)
    m=(n-1).bit_length()
    require(1<<m==n and len(signals)==3,'table')
    for expr,demands in zip(signals,zip(*codes(modes),strict=True),strict=True):
        check(semantic(expr,2,m),demands)


def core(g,ctrl,modes,signals,ops,tree,method,gating,policy=None):
    validate(modes,signals)
    a,b=ops
    p,v,z=ctrl.column(signals,(a,b))
    enable=ctrl.signal(t.rule.emit>>4!=t.rule.emit&15 for t in modes)
    initial=ctrl.signal(t.rule.origin for t in modes)
    # Carries at entry to each position. No final carry is needed.
    cc=carries(g,initial,p[:-1],v[:-1],tree,method,policy)
    out=[g.AND(gating,g.XOR(t,g.AND(c,enable))) for c,t in zip(cc,z,strict=True)]
    if any(y.rule.flag for y in modes):
        flags=[lut(g,y.rule.end,(a[-1],b[-1],cc[-1])) if y.rule.flag else 0 for y in modes]
        out[0]=g.OR(out[0],ctrl.choose(flags))
    return out


def build(task,modes,signals,tree='bk',method='mux',order=(),policy=None):
    n=task.g.n
    g=Graph(n)
    pins=[2*i for i in range(n+1)]
    ctrl=Control(g,[pins[i] for i in task.ctrl],order)
    for seq in [task.a,task.b]:require(all(i>0 for i in seq),'missing data')
    a,b=operands(ctrl,modes,[pins[i] for i in task.a],[pins[i] for i in task.b])
    memo={}
    bound=lambda lit:realize(task.u,g,lit,pins,memo)
    gate=ctrl.choose(0 if opt.rule.flag else bound(opt.gate) for opt in modes)
    result=core(g,ctrl,modes,signals,(a,b),tree,method,gate,policy)
    outputs=dict(zip(task.y,result,strict=True))
    g.out=[outputs[k] if k in outputs else bound(v) for k,v in enumerate(task.outputs)]
    return g.prune()


def proof(task,g,cap=800000):
    u=Universe(task.u.order,cap=cap)
    require(u.load(task.g)==u.load(g),'full output mismatch')
    return len(u.nodes)


def solve(task,seed,lib,order=()):
    modes=[bindings(z,seed) for z in task.mode]
    signals=disjoint(modes,lib)
    validate(modes,signals)
    return modes,signals


def run(a):
    lib=library()
    settings=dict(code=code(),phase=a.phase,tree=a.tree,policy=a.policy)
    a.out.mkdir(parents=True,exist_ok=True)
    for key,src in members(a):
        start=cpu()
        task=Problem(src)
        report=dict(source=sha(src),task=task.describe(),config=settings,arms={},metrics={})
        pool={}
        for phase in a.phase:
            modes,expr=solve(task,phase,lib)
            print(key,phase,expr,flush=True)
            for tree,method in itertools.product(a.tree,a.policy):
                g=build(task,modes,expr,tree,method)
                sig=sha(g.binary())
                label=f'{phase}.{tree}.{method}'
                report['arms'][label]=dict(graph=sig,size=g.score())
                print(label,sig[:8],g.score(),flush=True)
                if sig not in pool:pool[sig]=g
        print('complete',key,len(pool),task.g.score(),round(cpu()-start,3),flush=True)
        if a.prove:
            for k,g in pool.items():
                nodes=proof(task,g)
                report['metrics'][k]=dict(nodes=nodes)
                print('verify',k[:8],nodes,round(cpu()-start,3),flush=True)
        if a.measure:
            from interventions import outcome
            maps=outcome({**pool,sha(task.g.binary()):task.g})
            report['estimates']=maps
            for k,v in maps.items():print('map',k[:8],v.get('area'),v.get('slack'),v.get('error'),flush=True)
        report.update(cpu=cpu()-start)
        write(a.out/(key+'.json'),report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--field',action='store_true')
    p.add_argument('--only',nargs='+',required=True)
    p.add_argument('--phase',nargs='+',type=int,default=[0,1])
    p.add_argument('--tree',nargs='+',default=['linear','bk','sk'])
    p.add_argument('--policy',nargs='+',default=['mux','generate','groups'])
    for k in ('prove','measure'):p.add_argument('--'+k,action='store_true')
    p.set_defaults(lanes=1,lane=0)
    run(p.parse_args())

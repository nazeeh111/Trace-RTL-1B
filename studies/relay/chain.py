"""A DAG of partial unary maps with associative, proof-checked composition.

An eligible bit can propagate, invert or settle independently of the
entering chain bit. All other next-code wires must be independent of
that bit. Hidden first-bit values, fresh symbol order, and all visible
state responses are inferred from the minimized transition relation.
"""
from cofactor import (Graph,Chain,sha,raw,require,Stage,Counter,Path,Universe,legal,local,rows,
                factor,Response,realize,tuples,dataclass,full,code as analyzer,time,math,lru_cache)


def code():return sha(Path(__file__).read_bytes()+analyzer().encode())


@dataclass(frozen=True,slots=True)
class Lane:
    start:int
    end:int
    outputs:tuple

    @property
    def cost(self):return sum(q.price() for q in self.outputs)


def constraints(t,right):
    allbits=(1<<t.rows)-1
    return tuple((allbits^v,v) for v in t.values)+tuple((t.lift(z),t.lift(o)) for z,o in right)


def choices(t,left,right):
    require(legal(t.count,left) and legal(t.following,right),'non-disjoint boundary')
    n=len(left)+t.n
    if n>6 or t.rows>64 or not left or not right:return []
    cares=constraints(t,right)
    parsed=[rows(t.count,t.n,left,v) for v in cares]
    options=[]
    for i in range(len(left)):
        values=tuple(factor(v,n,t.n+i) for v in parsed)
        active=[j for j,v in enumerate(values[len(t.values):]) if v.kind!='fixed']
        if len(active)!=1:continue
        j=active[0]
        drive=values[len(t.values)+j]
        if drive.kind!='passbit':continue
        options.append(Lane(i,j,values))
    return sorted(options,key=lambda x:(x.cost,x.start,x.end))


def runs(c,plan):
    """Greedy interval packing, independent of any signal names."""
    require(len(plan)==len(c.sizes),'program')
    bank=[choices(t,u,v) for t,u,v in zip(c.stages,plan[:-1],plan[1:],strict=True)]
    def walk(i,opt):
        seq=[opt]
        for arr in bank[i+1:]:
            nxt=next((k for k in arr if k.start==seq[-1].end),None)
            if not nxt:break
            seq.append(nxt)
        return seq
    i=0
    selected={}
    while i<len(bank):
        if bank[i]:
            best=max((walk(i,start) for start in bank[i]),key=lambda seq:(len(seq),-sum(v.cost for v in seq)))
            if len(best)>=2:
                selected[i]=best
                i+=len(best)
                continue
        i+=1
    return selected


def stride(n,policy,block):
    require(n>0 and block>0,'length')
    if policy=='serial':return [1]*n
    if policy=='periodic':return [block if (k+1)%block==0 else 1 for k in range(n)]
    if policy=='balanced':return [k&-k for k in range(1,n+1)]
    if policy=='sparse':return [min(k&-k,block) for k in range(1,n+1)]
    if policy=='hybrid':return [min(k&-k,max(1,k//2),block) for k in range(1,n+1)]
    if policy=='divide':
        # Upward partial maps from earlier powers of two.
        return [k-(1<<(k.bit_length()-1)) or k for k in range(1,n+1)]
    raise ValueError('prefix strategy')


@dataclass(frozen=True,slots=True)
class Unary:
    active:int
    settle:int
    phase:int

    def apply(self,g,carry):return g.MUX(self.active,self.settle,carry^self.phase)

    def then(self,g,upper):
        return Unary(g.AND(self.active,upper.active),
                     g.MUX(upper.active,upper.settle,self.settle^upper.phase),self.phase^upper.phase)


def evaluate(g,wires,q,cache):
    v=realize(g,wires,q.value,cache)
    p=realize(g,wires,q.enable,cache) if q.enable else 0
    return v,p


def output(g,q,v,p,source):
    if q.kind=='fixed':return v
    if q.kind=='flip':return g.XOR(v,source)
    if q.kind=='passbit':return g.MUX(p,v,source^q.phase)
    if q.kind=='general':return g.XOR(v,g.AND(source,p))
    raise ValueError('response type')


def section(g,stages,steps,path,words,delta):
    require(len(stages)==len(steps)==len(delta),'section length')
    history=[words[steps[0].start]]
    segments={}
    def summary(a,b):
        if (a,b) not in segments:
            m=(a+b)//2
            require(a<m<b,'scheduling')
            segments[a,b]=summary(a,m).then(g,summary(m,b))
        return segments[a,b]
    for j,(t,w,d) in enumerate(zip(stages,steps,delta,strict=True),1):
        require(1<=d<=j and words[w.start]==history[-1],'invalid prefix')
        use=[2*k for k in t.inputs]+[v for k,v in enumerate(words) if k!=w.start]
        memo={}
        computed=[]
        for idx,q in enumerate(w.outputs):
            v,p=evaluate(g,use,q,memo)
            if idx==w.end+len(t.ports):
                segments[j-1,j]=Unary(p,v,q.phase)
                value=summary(j-d,j).apply(g,history[j-d])
                history.append(value)
            else:
                require(idx<len(t.ports) or q.kind=='fixed','chain capture')
                value=output(g,q,v,p,words[w.start])
            computed.append(value)
        words=computed[len(t.ports):]
        require(len(words)==len(path[j]) and history[-1]==words[w.end],'next interface')
        for k,port in enumerate(t.ports):g.out[port]=computed[k]
    return words,len(segments)


def build(c,plan,policy='hybrid',block=8,schedule=None,effort=1):
    tick=time.process_time()
    c.validate()
    selected=runs(c,plan)
    g=Graph(c.pins)
    g.out=[None]*c.outputs
    messages=[]
    words=[]
    i=0
    while i<len(c.stages):
        if i in selected:
            route=selected[i]
            k=len(route)
            delta=stride(k,policy,block) if schedule is None else schedule[i]
            words,count=section(g,c.stages[i:i+k],route,plan[i:i+k+1],words,delta)
            messages.append(dict(start=i,length=k,spans=delta,segments=count,
                entering=[v.start for v in route],leaving=[v.end for v in route]))
            i+=k
        else:
            t=c.stages[i]
            values,_,_=local(t,plan[i],plan[i+1],words,g,effort)
            for port,v in zip(t.ports,values[:len(t.ports)],strict=True):g.out[port]=v
            words=values[len(t.ports):]
            i+=1
    require(all(x is not None for x in g.out) and not words,'unresolved terminal')
    g=g.prune()
    size,levels=g.score()
    return g,dict(runs=messages,aig=size,depth=levels,graph=sha(g.binary()),cpu=time.process_time()-tick)


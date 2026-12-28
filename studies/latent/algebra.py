"""Search over the meaning of a pair of wires at every carry boundary.

A monotone unary Boolean function is a zero, the argument or a one.
Two bits give four symbols. A redundant symbol can remove obligations on
the generating logic, but it also changes how to combine two groups.
Search the inverse relation *in the chosen algebra*, then carry its
witness through the entire prefix graph. No conversion to mux form is
required. The three-bit slice interpreter remains independent of the
two-wire composition code.
"""
from codebook import (Relation,Task,generate,static,restore,arm,sha,raw,require,np,cpu,time,
          Counter,resource,read,Path,library,reference,outcome,composition,argparse,json,stamp,
          db_open,fetch,random,zlib,invert,lru_cache,semantic,Block,itertools,shared,code as compiler)
from basis import dataclass,lut
from matrix import base
from program import GATES


def code():return sha(Path(__file__).read_bytes()+compiler().encode())


# Least significant coordinate first. Zero kills, one passes, two sets.
CODES=((0,1,2,1), (0,1,2,2), (0,0,1,2),
       (0,1,1,2), (0,1,2,0), (2,1,0,2))
LABELS=('select','generate','suppress','majority','apart','equal')


def action(t,before):
    return before if t==1 else t>>1


def execute(g,k,x,y,c):
    if k==0:return g.MUX(x,y,c)
    if k==1:return g.OR(y,g.AND(x,c))
    if k==2:return g.AND(y,g.OR(x,c))
    if k==3:return g.MUX(g.XOR(x,y),x,c)
    if k==4:return g.OR(g.AND(y,x^1),g.AND(x,g.AND(y^1,c)))
    if k==5:return g.AND(g.OR(y^1,x),g.OR(x^1,g.OR(y,c)))
    raise ValueError(k)


def compose(g,k,left,right):
    a,b=left
    x,y=right
    if k==0:return g.AND(x,a),g.MUX(x,y,b)
    if k==1:return g.AND(x,a),g.OR(y,g.AND(x,b))
    if k==2:return g.OR(x,a),g.AND(y,g.OR(x,b))
    if k==3:
        p=g.XOR(x,y)
        return g.MUX(p,x,a),g.MUX(p,x,b)
    # Only symbol 01 (x=1,y=0) passes. Otherwise copy both
    # coordinates of the higher operand, even on a redundant code.
    p=g.AND(x,y^1)
    return g.MUX(p,x,a),g.MUX(p,y,b)


class Bits:
    def MUX(self,s,l,r):return r if s else l
    def XOR(self,x,y):return x^y
    def AND(self,x,y):return x&y
    def OR(self,x,y):return x|y


@lru_cache(None)
def laws():
    # Any repeated role can occupy a side or a diagonal. The other two
    # roles may be swapped by a symmetry fixing that side or diagonal.
    universe={t for t in itertools.product(range(3),repeat=4) if len(set(t))==3}
    g=Bits()
    covered=set()
    for k,code_ in enumerate(CODES):
        for flip in range(4):
            for order in ((0,1,2,3),(0,2,1,3)):
                covered.add(tuple(code_[i^flip] for i in order))
        for x,y,a,b,c in itertools.product(range(2),repeat=5):
            t=code_[x+2*y]
            u=code_[a+2*b]
            require(execute(g,k,x,y,c)==action(t,c),'single transfer')
            i,j=compose(g,k,(a,b),(x,y))
            require(action(code_[i+2*j],c)==action(t,action(u,c)),'transfer composition')
    require(universe==covered and len(covered)==36,'missing alphabet')
    return len(covered)


def carries(g,initial,p,v,tree,k):
    n=len(p)
    net=base(n,tree) if isinstance(tree,str) else tree
    require(net.n==n and len(v)==n,'tree size')
    cache={(0,0):initial}
    for j,pair in enumerate(zip(p,v,strict=True),1):cache[j,j]=pair
    steps=net.graph()
    def visit(i):
        if i not in cache:
            lo,hi=steps[i]
            l,r=visit(lo),visit(hi)
            cache[i]=execute(g,k,*r,l) if i[0]==0 else compose(g,k,l,r)
        return cache[i]
    return [visit((0,i)) for i in range(n+1)]


@dataclass(frozen=True,slots=True)
class Slice(Block):
    encoding:int

    def render(self,ctrl,words,tree,policy,extra=None):
        if policy is not None:
            require(all(t=='mux' for t in policy.values()),'mixed override')
        g=ctrl.g
        a,b=words
        p,v,z=ctrl.column(self.cols,words)
        start=ctrl.signal(self.initial)
        active=ctrl.signal(self.gate) if extra is None else ctrl.choose(t*h for t,h in zip(self.gate,extra,strict=True))
        use=ctrl.signal(self.enable)
        c=carries(g,start,p[:-1],v[:-1],tree,self.encoding)
        ys=[g.AND(active,g.XOR(k,g.AND(use,s))) for k,s in zip(z,c,strict=True)]
        if any(value is not None for value in self.terminal):
            out=ctrl.choose(lut(g,t,(a[-1],b[-1],c[-1])) if t is not None else 0 for t in self.terminal)
            ys[0]=g.OR(ys[0],out)
        return ys

@lru_cache(12000)
def obligations(t,style,k):
    enable=style=='steady' or t.emit>>4!=t.emit&15
    active=not t.flag or style=='blank'
    phases=[]
    for phase in (0,1):
        masks=[]
        for row in range(4):
            mask=0
            for word in range(8):
                for c in range(2) if t.transition else (t.origin,):
                    internal=c^phase
                    out=(word>>2)^(internal if enable else 0) if active else 0
                    if out!=(t.emit>>(row+4*c)&1):break
                    if not t.transition and not enable:continue
                    future=action(CODES[k][word&3],internal)^phase
                    desired=t.transition>>(row+4*c)&1 if t.transition else c
                    if future!=desired:break
                else:mask|=1<<word
            masks.append(mask)
        phases.append(sum(v<<(8*j) for j,v in enumerate(masks)) if all(masks) else 0)
    require(any(phases),'no state interpretation')
    return tuple(phases)+(0,0)


class Contract(Relation):
    def __init__(self,values,style,k):
        super().__init__(values,style)
        laws()
        self.encoding=k
        self.obligations=np.array([obligations(t,style,k) for t in self.rules],np.uint32)

    def check(self,cols,choice):
        require(len(choice)==self.n and all(t in (0,16) for t in choice),'invalid code')
        x,y,z=(semantic(v,2,self.m) for v in cols)
        init=[]
        terminal=[]
        gates=[]
        use=[]
        k=self.encoding
        for j,t in enumerate(self.values):
            phase=choice[self.indices[j]]>>4
            start=t.origin^phase
            init.append(start)
            gate=int(not t.flag or self.style=='blank')
            enable=int(self.style=='steady' or t.emit>>4!=t.emit&15)
            end=(invert(t).end if phase else t.end) if t.flag else None
            terminal.append(end)
            gates.append(gate)
            use.append(enable)
            for c in (0,1) if t.transition else (t.origin,):
                p=c^phase
                output=(z[j]^(15 if p and enable else 0)) if gate else 0
                require(output==(t.emit>>(4*c))&15,'readout')
                if end is not None:require((end>>(4*p))&15==(t.end>>(4*c))&15,'last')
                if not t.transition and not enable:continue
                observed=sum((execute(Bits(),k,x[j]>>l&1,y[j]>>l&1,p)^phase)<<l for l in range(4))
                expected=(t.transition>>(4*c))&15 if t.transition else c*15
                require(observed==expected,'next state')
        return Slice(tuple(cols),self.style,tuple(init),tuple(terminal),tuple(gates),
                     tuple(use),tuple(choice),k)


def contract(words,style,k,lib):
    task=Task(Contract(words,style,k),lib)
    task.spec=task.rel.obligations
    return task


def gate_seeds(task,actions,w,limit):
    table,_=task.run(actions)
    ok=np.where(table[:,0]>=0)[0]
    if not len(ok):return []
    order=ok[table[ok,0].argsort(kind='stable')]
    seen=set()
    candidates=[]
    for i in order:
        b=task.lower(actions[i],table[i])
        if b in seen:continue
        seen.add(b)
        cost=composition(b,w)
        candidates.append((b,dict(events=actions[i],price=int(table[i,0]),logic=shared(b.cols),
                    proxy=cost,encoding=b.encoding)))
        if len(candidates)>=limit:break
    return candidates


def alternatives(r,lib,a):
    w=r['width']
    style=arm(r)
    words=restore(r)
    paths=[()]+[(i,) for i in range(len(GATES))]
    pool={}
    plans={}
    def add(tag,b,rec):
        g=b.graph(w,a.tree)
        h=sha(g.binary())
        rec.update(graph=h,score=g.score(),seal=sha(raw([b.cols,b.gate,b.witness,b.initial,b.enable,b.terminal])))
        plans[tag]=rec
        pool[h]=g
    plain=Relation(words,style)
    p,b=static(plain,lib)
    add('static',b,dict(price=p))
    cat,_=generate(Task(plain,lib),w,'catalogue',None,None)
    add('catalogue',cat[0][1],dict(events=cat[0][0]))
    summaries={}
    for k,label in enumerate(LABELS):
        task=contract(words,style,k,lib)
        picks=gate_seeds(task,paths,w,a.limit)
        summaries[label]=[q.copy() for _,q in picks]
        if picks:
            i=min(range(len(picks)),key=lambda i:picks[i][1]['proxy'])
            add(label,*picks[i])
    return dict(style=style,menus=summaries,actions=plans),pool,words


def trial(r,lib,a):
    t=cpu()
    wall=time.monotonic()
    meta,pool,words=alternatives(r,lib,a)
    prep=cpu()-t
    h=sha(raw(meta))
    u,y=reference(words,r['width'])
    for g in pool.values():require(u.load(g)==y,'full equivalence')
    proof=cpu()-t-prep
    metrics={} if a.skip else outcome(pool)
    return dict(parent=r['digest'],meta=meta,seal=h,metrics=metrics,proof=proof,
              prep=prep,cpu=cpu()-t,wall=time.monotonic()-wall,nodes=len(u.nodes))


def assess(v,z):
    m=v['meta']
    require(sha(raw(m))==v['seal'],'changed decision')
    actions=m['actions']
    z.update(n=1,implemented=len(v['metrics']),planned=len(actions),
             cpu=v['cpu'],prep=v['prep'],proof=v['proof'],
             failed=sum('area' not in t for t in v['metrics'].values()),
             late=sum(t.get('slack',0)<0 for t in v['metrics'].values()))
    costs={k:v['metrics'][a['graph']]['area'] for k,a in actions.items()
                if v['metrics'].get(a['graph'],{}).get('slack',-1)>=0}
    if not all(k in costs for k in ('catalogue','static',LABELS[0])):return
    z.update(eligible=1)
    ref=min(costs[k] for k in ('catalogue','static',LABELS[0]))
    proxy=min((k for k in costs if k in LABELS),key=lambda k:actions[k]['proxy'])
    for k,x in {**costs,'proxy':costs[proxy],'best':min(costs.values())}.items():
        z[k+'.win']+=int(x<ref)
        z[k+'.gain']+=100*(1-x/ref)


def run(a):
    lib=library()
    book=read(a.book)
    cfg=dict(engine=code(),technology=stamp(),file=sha(raw(book)),limit=a.limit,
              tree=a.tree,skip=a.skip)
    d=db_open(a.out,cfg)
    z=Counter()
    print('laws',laws(),LABELS,flush=True)
    for i in range(a.start,a.end,a.stride):
        r=book['parts']['train'][i]
        key=r['digest'],'train',i
        v=fetch(d,key)
        if v is None:
            v=trial(r,lib,a)
            with d:d.execute('insert into attempts values(?,?,?,?)',(*key,zlib.compress(raw(v),5)))
        require(v['parent']==key[0],'identity')
        assess(v,z)
        if z['n']<=3 or z['n']%8==0:print(i,{k:round(v,3) for k,v in z.items()},flush=True)
    print(dict(z),resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('book','out'):p.add_argument(k,type=Path)
    p.add_argument('--tree',default='bk',choices=['linear','bk','ks','sk'])
    p.add_argument('--skip',action='store_true')
    for k,v in dict(limit=6,start=3200,end=3456,stride=1).items():p.add_argument('--'+k,type=int,default=v)
    run(p.parse_args())

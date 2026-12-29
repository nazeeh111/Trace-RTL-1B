"""A shifter can supply an operand to *all* instructions.

When the requested operation is not a shift the transported word may
be the identity. Synthesize a residual program against that value. For
example, the local sum correction can be B rather than A xor B. The
solver can decide *separately for every operation* whether to transport
A or a neutral element. The prefix remains parallel with movement.
No movement case or primary input combination is dropped.
"""
from splice_bus import (Counter,sha,raw,cpu,time,np,library,Graph,Control,ports,lut,
           require,schedule_op,methods,specification,Task,dataclass,replace,lru_cache,
           PATHS,resource,json,Path,fetch,db_open,random,zlib,read,stamp,outcome,argparse,
           code as circuit)
from algebra import carries,Bits,execute,semantic,invert,shared
from program import GATES
import gc


def code():return sha(Path(__file__).read_bytes()+circuit().encode())


def combine(k,l,r):
    if k=='xor':return l^r
    if k=='or':return l|r
    if k=='and':return l&r
    if k=='eq':return 1^l^r
    raise ValueError(k)


def live(t,move,k,scheme):
    if move:return (True,)
    if scheme=='full':return (True,)
    if scheme=='individual':return False,True
    if scheme=='state':return (bool(t.transition and not t.flag),)
    if scheme=='unflagged':return (not t.flag,)
    if scheme=='none':return (False,)
    raise ValueError(scheme)


def wire(t,move):
    return bool(not move and (t.emit>>4)!=(t.emit&15))


@lru_cache(30000)
def clauses(t,move,k,join,scheme):
    active=wire(t,move)
    rules=[]
    zero=join=='and'
    for bit in range(4):
        use=bool(bit>>1)
        if use not in live(t,move,join,scheme):
            rules.append(0)
            continue
        phase=bit&1
        allowed=[]
        for row in range(4):
            mask=0
            for code_ in range(8):
                for c in (0,1) if t.transition and not move else (t.origin,):
                    current=phase^c
                    value=(code_>>2)^(current if active else 0)
                    if move:
                        if any(combine(join,x,value)!=x for x in (0,1)):break
                    else:
                        m=(row&1) if use else int(zero)
                        if combine(join,m,value)!=(t.emit>>(row+4*c)&1):break
                        if t.transition:
                            nxt=execute(Bits(),k,code_&1,code_>>1&1,current)^phase
                            if nxt!=(t.transition>>(row+4*c)&1):break
                else:mask|=1<<code_
            allowed.append(mask)
        rules.append(sum(m<<(8*i) for i,m in enumerate(allowed)) if all(allowed) else 0)
    return tuple(rules)


class Residual:
    def __init__(self,d,k,join,scheme):
        self.d=d
        self.encoding=k
        self.join=join
        self.scheme=scheme
        self.m=d.m
        req=[(v,bool(x)) for v,x in zip(d.values,d.moves,strict=True)]
        self.values=tuple(req)
        self.rules=tuple(dict.fromkeys(req))
        self.indices=tuple(self.rules.index(v) for v in req)
        self.n=len(self.rules)
        # Task is shared by the rectangular and whole-relation decoders.
        # This custom contract supplies the full mask instead.
        self.spec=(((0,0,0),)*4,)*self.n
        self.masks=np.array([clauses(t,x,k,join,scheme) for t,x in self.rules],np.uint32)
        self.feasible=bool(self.masks.any(1).all())

    def check(self,cols,choice):
        # Independent truth-vector evaluation under both physical state
        # polarities and an arbitrary, independently chosen movement bit.
        require(len(choice)==self.n and all(v in (0,16,32,48) for v in choice),'invalid branch')
        p,v,z=(semantic(k,2,self.m) for k in cols)
        side=[]
        state=[]
        terminal=[]
        enable=[]
        for j,(t,x) in enumerate(self.values):
            bit=choice[self.indices[j]]>>4
            active=bool(bit&2)
            phase=bit&1
            require(active in live(t,x,self.join,self.scheme),'transport mode')
            side.append(int(active))
            state.append(t.origin^phase)
            enable.append(int(wire(t,x)))
            last=(invert(t).end if phase else t.end) if t.flag and not x else None
            terminal.append(last)
            for c in range(2):
                internal=c^phase
                delta=z[j]^(15 if internal and enable[-1] else 0)
                if x:
                    for mask in (0,15):
                        answers=[combine(self.join,mask>>i&1,delta>>i&1) for i in range(4)]
                        require(sum(y<<i for i,y in enumerate(answers))==mask,'movement changed')
                    continue
                mask=10 if active else 15 if self.join=='and' else 0
                result=[combine(self.join,mask>>i&1,delta>>i&1) for i in range(4)]
                require(sum(y<<i for i,y in enumerate(result))==(t.emit>>(4*c)&15),'incorrect residue')
                if t.transition:
                    next_=[execute(Bits(),self.encoding,p[j]>>i&1,v[j]>>i&1,internal)^phase for i in range(4)]
                    require(sum(y<<i for i,y in enumerate(next_))==(t.transition>>(4*c)&15),'next carry')
                if last is not None:require((last>>(4*internal)&15)==(t.end>>(4*c)&15),'terminal')
        return Split(self.d,tuple(cols),self.encoding,tuple(state),tuple(enable),tuple(side),
                 tuple(terminal),self.join,tuple(choice))


@dataclass(frozen=True)
class Split:
    d:object
    cols:tuple
    encoding:int
    initial:tuple
    enable:tuple
    active:tuple
    terminal:tuple
    join:str
    choices:tuple

    @property
    def identity(self):return sha(raw([self.cols,self.encoding,self.choices,self.join,self.active]))

    @property
    def sites(self):return ()

    def insert(self,g,ctrl,words,net,order):
        tree,mode,tap=order
        a,b=words
        w=self.d.w
        p,v,z=ctrl.column(self.cols,words)
        start=ctrl.signal(self.initial)
        state=carries(g,start,p[:-1],v[:-1],tree,self.encoding)
        take=ctrl.signal(self.enable)
        use=ctrl.signal(self.active)
        seq=net.layers(g,ctrl,words,self.d,serial=True)
        depth=len(seq)
        require(0<=tap<=depth,'tap')
        def suppress(bits):
            if self.join=='and':return tuple(g.OR(use^1,x) for x in bits)
            return tuple(g.AND(use,x) for x in bits)
        m=a
        for i,f in enumerate(seq):
            if tap==i:m=suppress(m)
            m=f(m)
        if tap==depth:m=suppress(m)
        def lane(x,y,c):
            e=g.AND(take,c)
            if self.join in ('xor','eq'):
                phase=int(self.join=='eq')
                if mode=='fast':return g.XOR(g.XOR(x,y),e)^phase
                if mode=='late':return g.XOR(x,g.XOR(y,e))^phase
                if mode=='center':return g.XOR(y,g.XOR(x,e))^phase
                raise ValueError('ordering')
            r=g.XOR(y,e)
            return g.AND(x,r) if self.join=='and' else g.OR(x,r)
        out=[lane(x,y,c) for x,y,c in zip(m,z,state,strict=True)]
        if any(t is not None for t in self.terminal):
            end=(a[-1],b[-1],state[-1])
            flag=ctrl.choose(0 if t is None else lut(g,t,end) for t in self.terminal)
            out[0]=g.OR(out[0],flag)
        return tuple(out)

    def graph(self,net,order):
        a,b,c=self.d.axes()
        g=Graph(self.d.m+self.d.w*2)
        ctrl=Control(g,[i*2 for i in c])
        inputs=tuple(tuple(v*2 for v in word) for word in (a,b))
        g.out=list(self.insert(g,ctrl,inputs,net,order))
        return g.prune()


def generate(d,lib,k,join,scheme,cap=3,paths=PATHS):
    rules=Residual(d,k,join,scheme)
    if not rules.feasible:return
    task=Task(rules,lib)
    task.spec=rules.masks
    rows,_=task.run(paths)
    ok=np.flatnonzero(rows[:,0]>=0)
    order=ok[rows[ok,0].argsort(kind='stable')]
    seen=set()
    for j in order:
        block=task.lower(paths[j],rows[j])
        if block.identity in seen:continue
        yield block,dict(encoding=k,join=join,scheme=scheme,instruction=int(j),
            price=int(rows[j,0]),transport=sum(block.active),program=block.identity)
        seen.add(block.identity)
        if len(seen)>=cap:break


def test(a):
    lib=library()
    bank=read(a.book)
    for j in range(a.start,a.end):
        t=cpu()
        row=bank['parts']['train'][j]
        d=schedule_op(row)
        u,spec=specification(d)
        counts=Counter()
        cheapest=(1e8,)
        for k in a.codes:
            for join in a.joins:
                for mode in a.mode:
                    for block,descriptor in generate(d,lib,k,join,mode,a.limit):
                        counts['resolved']+=1
                        for name,net in methods(d.k):
                            if name not in a.network:continue
                            for location in (0,net.depth()//2,net.depth()):
                                g=block.graph(net,('bk','fast',location))
                                require(u.load(g)==spec,'independent proof failed')
                                counts['checks']+=1
                                if g.score()<cheapest:cheapest=g.score()
        print(j,d.w,dict(counts),cheapest,len(u.nodes),round(cpu()-t,3),
              resource.getrusage(0).ru_maxrss,flush=True)
        del u
        gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=2)
    p.add_argument('--limit',type=int,default=1)
    p.add_argument('--mode',nargs='+',default=['full','individual','state'])
    p.add_argument('--network',nargs='+',default=['reverse0','rotate1.3'])
    p.add_argument('--codes',type=int,nargs='+',default=[2,0])
    p.add_argument('--joins',nargs='+',default=['xor','and','or','eq'])
    test(p.parse_args())


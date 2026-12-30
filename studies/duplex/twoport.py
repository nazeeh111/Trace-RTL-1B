"""A bit cell with no fixed division between output and carry logic.

The two outputs of an acyclic circuit are the result bit and a next
state. A programming input is an arbitrary function of the opcode alone.
Programs share the entire graph, including internal nodes which depend on
the incoming state. A different physical encoding of that state may be
chosen per instruction but must persist through all bits of the word.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
STUDIES=HERE.parent
sys.path.insert(0,str(STUDIES/'recode'))
from sockets import (cpu,time,sha,raw,require,np,torch,read,restore,context,runner,library,
       transform,AND,XOR,MUX,FEES,code as parent,Cell as Legacy,validate,outcome,stamp,reference,
       argparse,Counter,resource,gc,random,zlib,json,db_open,fetch,
       lru_cache,dataclass,all_codes,arm,Generator,shell)
from algebra import execute,base
from workloads import invert
from matrix import Graph,Control,lut
from experiments import ports
import itertools

# Wire 0 is zero, 1 and 2 are data, 3 is the incoming state. Extra
# inputs are separate programming pins. Inversion is in the low bit.
CONSTANT,A,B,S=range(4)
FIXED=4
TICKS=(1,2,2)


def code():return sha(Path(__file__).read_bytes()+parent().encode())


def branch(t,k):
    if t.transition:
        u=invert(t) if k else t
        return u.origin,u.end if t.flag else None
    return k&1,None


def legal(t,y,n,k):
    if t.transition:
        if k not in (0,1):return False
        u=invert(t) if k else t
        return y==u.emit and n==u.transition
    if k==2:return y==t.emit
    if k==0:return not n&15 and y&15==t.emit&15
    if k==1:return n>>4==15 and y>>4==t.emit>>4
    return False


class Trace:
    """Expression interning with signed edges and configurable pins."""
    def __init__(self):
        self.ids={}
        self.gates=[]
        self.pins={}

    def pin(self,x):
        if x not in self.pins:self.pins[x]=len(self.pins)
        return 2*(FIXED+self.pins[x])

    def gate(self,op,a,b,c=0):
        inv=0
        if op==AND:a,b=sorted((a,b))
        elif op==XOR:
            inv=(a^b)&1
            a,b=sorted((a&-2,b&-2))
        elif op==MUX:
            if a&1:b,c,a=c,b,a^1
            inv=b&1
            b,c=b^inv,c^inv
        else:raise ValueError('gate id')
        key=op,a,b,c
        if key not in self.ids:
            self.gates.append(key)
            self.ids[key]=200+len(self.gates)*2
        return self.ids[key]^inv

    def AND(self,a,b):return self.gate(AND,a,b)
    def XOR(self,a,b):return self.gate(XOR,a,b)
    def MUX(self,a,b,c):return self.gate(MUX,a,b,c)
    def OR(self,a,b):return self.AND(a^1,b^1)^1

    def finish(self,roots):
        offset=202-2*(FIXED+len(self.pins))
        def move(x):return x-offset if x>=202 else x
        cells=tuple((k,move(a),move(b),move(c)) for k,a,b,c in self.gates)
        return Program(len(self.pins),cells,tuple(map(move,roots)))


@dataclass(frozen=True,slots=True)
class Program:
    pins:int
    gates:tuple
    roots:tuple

    def __post_init__(self):
        require(0<=self.pins<32 and len(self.gates)<96 and len(self.roots)==2,'dimensions')
        limit=2*(FIXED+self.pins)
        for k,a,b,c in self.gates:
            require(k in (AND,XOR,MUX) and min(a,b,c)>=0 and max(a,b,c)<limit and
                    (k==MUX or c==0),'noncausal node')
            limit+=2
        require(min(self.roots)>=0 and max(self.roots)<limit,'sinks')

    def state(self):return self.pins,self.gates,self.roots

    @classmethod
    def parse(cls,row):
        q,g,t=row
        return cls(q,tuple(map(tuple,g)),tuple(t))

    @property
    def cost(self):return sum(FEES[k] for k,*_ in self.gates)

    def path(self):
        arrival=[0]*(FIXED+self.pins)
        steps=[-999]*(FIXED+self.pins)
        steps[S]=0
        for k,a,b,c in self.gates:
            for data in (arrival,steps):
                data.append(TICKS[k]+max(data[j>>1] for j in (a,b,c)))
        return tuple(t[j>>1] for t in (arrival,steps) for j in self.roots)

    def emit(self,g,a,b,s,pins):
        wires=[0,a,b,s,*pins]
        def get(k):return wires[k>>1]^(k&1)
        for k,i,j,l in self.gates:
            if k==AND:x=g.AND(get(i),get(j))
            elif k==XOR:x=g.XOR(get(i),get(j))
            else:x=g.MUX(get(i),get(j),get(l))
            wires.append(x)
        return tuple(map(get,self.roots))

    def table(self,word):
        vals=[0,170,204,240]+[255*(word>>j&1) for j in range(self.pins)]
        def get(k):return vals[k>>1]^(255*(k&1))
        for k,i,j,l in self.gates:
            a,b=get(i),get(j)
            if k==AND:x=a&b
            elif k==XOR:x=a^b
            else:x=(a&get(l))|(~a&b)
            vals.append(x)
        return tuple(map(get,self.roots))

    def solve(self,values):
        """Slow independent reference for the native matcher."""
        require(self.pins<=16,'assignment cap')
        group=list(dict.fromkeys(values))
        legal_words={t:[] for t in group}
        for u in range(1<<self.pins):
            y,n=self.table(u)
            for t in group:
                for k in range(3):
                    if legal(t,y,n,k):legal_words[t].append((u,k))
        return legal_words


@dataclass(frozen=True,slots=True)
class Instantiated:
    rule:Program
    settings:tuple
    initial:tuple
    terminal:tuple

    @classmethod
    def checked(cls,values,r,assign):
        """All stateful modes commute with the decoding permutation.

        A stateless mode may instead confine the state to a singleton.
        The initial value has to be in that singleton and the transition
        must preserve it on every possible pair of operand bits.
        """
        start=[]
        end=[]
        for t,(word,k) in zip(values,assign,strict=True):
            require(0<=word<1<<r.pins and 0<=k<=2,'assignment')
            y,n=r.table(word)
            require(legal(t,y,n,k),'infeasible operation')
            first,last=branch(t,k)
            require(not t.flag or (t.transition and not t.emit),'flag format')
            for s in ((0,1) if t.transition or k==2 else (first,)):
                for a in range(4):
                    physical=a+4*s
                    j=a+4*((k^s) if t.transition else t.origin)
                    require(y>>physical&1==t.emit>>j&1,'readout not exact')
                    if t.transition:require((n>>physical&1)^k==(t.transition>>j&1),'next state not exact')
                    elif k!=2:require(n>>physical&1==s,'state escapes singleton')
                    if t.flag:require(last>>physical&1==t.end>>j&1,'terminal readout not exact')
            start.append(first)
            end.append(last)
        settings=tuple(sum(((v>>j)&1)<<i for i,(v,_) in enumerate(assign)) for j in range(r.pins))
        return cls(r,settings,tuple(start),tuple(end))

    def wires(self,ctrl,words,tree):
        a,b=words
        g=ctrl.g
        x=self.rule
        pins=[ctrl.lower(z) for z in self.settings]
        n=len(a)-1
        net=base(n,tree) if isinstance(tree,str) else tree
        require(n>=1 and n==net.n and len(a)==len(b),'width')
        edges=net.graph()
        root=ctrl.signal(self.initial)
        res={}
        @lru_cache(None)
        def forward(j,s):
            return x.emit(g,a[j-1],b[j-1],s,pins)
        # A segment disjoint from the input stores its two full
        # cofactors. Composition is exact even if both states toggle.
        def pair(key):
            if key in res:return res[key]
            i,j=key
            if i==j:r=tuple(forward(j,k)[1] for k in (0,1))
            else:
                low,high=edges[key]
                v,w=pair(high)
                r=tuple(g.MUX(q,v,w) for q in pair(low))
            res[key]=r
            return r
        @lru_cache(None)
        def state(j):
            if not j:return root
            low,high=edges[0,j]
            s=state(low[1])
            if high[0]==high[1]:return forward(j,s)[1]
            return g.MUX(s,*pair(high))
        states=tuple(state(j) for j in range(n+1))
        ys=[forward(j+1,s)[0] for j,s in enumerate(states)]
        return ys,states

    def render(self,ctrl,words,tree,policy=None,extra=None):
        require(not policy,'unsupported policy')
        a,b=words
        g=ctrl.g
        ys,states=self.wires(ctrl,words,tree)
        if extra is not None:
            clip=ctrl.choose(extra)
            ys=[g.AND(clip,y) for y in ys]
        if any(k is not None for k in self.terminal):
            pin=a[-1],b[-1],states[-1]
            end=ctrl.choose(lut(g,t,pin) if t is not None else 0 for t in self.terminal)
            ys[0]=g.OR(ys[0],end)
        return ys

    def graph(self,n,tree='linear'):
        m=(len(self.initial)-1).bit_length()
        a,b,c=ports(m,n)
        g=Graph(2*n+m)
        ctrl=Control(g,[i*2 for i in c])
        g.out=self.render(ctrl,tuple([2*i for i in row] for row in (a,b)),tree)
        return g.prune()


def compile_seed(block,values,expand=False,open_constants=False):
    """Turn the whole previous result, including the readout, into one DAG.

    A pin may be untied at each use. This makes a formerly mandated
    equality between two internal decoder functions a free choice.
    """
    m=(len(values)-1).bit_length()
    full=(1<<len(values))-1
    net,pins=transform(block.cols,m)
    t=Trace()
    assignments=[]
    bound={}
    def scalar(x):
        inv=x&1
        w=x^(full if inv else 0)
        if w==0 and not open_constants:return inv
        if expand or w not in bound:
            bound[w]=t.pin(len(assignments))
            assignments.append(w)
        return bound[w]^inv
    wire=[0,2,4]+[None]*len(pins)
    def get(v):
        j=v>>1
        a=wire[j]
        return (scalar(pins[j-3]) if a is None else a)^(v&1)
    for k,a,b,c in net.rows:wire.append(t.gate(k,get(a),get(b),get(c)))
    p,v,z=map(get,net.outs)
    c=execute(t,block.encoding,p,v,6)
    y=block.decoder.lower(t,(2,4,6,p,v,z,scalar(sum(int(x)<<j for j,x in enumerate(block.enable)))))
    obj=t.finish((y,c))
    return obj,assignments


def inverse(seed,r,settings,values):
    assign=[]
    for j,x in enumerate(values):
        pin=sum(((w>>j)&1)<<i for i,w in enumerate(settings))
        y,n=r.table(pin)
        choices=[k for k in range(3) if legal(x,y,n,k) and
                 branch(x,k)==(seed.initial[j],seed.terminal[j])]
        require(choices,'lost phase of input circuit')
        assign.append((pin,choices[0]))
    return Instantiated.checked(values,r,assign)


def test(a):
    book,brain,lib=runner(a)
    h=cpu()
    q=Counter()
    for i in range(a.start,a.end,a.step):
        row=book['parts']['train'][i]
        w=row['width']
        values,ctx,starts,records=context(row,brain,lib,a.seed,a.budget)
        for seed,desc in starts[:a.cap]:
            for expand in (False,True):
                r,s=compile_seed(seed,values,expand)
                cell=inverse(seed,r,s,values)
                pool={}
                for tree in ('linear','bk','ks'):
                    g=cell.graph(w,tree)
                    key=sha(g.binary())
                    pool[key]=g
                    q.update(graphs=1,total=g.score()[0])
                validate(values,w,pool)
                q.update(templates=1,gates=len(r.gates),pins=r.pins)
                if i<2:print(i,len(values),r.state(),r.cost,r.path(),[x.score() for x in pool.values()])
        if i%8==0:print(i,q,round(cpu()-h,2))
    print('verified',q,round(cpu()-h,2))


if __name__=='__main__':test(shell(__doc__).parse_args())


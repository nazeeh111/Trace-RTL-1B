"""Construct control logic in a hidden basis.

Instead of requiring the two decoder outputs a and b to be network
outputs, synthesize u and v through a joint relation. For example, if
b implies a, require u | v = a and u & v = b. No particular assignment
of the two hidden signals on the disagreement set is specified. Their
internal nodes become eligible for use by every other output.
"""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
for path in ('agent','relation'):
    sys.path.insert(0,str(ROOT.parent/'forge'/path))
from graph import Graph
from specification import axes,parts,Problem,Solution,step
from dataclasses import dataclass
from itertools import combinations,product
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
import json,math,random,argparse,resource,time


def code():return sha(Path(__file__).read_bytes())
def sha(b):return sha256(b).hexdigest()
def raw(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def require(ok,reason):
    if not ok:raise ValueError(reason)


def eval_all(g,hook=None):
    m,p=axes(g.n)
    v=[0,*p]
    def literal(j):return v[j>>1]^(m if j&1 else 0)
    for a,b in g.gates[g.n+1:]:
        x=literal(a)
        y=literal(b)
        v.append(x&y)
        if hook:hook(x,y,0)
    return tuple(literal(y) for y in g.out)


def support(x,p):
    return tuple(i for i,s in enumerate(p) if (x^(x<<(1<<i)))&s)


def restrict(v,m,i,take):
    step=1<<i
    lo=(v>>step if take else v)&(m^axes(m.bit_length().bit_length()-1)[1][i])
    return lo|(lo<<step)


def squeeze(x,columns):
    # Project only provably redundant primary dimensions. The original
    # full masks are used again to verify every decoded gate.
    cells=[0]
    for i in columns:cells+=[k|(1<<i) for k in cells]
    return sum((x>>k&1)<<j for j,k in enumerate(cells))


def function(m,a,b,kind):
    if kind=='direct':return parts(a,b,m)
    if kind=='xor':return parts(a,a^b,m)
    if kind=='order':
        require(not b&~a,'unordered cofactors')
        return m^a,a^b,a^b,b
    if kind=='sum':
        require(not b&a,'overlapping half-adder outputs')
        return m^(a|b),a,a,b
    if kind=='split':
        require(not b&a,'nonexclusive split')
        return m^(a|b),a,m^(a|b),b
    raise ValueError('unknown inverse')


def recover(kind,u,v,add):
    # Each formula returns the two externally required full truth tables.
    if kind=='direct':return u,v
    if kind=='xor':
        add(u,v,1)
        return u,u^v
    if kind=='order':
        m=add.mask
        add(m^u,m^v,0)
        add(u,v,0)
        return u|v,u&v
    if kind=='sum':
        add(u,v,1)
        add(u,v,0)
        return u^v,u&v
    if kind=='split':
        add(u,add.mask^v,0)
        add(u,v,0)
        return u&~v,u&v
    raise ValueError('unknown formula')


@dataclass(frozen=True)
class Query:
    kind:str
    cols:tuple
    a:int
    b:int
    compact:tuple

    @property
    def key(self):return sha(raw(self.compact))

    def install(self,pool,answer,stage):
        p=Problem(*self.compact)
        sol=Solution(tuple(map(tuple,answer['gates'])),tuple(answer['roots']))
        sol.verify(p)
        m=pool.mask
        pins=tuple(pool.pins[i] for i in self.cols)
        long=Problem(pins,function(m,self.a,self.b,self.kind),m)
        pair=sol.verify(long).run(long)
        values=list(pins)
        start=len(pool.nodes)
        for i,j,k in sol.gates:
            h=step(i,j,k,values,m)
            left=values[i]^(m if k&1 else 0)
            right=values[j]^(m if k&2 else 0)
            pool.record(left,right,int(k==4),stage)
            values.append(h)
        def add(a,b,k):pool.record(a,b,k,stage)
        add.mask=m
        decoded=recover(self.kind,*pair,add)
        require(decoded==(self.a,self.b),'full decoder proof')
        return len(pool.nodes)-start


class Catalog:
    """Vertices are exact truth functions up to phase. Edges are recipes."""
    def __init__(self,g):
        require(2<=g.n<=12 and 1<=len(g.out)<=64 and len(g.gates)<2400,'control size')
        self.width=g.n
        self.mask,self.pins=axes(g.n)
        self.terminals={self.same(t):2*i+int(t!=self.same(t))
                        for i,t in enumerate([0,*self.pins])}
        self.nodes=set(self.terminals)
        self.operators=defaultdict(dict)
        self.origin=defaultdict(set)
        self.outputs=eval_all(g,lambda x,y,k:self.record(x,y,k,'input'))
        self.goals=tuple(dict.fromkeys(self.same(o) for o in self.outputs
                                    if self.same(o) not in self.terminals))
        self.incoming=Counter(self.same(y) for y in self.outputs)
        self.cost={v:0 for v in self.terminals}
        self.mux_targets=set(self.goals)

    def same(self,t):return min(t,self.mask^t)

    def record(self,a,b,xor=0,source='classical'):
        if xor:a,b=self.same(a),self.same(b)
        if a>b:a,b=b,a
        m=self.mask
        value=a^b if xor else a&b
        h=self.same(value)
        x,y=self.same(a),self.same(b)
        if h in self.terminals or x==h or y==h:return
        require(x in self.nodes and y in self.nodes,'missing dependency')
        self.nodes.add(h)
        op=(a,b,xor)
        self.origin[h,op].add(source)
        self.operators[h].setdefault(op,source)

    def old(self,graph):
        require(graph.n==self.width and eval_all(graph,lambda a,b,k:self.record(a,b,k))==self.outputs,
                'wrong alternative')

    def shannon(self,order):
        cache={}
        g=Graph(self.width)
        def tree(v):
            n=self.same(v)
            if n in self.terminals:return self.terminals[n]^(v!=n)
            if n not in cache:
                involved=support(n,self.pins)
                k=next(i for i in order if i in involved)
                a,b=(restrict(n,self.mask,k,h) for h in (0,1))
                if len(self.mux_targets)<96:
                    for item in (a,b):
                        u=self.same(item)
                        if u not in self.terminals:self.mux_targets.add(u)
                cache[n]=g.MUX(2*k+2,tree(a),tree(b))
            return cache[n]^(n!=v)
        g.out=[tree(v) for v in self.outputs]
        self.old(g.prune())

    def strengthen(self):
        if self.width>10 or len(self.goals)>24:return
        weights=Counter(k for u in self.goals for k in support(u,self.pins))
        sequence=tuple(range(self.width))
        weighted=tuple(sorted(sequence,key=lambda t:(-weights[t],t)))
        for order in dict.fromkeys((sequence,sequence[::-1],weighted,weighted[::-1])):
            if len(self.nodes)>350:break
            self.shannon(order)

    def queries(self,limit,allow=True):
        require(1<=limit<=64,'budget')
        cols={x:support(x,self.pins) for x in self.mux_targets}
        scores=[]
        for a,b in combinations(sorted(cols),2):
            keys=tuple(sorted(set(cols[a])|set(cols[b])))
            if not 2<=len(keys)<=8:continue
            direct=int(a in self.goals)+int(b in self.goals)
            overlap=len(set(cols[a])&set(cols[b]))
            blank=parts(a,b,self.mask).count(0)
            cost=abs(len(keys)-5)
            scores.append(((-direct,-blank,cost,-overlap,a,b),(a,b,keys)))
        seen=set()
        # Interleave target and latent requests. One easy pair cannot
        # consume every query through input permutations.
        schedules=['direct','order','sum','split','xor'] if allow else ['direct']
        pairs=[p for _,p in sorted(scores)[:64]]
        for order in range(3):
            for start in range(0,len(pairs),4):
                for kind in schedules:
                    for a,b,keys in pairs[start:start+4]:
                        m=self.mask
                        if order==1:keys=keys[::-1]
                        elif order:keys=keys[1:]+keys[:1]
                        if (order+start//4)%2:a,b=b,a
                        z=[(a,b)]
                        if kind=='order':
                            z=[(i,j) for i in (a,m^a) for j in (b,m^b) if not j&~i]
                        if kind in ('sum','split'):
                            z=[(i,j) for i in (a,m^a) for j in (b,m^b) if not i&j]
                        if not z:continue
                        u,v=z[0]
                        live,pins=axes(len(keys))
                        allowed=function(live,squeeze(u,keys),squeeze(v,keys),kind)
                        q=Query(kind,keys,u,v,(pins,allowed,live))
                        if q.key in seen:continue
                        seen.add(q.key)
                        yield q
                        if len(seen)==limit:return

    def close(self,limit=200):
        # Allow recombination even when two original gate programs are
        # mutually incompatible. Never assume that equivalence holds in
        # the decoder's smaller coordinate space.
        selected=list(self.terminals)[1:]+list(self.goals)
        omitted=set(self.nodes)-set(selected)-{0}
        fresh=[n for n in omitted if any(t in ('writer','physical') for t in self.operators[n].values())]
        items=list(dict.fromkeys(selected+sorted(fresh)+sorted(omitted)))[:limit]
        for x,y in combinations(items,2):
            for a,b,k in [(x,y,1),(x,y,0),(x,self.mask^y,0),
                          (self.mask^x,y,0),(self.mask^x,self.mask^y,0)]:
                h=self.same(a^b if k else a&b)
                if h in self.nodes:self.record(a,b,k,'closure')
        require(all(self.operators[v] for v in self.nodes if v not in self.terminals),'isolated node')

    def emit(self,decisions):
        g=Graph(self.width)
        values=dict(self.terminals)
        stack=set()
        used={}
        def take(x):
            h=self.same(x)
            if h in stack:raise ValueError('cyclic graph')
            if h not in values:
                stack.add(h)
                op=decisions[h]
                a,b,kind=op
                require(op in self.operators[h],'unknown production')
                i,j=take(a),take(b)
                dst=g.XOR(i,j) if kind else g.AND(i,j)
                reality=a^b if kind else a&b
                require(self.same(reality)==h,'wrong value')
                values[h]=dst^(reality!=h)
                used[h]=op
                stack.remove(h)
            return values[h]^(h!=x)
        g.out=[take(y) for y in self.outputs]
        g=g.prune()
        require(eval_all(g)==self.outputs,'independent exhaustive evaluation')
        return g,used


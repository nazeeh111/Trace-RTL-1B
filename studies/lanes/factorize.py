"""Classical functional decomposition into shared controls and local gates.

The recurrence can choose an input to condition on, a disjoint-support
Boolean factorization valid in every mode, or a control-selected split.
The latter assigns a constant response to either subproblem and completes
unselected rows with a frequent response. This is a finite heuristic
grammar. The recurrence charges a materialized DAG, and a retained child
need not be the best under further sharing.
"""
from symbols import (Frame,validate,cof,project,complete,variable,scalar,flip,op,parts,
                     require,basis,support,lru_cache,sha,raw,Path,Counter,dataclass,
                     code as symbols,time)


def code():return sha(Path(__file__).read_bytes()+symbols().encode())


def pack(values):
    return sum(int(bool(x))<<i for i,x in enumerate(values))


def splitset(v):
    part=(v-1)&v
    while part:
        if part&-v==v&-v:yield part,v^part
        part=(part-1)&v


def literal_cost(expr,gates=None):
    mix=Counter(k[0] for k in parts(expr))
    if gates is None:gates=PRICES
    return sum(v*mix[k] for k,v in gates.items())


PRICES={'and':3,'or':3,'xor':6,'mux':7}


def summary(expr,d,m,cost):
    terms=parts(expr)
    high=basis(m)[0]
    depths={}
    def height(x):
        if x not in depths:
            depths[x]=0 if x[0] in ('x','s') else max(height(j) for j in x[1:])+(
                2 if x[0] in ('xor','mux') else int(x[0]!='n'))
        return depths[x]
    ng={min(e[1],high^e[1]) for e in terms if e[0]=='s'}-{0}
    return sum(cost.get(k[0],0) for k in terms),height(expr),len(ng),sum(
                          support(m,u).bit_count() for u in ng)


def complete_missing(t):
    choices=Counter(x for x in t if x is not None)
    require(choices,'empty side')
    default=choices.most_common(1)[0][0]
    return tuple(default if x is None else x for x in t)


def divide(d,t,axis,other,gate):
    # For OR, each component can contain every minterm on which
    # the result must be high regardless of the opposite component.
    # AND is dual. XOR has a free phase per mode fixed at the origin.
    rule={'or':'min','and':'max','xor':'base'}[gate]
    full=basis(d)[0]
    a=project(d,t,other,rule)
    b=project(d,t,axis,rule)
    if gate=='xor' and t&1:b^=full
    if {'and':a&b,'or':a|b,'xor':a^b}[gate]!=t:return None
    return a,b


@dataclass(frozen=True,slots=True)
class Step:
    gate:str
    selector:tuple
    children:tuple
    group:int

    def combine(self,high,operands):
        if self.gate=='mux':return op('mux',high,self.selector,*operands)
        return op(self.gate,high,*operands)


class Algebra:
    def __init__(self,d,m,*,classical=True):
        self.d=d
        self.m=m
        self.unit,self.xs=basis(d)
        self.high,_=basis(m)
        self.classical=classical

    def variables(self,t):
        bits=0
        for v in set(t):bits|=support(self.d,v)
        return bits

    def direct(self,t):
        """No recursion if this is global, a literal, or a unary response."""
        mask=self.variables(t)
        if not mask:return scalar(pack(t))
        if mask.bit_count()!=1:return
        i=mask.bit_length()-1
        x=variable(i)
        atom=self.xs[i]
        inv=atom^self.unit
        values=set(t)
        if values=={atom}:return x
        if values=={inv}:return flip(x,self.high)
        if values<={atom,inv}:return op('xor',self.high,x,scalar(pack(v==inv for v in t)))
        if inv not in values or atom not in values:
            lit=flip(x,self.high) if inv in values else x
            if self.unit not in values:return op('and',self.high,lit,scalar(pack(t)))
            if 0 not in values:return op('or',self.high,lit,scalar(pack(v==self.unit for v in t)))
        return op('mux',self.high,x,scalar(pack(v&1 for v in t)),scalar(pack((v>>(1<<i))&1 for v in t)))

    def actions(self,t):
        mask=self.variables(t)
        need={v:support(self.d,v) for v in set(t)}
        for i in range(self.d):
            if mask>>i&1:
                a,b=zip(*(cof(self.d,v,i) for v in t),strict=True)
                yield Step('mux',variable(i),(a,b),1<<i)
        if not self.classical:return
        for p,q in splitset(mask):
            for gate in ('and','or','xor'):
                cuts={}
                for v in need:
                    r=divide(self.d,v,p,q,gate)
                    if r is None:break
                    cuts[v]=r
                else:
                    a,b=zip(*(cuts[v] for v in t),strict=True)
                    yield Step(gate,(),(a,b),p)
            if all(not (s&p and s&q) for s in need.values()):
                for side in range(1+int(0 in need.values())):
                    mode=tuple(bool(need[v]&q) if need[v] else bool(side) for v in t)
                    a=complete_missing(tuple(None if e else r for r,e in zip(t,mode,strict=True)))
                    b=complete_missing(tuple(r if e else None for r,e in zip(t,mode,strict=True)))
                    yield Step('mux',scalar(pack(mode)),(a,b),p)


class Solver(Algebra):
    def __init__(self,d,m,*,classical=True,delay=0.,global_cost=.1,prices=None,limit=20000):
        super().__init__(d,m,classical=classical)
        self.cost=prices or PRICES
        self.delay=delay
        self.global_cost=global_cost
        self.limit=limit
        self.memo={}
        self.expanded=0
        self.trials=0

    def score(self,expr):
        area,depth,ng,size=summary(expr,self.d,self.m,self.cost)
        return area+self.delay*depth+self.global_cost*(ng+.25*size),depth,ng,area

    def successors(self,t):
        for step in self.actions(t):
            self.trials+=1
            require(self.trials<=self.limit,'search limit')
            yield step.combine(self.high,[self.solve(x) for x in step.children])

    def solve(self,t):
        if t not in self.memo:
            expr=self.direct(t)
            if expr is None:
                self.expanded+=1
                expr=min(self.successors(t),key=self.score)
            self.memo[t]=expr
        return self.memo[t]

    def synthesize(self,rows):
        table=complete(self.d,rows)
        root=self.solve(table)
        validate(root,self.d,self.m,rows)
        return root,dict(area=self.score(root)[-1],states=len(self.memo),expanded=self.expanded,
                         trials=self.trials,score=self.score(root))

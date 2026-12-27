"""Expose exact, recursively reusable intermediate wires as a choice graph.

A node names an output predicate up to a common complementation. An arc
constructs that predicate from requests on strictly smaller supports.
Several outputs can select the same arc and pay for it only once.
"""
from partition import Universe,Graph,Path,raw,sha,require,Counter,dataclass
from codes import recipes,bits,code as grammar
import time,random,math
from functools import lru_cache


def code():return sha(Path(__file__).read_bytes()+grammar().encode())


def construct(factory,tag,lookup):
    flip,op,groups=tag
    nodes=[factory.AND(lookup(a),lookup(b)) for a,b in groups]
    while len(nodes)>1:
        method=factory.XOR if op=='xor' else factory.OR
        nodes=[method(a,b) for a,b in zip(nodes[::2],nodes[1::2])]+([nodes[-1]] if len(nodes)%2 else [])
    return nodes[0]^flip


@dataclass(frozen=True,slots=True)
class Arc:
    tag:tuple
    kind:str
    pivot:int
    shape:tuple
    count:int
    overlap:int
    local:int
    delay:int
    inputs:tuple

    def apply(self,builder,ref):return construct(builder,self.tag,ref)


def charge(op,terms):
    """A relaxed NAND/XOR cost in 0.266 square micron units.

    No loading, phase, or interconnection model. Only a proposal score.
    """
    binary=sum(1 for a,b in terms if a>1 and b>1)
    d=len(terms)-1
    if op=='xor':
        return 4*binary+6*d,int(binary>0)+2*d.bit_length()
    if len(terms)==2 and binary==2 and any(x^1 in terms[1] for x in terms[0]):
        return 7,2
    if len(terms)==2 and binary==1:return 5,1
    if len(terms)==2 and binary==2:return 6,2
    return 3*binary+4*d,int(binary>0)+d.bit_length()


def cuts(support,style,boundaries=None):
    live=tuple(bits(support))
    if boundaries:
        options=[j for i,j in zip(live,live[1:]) if any(i<b<=j for b in boundaries)]
        if options:live=(live[0],*options)
    m=len(live)
    assert m>=2
    pos=[1]
    if style!='serial':
        pos.extend([m-1,m//2])
        if style=='stream':
            # Consume the final symbol or synthesize a binary tree.
            pos=[m-1,m//2]
            if m>3 and m&(m-1):pos.append(m-(m&-m))
            return sorted(set(live[i] for i in pos))
        if style=='wide':
            if m<=8:pos.extend(range(2,m-1))
            else:pos.extend((m-2,2,(m+1)//2,m//3,m-m//3))
        elif style!='balanced':raise ValueError('split set')
    return sorted(set(live[i] for i in pos))


@lru_cache(8192)
def pruned(options,m,n):
    # Two complementary nonconstant masks on the same side use the
    # same predicate. Keep the cheapest arc with a given request set.
    all_x=(1<<m)-1
    all_y=(1<<n)-1
    distinct={}
    for choice in options:
        phase,op,terms,kind=choice
        x=tuple(sorted(set(min(i,i^all_x) for i,j in terms if i<all_x)))
        y=tuple(sorted(set(min(j,j^all_y) for i,j in terms if j<all_y)))
        def symbol(i,full):return 1 if i==full else (min(i,i^full)<<1)|int((i^full)<i)
        z=tuple((symbol(i,all_x),symbol(j,all_y)) for i,j in terms)
        value=charge(op,z)
        # Strict support inclusion dominance is unsafe in the presence
        # of reuse. Keep overcomplete codes with different inputs.
        if (x,y) not in distinct or value<distinct[x,y][0]:distinct[x,y]=(value,choice)
    return [v for _,v in sorted(distinct.values(),key=lambda item:item[0])[:16]]


class Chart:
    def __init__(self,g,order,*,style='balanced',profile='broad',limit=5,
                 cap=3200,budget=52000,audit=False,boundaries=None):
        require(2<=limit<=8 and 1<=cap<=100000 and 1<=budget<=1000000,'chart bounds')
        self.g=g
        self.mode=(style,profile,limit)
        self.boundaries=tuple(boundaries or ())
        if boundaries:require(all(0<b<g.n for b in boundaries),'bad symbol boundaries')
        self.cap=cap
        self.budget=budget
        self.audit=audit
        self.u=u=Universe(order)
        self.pin={q:i for i,q in enumerate(u.pins)}
        self.out=u.load(g)
        self.roots=tuple(sorted({x&~1 for x in self.out if x&~1 not in self.pin}))
        self.candidates={}
        self.order=[]
        self.stats=Counter()
        self.sizes={}
        self.index={}
        for root in self.roots:self.fill(root)
        self.stats.update(nodes=len(self.order),bdd=len(u.nodes),roots=len(self.roots))
        self.index={node:i for i,node in enumerate(self.order)}

    def fill(self,x):
        if x in self.candidates or x in self.pin:return
        require(not x&1 and len(self.order)<self.cap,'predicate cap')
        u=self.u
        d=u.dep[x>>1]
        m=d.bit_count()
        style,profile,limit=self.mode
        self.sizes[x]=m
        proposals={}
        splits=cuts(d,style,self.boundaries)
        single=tuple(bits(d))[1]
        for j,pos in enumerate(splits+[single]):
            # Even when all structural splits exceed the rank limit,
            # a single bit has at most two rows and four responses.
            # Use this as the last resort without widening every chart.
            if j==len(splits) and (proposals or single in splits):break
            try:grid=u.cut(x,pos,limit)
            except ValueError as e:
                if str(e) not in ('residual width','response width'):raise
                self.stats.update(skipped=1)
                continue
            if self.audit:u.confirm(x,grid,pos)
            left={};right={}
            def wire(cache,part,mask):
                if mask not in cache:cache[mask]=u.ANY(part[j] for j in bits(mask))
                return cache[mask]
            options=recipes(grid.rows,grid.n,'broad' if profile=='compact' else profile)
            if profile=='compact':options=pruned(options,grid.m,grid.n)
            for phase,op,masks,kind in options:
                pairs=tuple(sorted((wire(left,grid.left,a),wire(right,grid.right,b)) for a,b in masks))
                # The terms are unordered, including the two operands of a product.
                tag=phase,op,tuple(sorted((min(a,b),max(a,b)) for a,b in pairs))
                if tag in proposals:continue
                inputs=tuple(sorted(set(v&~1 for t in pairs for v in t if v>1)))
                if not inputs:raise ArithmeticError('constant candidate')
                local,delay=charge(op,pairs)
                if local==0:raise ArithmeticError('zero-cost internal request')
                if self.audit:
                    require(construct(u,tag,lambda z:z)==x,'decomposition error')
                    for z in inputs:
                        q=u.dep[z>>1]
                        require(q!=d and not q&~d,'not a proper subproblem')
                entries=sum(row.bit_count() for row in grid.rows)
                if phase:entries=grid.m*grid.n-entries
                load=sum(a.bit_count()*b.bit_count() for a,b in masks)
                proposals[tag]=Arc(tag,kind,pos,(grid.m,grid.n),entries,load-entries,local,delay,inputs)
        choices=tuple(proposals.values())
        require(choices,'no partition')
        self.stats['arcs']+=len(choices)
        require(self.stats['arcs']<=self.budget,'production cap')
        for a in choices:
            for key in a.inputs:self.fill(key)
        self.order.append(x)
        self.candidates[x]=choices

    def active(self,plan):
        require(len(plan)==len(self.order),'action count')
        count=Counter(self.roots)
        cells=0
        for x,p in zip(reversed(self.order),reversed(plan)):
            require(0<=p<len(self.candidates[x]),'nonexistent action')
            if count[x]:
                a=self.candidates[x][p]
                count.update(a.inputs)
                cells+=a.local
        return count,cells

    def realize(self,plan,check=True):
        live,proxy=self.active(plan)
        g=Graph(self.g.n)
        signals={v:i<<1 for v,i in self.pin.items()}
        arrival={v:0 for v in self.pin}
        def ref(q):return signals[q&~1]^(q&1)
        for x,j in zip(self.order,plan):
            if not live[x]:continue
            op=self.candidates[x][j]
            signals[x]=op.apply(g,ref)
            arrival[x]=op.delay+max(arrival[q] for q in op.inputs)
        g.out=[ref(v) for v in self.out]
        g=g.prune()
        if check:require(self.u.load(g)==self.out,'whole representation changed')
        record=dict(price=int(proxy),delay=max((arrival[x] for x in self.roots),default=0),
                    aig=len(g.gates)-g.n-1,depth=max(g.level[y>>1] for y in g.out),
                    shared=sum(v>1 for x,v in live.items() if x not in self.pin),
                    actions=sum(bool(live[x]) for x in self.order),digest=sha(g.binary()))
        return g,record

    def baseline(self,method='area',bias=.0,prior=None):
        """Strong local DP reference. Account for an incumbent fanout as an option."""
        factors={k:(0,0) for k in self.pin}
        preferred=Counter() if prior is None else self.active(prior)[0]
        steps=[]
        for x in self.order:
            def value(op):
                area=op.local+sum(factors[y][0]/max(1,preferred[y]) for y in op.inputs)
                depth=op.delay+max(factors[y][1] for y in op.inputs)
                if method=='depth':return depth,area,area,depth
                return area+bias*depth,depth,area,depth
            index,(*_,price,length)=min(enumerate(map(value,self.candidates[x])),key=lambda row:row[1])
            steps.append(index)
            factors[x]=price,length
        return steps

    def signature(self):
        return sha(raw([self.mode,self.boundaries,self.u.order,self.out,self.order,
            [[a.tag for a in self.candidates[x]] for x in self.order]]))


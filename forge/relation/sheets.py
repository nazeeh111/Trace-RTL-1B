"""Coupled Boolean matrix factorization over repeated multi-output cones.

The cut boundary of a gate-level design can cross several words at once.
Only some leaves are shared across lanes. Treat their assignments as
columns of a matrix, with one row per private assignment per lane.
A rectangle represents a private function AND a broadcast function.
The private row sets stay fixed during synthesis. Their column sets
are the *outputs* of a neural program and can change together.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from functools import lru_cache
from itertools import combinations
from specification import Problem,axes,step,Graph

@dataclass(frozen=True)
class Cone:
    root:int
    inner:frozenset
    leaves:tuple

@dataclass(frozen=True)
class Lane:
    cone:Cone
    address:tuple
    local:tuple
    phase:int
    target:tuple
    terms:tuple
    cost:int
    @property
    def gain(self):return len(self.cone.inner)-self.cost

def cones(g,width):
    """Grow only through gates whose users are contained in the cut."""
    users=defaultdict(set)
    for k,(u,v) in enumerate(g.gates[g.n+1:],g.n+1):
        users[u>>1].add(k);users[v>>1].add(k)
    for lit in g.out:users[lit>>1].add(-1)
    out=[]
    for k,(u,v) in enumerate(g.gates[g.n+1:],g.n+1):
        leaves={u>>1,v>>1};inner={k}
        while len(inner)<25:
            choices=[]
            for t in leaves:
                if t<=g.n or not users[t]<=inner:continue
                a,b=g.gates[t]
                saved=int(a>>1 in leaves)+int(b>>1 in leaves)
                if len(leaves)+1-saved<=width:
                    choices.append((saved,len(users[t]),g.level[t],-t))
            if not choices:break
            gate=-max(choices)[-1]
            leaves.remove(gate)
            inner.add(gate)
            leaves.update(x>>1 for x in g.gates[gate])
            if len(leaves)>=3 and len(inner)>=4 and 0 not in leaves:
                out.append(Cone(k,frozenset(inner),tuple(sorted(leaves))))
    return out

def opportunities(g,width=8,cap=120):
    """Intersect boundaries. No port names, bus indices or source types."""
    rows=cones(g,width)
    count=Counter(x for q in rows for x in q.leaves)
    bins=defaultdict(list)
    for i,q in enumerate(rows):
        common=sorted(q.leaves,key=lambda t:(-count[t],t))
        for k in range(2,min(6,len(common)-1)+1):
            if count[common[k-1]]<2:break
            if len(common)-k<=5:
                key=tuple(sorted(common[:k]))
                bins[key].append(i)
    def offers():
        for key,ix in bins.items():
            used=set();keep=[]
            for i in sorted(ix,key=lambda i:(-len(rows[i].inner),rows[i].root,i)):
                if used.isdisjoint(rows[i].inner):
                    keep.append(rows[i]);used.update(rows[i].inner)
            if len(keep)>=2:yield len(used),key,keep
    return sorted(offers(),key=lambda t:(-t[0],t[1]))[:cap]

def table(g,q,x):
    n=len(q.leaves)
    y=tuple(i for i in q.leaves if i not in x)
    mask,columns=axes(n)
    z=dict(zip(y+x,columns,strict=True))
    def read(v):return z[v>>1]^(mask if v&1 else 0)
    for i in sorted(q.inner):
        u,v=g.gates[i];z[i]=read(u)&read(v)
    b=1<<len(y)
    return y,tuple((z[q.root]>>(j*b))&((1<<b)-1) for j in range(1<<len(x)))

@lru_cache(None)
def dictionary(n):
    m,x=axes(n)
    offers={m:(0,'one')}
    for i,v in enumerate(x):
        for p in (0,1):offers[v^(p*m)]=(0,'input',i,p)
    for i,j in combinations(range(n),2):
        for k in range(5):
            v=step(i,j,k,x,m)
            for p in (0,1):offers[v^(p*m)]=(3 if k==4 else 1,'gate',i,j,k,p)
    return offers

def private(g,wires,d):
    recipe=dictionary(len(wires))[d]
    if recipe[1]=='one':return 1
    if recipe[1]=='input':return wires[recipe[2]]^recipe[3]
    _,_,i,j,k,p=recipe
    a,b=wires[i],wires[j]
    return (g.XOR(a,b) if k==4 else g.AND(a^(k&1),b^(k>>1)))^p


@lru_cache(8192)
def cover(n,target):
    """Costed cover by maximal rectangles, with bounded branch search."""
    width=1<<n
    whole=(1<<width)-1
    allcols=(1<<len(target))-1
    cells=sum(t<<(j*width) for j,t in enumerate(target))
    if not cells:return 0,()
    options=[];hit=defaultdict(list);reach=0
    for d,recipe in dictionary(n).items():
        active=mask=0
        for j,t in enumerate(target):
            if d&~t==0:
                active|=1<<j;mask|=d<<(j*width)
        if not active:continue
        idx=len(options)
        val=recipe[0]+1+int(d!=whole and active!=allcols)
        options.append((val,d,active,mask))
        reach|=mask
        remaining=mask
        while remaining:
            b=remaining&-remaining;remaining-=b
            hit[b].append(idx)
    if reach!=cells:return
    order=sorted(hit,key=lambda b:(len(hit[b]),b))
    budget=96
    best=(10**9,())
    seen={}
    def take(rest,score,path):
        nonlocal budget,best
        if not rest:
            best=min(best,(score-1,tuple(sorted(path))))
            return
        if budget<=0 or score>=best[0] or score>=seen.get(rest,10**9):return
        budget-=1
        seen[rest]=score
        active=next(i for i in order if rest&i)
        choices=sorted((options[i] for i in hit[active]),
            key=lambda z:(z[0]/(z[3]&rest).bit_count(),z[0],z[1]))
        for cost,d,cols,mask in choices:
            if score+cost-1>best[0]:continue
            take(rest&~mask,score+cost,path+((d,cols),))
    take(cells,0,())
    if best[1]:return best

def build(g,q,x):
    y,source=table(g,q,x)
    mask,_=axes(len(y))
    result=[]
    for inv in (0,1):
        target=tuple(t^(inv*mask) for t in source)
        row=cover(len(y),target)
        if row:
            cost,terms=row
            result.append(Lane(q,x,y,inv,target,terms,cost))
    return min(result,key=lambda a:(a.cost,len(a.terms),a.phase),default=None)

def project(lanes,program):
    """Predicate masks are full functions of *all* the common inputs."""
    arity=len(lanes[0].address)
    mask,z=axes(arity)
    for row in lanes:
        predicted=[0]*(1<<arity)
        for d,c in row.terms:
            fn=program.get(c,c)
            if fn&~mask:raise ArithmeticError('invalid address domain')
            for j in range(len(predicted)):
                if fn>>j&1:predicted[j]|=d
        if tuple(predicted)!=row.target:raise ArithmeticError('inexact rectangle product')

def relation(lanes,a,b,assigned=None):
    """All legal joint changes to the two specified column sets.

    For each of four possible responses the OR of the private row
    masks must coincide with the original target on every lane. Equal
    broadcast signals in a bank remain shared even in a relaxed cover.
    """
    mask,z=axes(len(lanes[0].address))
    live=[mask]*4
    assigned=assigned or {}
    for lane in lanes:
        left=right=0;held=[]
        for d,c in lane.terms:
            if c==a:left|=d
            elif c==b:right|=d
            else:held.append((d,assigned.get(c,c)))
        if not (left or right):continue
        for j,t in enumerate(lane.target):
            carry=0
            for d,c in held:
                if c>>j&1:carry|=d
            for k,v in enumerate((0,left,right,left|right)):
                if carry|v!=t:live[k]&=~(1<<j)
    p=Problem(z,tuple(live),mask)
    if not p.valid(assigned.get(a,a),assigned.get(b,b)):raise ArithmeticError('bad residual')
    return p


def decoder(g,pins,n,desired,edits):
    """Independent synthesis for every unassigned column, with hash sharing."""
    mask,z=axes(n)
    table={0:0,mask:1}
    for col,v in zip(z,pins,strict=True):table[col]=v;table[mask^col]=v^1
    @lru_cache(None)
    def synth(value,care):
        value&=care
        if not value:return 0
        if value==care:return 1
        for u,v in table.items():
            if u&care==value:return v
        if care==mask and value in dictionary(n):return private(g,pins,value)
        def estimate(x):
            low=care&~x;high=care&x
            return (sum(not any((t&block)==(value&block) for t in table) for block in (low,high)),
                    max((value&low).bit_count(),(value&high).bit_count()),x)
        x=min((v for v in z if (care&v) and (care&~v)),key=estimate)
        a,b=care&~x,care&x
        return g.MUX(table[x],synth(value&a,a),synth(value&b,b))
    shared={}
    for a,b,solution in edits:
        if a in shared or b in shared:raise ArithmeticError('changed column twice')
        u,v=solution.emit(g,pins)
        shared[a]=u
        if a!=b:shared[b]=v
        elif u!=v:raise ArithmeticError('aliased output')
    for c in sorted(desired):
        if c not in shared:shared[c]=synth(c,mask)
    return shared

def emit(g,signals,lane,shared):
    local=tuple(signals[v] for v in lane.local)
    return g.ANY(g.AND(private(g,local,d),shared[c]) for d,c in lane.terms)^lane.phase

def columns(lanes):
    return Counter(c for lane in lanes for d,c in lane.terms)

def price(lanes,edits):
    wires=sorted({i for row in lanes for i in row.cone.leaves})
    small=Graph(len(wires))
    labels={i:2*j for j,i in enumerate(wires,1)}
    s=lanes[0].address
    share=decoder(small,[labels[i] for i in s],len(s),columns(lanes),edits)
    small.out=[emit(small,labels,row,share) for row in lanes]
    return small.prune().score()

def rewrite(g,collection):
    roots={}
    for rows,edits in collection:
        for v in rows:
            if v.cone.root in roots:raise ArithmeticError('overlapping edits')
            roots[v.cone.root]=(v,edits)
    z=Graph(g.n)
    table={i:i*2 for i in range(g.n+1)}
    cache={}
    for i,(a,b) in enumerate(g.gates[g.n+1:],g.n+1):
        if i in roots:
            row,edits=roots[i]
            key=row.address,edits
            if key not in cache:
                pins=[table[x] for x in row.address]
                cache[key]=decoder(z,pins,len(pins),(),edits)
            # Other packets can have the same leaves and edits but
            # different private terms. Reuse only hash-consed signals.
            add=set(c for d,c in row.terms)-cache[key].keys()
            if add:
                pins=[table[x] for x in row.address]
                cache[key].update(decoder(z,pins,len(pins),add,()))
            table[i]=emit(z,table,row,cache[key])
        else:table[i]=z.AND(table[a>>1]^(a&1),table[b>>1]^(b&1))
    z.out=[table[v>>1]^(v&1) for v in g.out]
    return z.prune()

def masks(lanes):
    cols=columns(lanes)
    mask,z=axes(len(lanes[0].address))
    trivial={0,mask,*z,*(v^mask for v in z)}
    return sorted((u for u in cols if u not in trivial),key=lambda c:(-cols[c],c))

def pairs(lanes,flexible):
    from specification import parts
    mask,x=axes(len(lanes[0].address))
    terms=masks(lanes)
    counts=columns(lanes)
    def rank(pair):
        a,b=pair
        return (-(counts[a]*counts[b]),(a^b).bit_count(),a,b)
    proposed=sorted(combinations(terms,2),key=rank)[:6]
    for a,b in proposed:
        if flexible:task=relation(lanes,a,b)
        else:task=Problem(x,parts(a,b,mask),mask)
        yield a,b,task
    if len(terms)==1:
        # Encode the second bit as the constant zero. This avoids
        # accepting a different private solution on each use.
        c=terms[0]
        yield c,0,Problem(x,parts(c,0,mask),mask)

def plan(g,*,width=8,cap=120):
    for size,x,bank in opportunities(g,width,cap):
        lanes=tuple(lane for row in bank if (lane:=build(g,row,x)) and lane.gain>=0)
        if len(lanes)<2 or sum(t.gain for t in lanes)<1:continue
        project(lanes,{})
        yield lanes


def apply(original,model,*,width=8,cap=120,requests=64,beam=4,limit=7,flexible=True):
    if not 3<=width<=9 or not 1<=cap<=400 or not 1<=requests<=256:raise ValueError('sheet budget')
    g=original.prune()
    groups=sorted(plan(g,width=width,cap=cap),key=lambda r:-sum(v.gain for v in r))
    stats=Counter(groups=len(groups),before=g.score()[0])
    edges=[list(pairs(group,flexible)) for group in groups]
    batch={}
    # Visit every bank before investing in a second pair from any bank.
    if model is not None:
        for k in range(6):
            for items in edges:
                if k>=len(items):continue
                p=items[k][2]
                if len(batch)<requests:batch.setdefault(p,len(batch))
    answers=[]
    if batch:
        from search import solve
        answers,count=solve([(q,limit) for q in batch],model,beam=beam,limit=limit)
        stats.update(requests=len(batch),expanded=sum(count),solved=sum(bool(a) for a in answers),
                     flexible=sum(not p.exact() for p in batch))
    proposals=[]
    for lanes,items in zip(groups,edges,strict=True):
        base=price(lanes,())
        best=base;edits=();corrected={}
        for a,b,p in items:
            if p not in batch:continue
            # Only keep an improvement to the entire common graph.
            # Re-check interactions with earlier verified decisions.
            if a in corrected or b in corrected:continue
            next_edits=edits;next_values=corrected
            task=relation(lanes,a,b,corrected)
            for solution in answers[batch[p]][:4]:
                u,v=solution.verify(p).run(p)
                if not task.valid(u,v):continue
                candidate=edits+((a,b,solution),)
                value=price(lanes,candidate)
                if value<best:
                    best=value;next_edits=candidate
                    next_values={**corrected,a:u,b:v}
            edits,corrected=next_edits,next_values
        project(lanes,corrected)
        free=frozenset().union(*(q.cone.inner for q in lanes))
        gain=len(free)-best[0]
        if gain>0:
            proposals.append((gain,best[1],lanes,edits,free,base[0]-best[0],
                sum(1 for c,v in corrected.items() if c!=v)))
    def select(exponent):
        used=set();active=[];s=Counter()
        for gain,depth,lanes,edits,free,extra,changed in sorted(proposals,
                key=lambda q:(-q[0]/len(q[4])**exponent,q[1])):
            if not used.isdisjoint(free):continue
            active.append((lanes,edits))
            used.update(free)
            s.update(banks=1,lanes=len(lanes),gates=len(free),edits=len(edits),estimate=gain,
                     beyond_independent=extra,changed=changed)
        z=rewrite(g,active)
        return z,s
    z,counts=min([select(.0),select(.75),(g,Counter())],key=lambda r:r[0].score())
    stats.update(counts)
    if z is not g and not equivalent(g,z):
        stats.update(unproved=1)
        z=g
    stats.update(after=z.score()[0])
    return z,dict(stats)


def equivalent(g,h):
    """Check every output under binary primary inputs before advertising a bank."""
    from predicate import Predicates
    if g.n!=h.n or len(g.out)!=len(h.out):return False
    m=Predicates(g.n,max_queries=len(g.out))
    def insert(src):
        values=[2*i for i in range(1+g.n)]
        def read(v):return values[v>>1]^(v&1)
        for a,b in src.gates[src.n+1:]:values.append(m.AND(read(a),read(b)))
        return [read(v) for v in src.out]
    try:
        for a,b in zip(insert(g),insert(h),strict=True):
            if a!=b and m.witness(m.XOR(a,b)) is not False:return False
        return True
    finally:m.close()


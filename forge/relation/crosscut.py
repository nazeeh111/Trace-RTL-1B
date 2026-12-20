"""Synthesize new shared gates over divisors from proved alternative DAGs.

Begin at a cut of one implementation. Propagate complete truth tables
through every reachable derivation in the signed choice graph. Distinct
derivations of the same class can disagree on valuations of the cut that
cannot occur. Delete exactly those conflicting rows, retaining *all*
other rows. The neural decoder can now borrow intermediates from other
implementations. Check its answer on the whole remaining table, then
require a separate SAT alignment in the common primary input space.

No network score authorizes a merge. The ordinary extraction algorithm
still rejects cyclic assignments and an external verification gate still
checks the emitted RTL from scratch.
"""
from specification import Graph,Problem,parts,ROOT,signed
from windows import Enumerate
from forecast import dispatch as solve
from collections import defaultdict,Counter
from dataclasses import dataclass
import hashlib,sys
sys.path.append(str(ROOT/'choice'))
from unify import typed_prices

def dependencies(pool):
    """Freeze the available implementations before proposing any changes."""
    uses=defaultdict(list)
    for target,options in pool.candidates.items():
        for a,b,p in options:
            for u in (a>>1,b>>1):uses[u].append((2*target+p,a,b))
    return uses

def closure(uses,boundary,mask,stop,maximum=180):
    """Values are signed by their literal. Every derivation is sufficient.

    Induction starts with the cut variables. If two derived expressions
    disagree, equality of their class implies that the leaf valuation
    violates an invariant of the original circuit. The limit truncates
    propagation without making assumptions about unvisited values.
    """
    live=mask;work=[];signals={0:0}
    def put(lit,y):
        nonlocal live
        j=lit>>1
        value=y^(mask if lit&1 else 0)
        if j in signals:live&=~(signals[j]^value)
        else:
            signals[j]=value
            if j not in stop:work.append(j)
    for lit,y in boundary:put(lit,y)
    for j in work:
        for v,a,b in uses.get(j,()):
            if (a>>1) in stop or (b>>1) in stop:continue
            if a>>1 not in signals or b>>1 not in signals:continue
            x=signals[a>>1]^(mask if a&1 else 0)
            y=signals[b>>1]^(mask if b&1 else 0)
            put(v,x&y)
            if len(signals)>=maximum:break
        if len(signals)>=maximum:break
    if not live:raise ArithmeticError('inconsistent derivations')
    return signals,live

@dataclass(frozen=True)
class Binding:
    roots:tuple
    labels:tuple
    base:int
    cost:int
    novel:frozenset

def task(q,table,uses,paid,gap,cap):
    # A depth-zero observation freezes both functions exactly. SAT may
    # have identified a function and its complement across DAGs.
    if not q.problem.exact() or set(q.roots)!=q.tail:raise ValueError('need exact cut')
    mask=q.problem.mask
    boundary=tuple((table[t>>1]^(t&1),v) for t,v in zip(q.divisors,q.problem.inputs,strict=True))
    roots=tuple(table[i] for i in q.roots)
    stop={v>>1 for v in roots}
    if len(stop)!=2 or 0 in stop or any(t>>1 in stop for t,_ in boundary):return
    known,care=closure(uses,boundary,mask,stop)
    for y,v in zip(q.goal,roots,strict=True):
        if v>>1 in known:
            care&=~(y^known[v>>1]^(mask if v&1 else 0))
    if not care:raise ArithmeticError('empty care set')
    target=tuple(v&care for v in q.goal)
    columns=[];labels=[];seen={0}
    def add(label,t):
        value=t&care
        key=signed(value,care)
        if key not in seen:
            seen.add(key)
            columns.append(value);labels.append(label)
    for v,x in boundary:add(v,x)
    base=len(columns)
    excluded={table[j]>>1 for j in q.inner}|stop
    choices=[]
    for i,val in known.items():
        v=val&care
        if i in excluded or signed(v,care) in seen:continue
        if signed(v,care) in {signed(x,care) for x in target}:continue
        # Prefer existing fanout in this implementation and a small
        # signed Hamming distance to one of the requested functions.
        dist=min(min((v^x).bit_count(),care.bit_count()-(v^x).bit_count()) for x in target)
        choices.append((int(i not in paid),dist,-min(5,len(uses.get(i,()))),i,v))
    borrowed=set()
    for _,_,_,i,v in sorted(choices):
        if len(labels)>=min(base+gap,cap):break
        if signed(v,care) in seen:continue
        if i not in paid:borrowed.add(len(labels))
        add(i*2,v)
    if len(labels)<2 or any(signed(x,care) in {signed(c,care) for c in columns} for x in target):return
    p=Problem(tuple(columns),parts(*target,care),care)
    if not p.valid(*target):raise ArithmeticError('cut')
    return p,Binding(roots,tuple(labels),base,q.cost,frozenset(borrowed)),mask^care

def install(pool,binding,solution,name):
    """Install after local checking. Recheck the two roots independently.

    All references in the returned set are available on an acyclic
    derivation, even when later extraction chooses different fanins.
    """
    g=Graph(len(binding.labels))
    g.out=list(solution.emit(g,[i*2+2 for i in range(g.n)]))
    g=g.prune()
    prices=typed_prices(g)
    rows=[]
    ids=[0,*binding.labels]
    def read(literal):return ids[literal>>1]^(literal&1)
    for i,(x,y) in enumerate(g.gates[g.n+1:],g.n+1):
        a,b=read(x),read(y)
        z=pool.make(a,b)
        ids.append(z)
        # Every gate has its own definition. Keep an acyclic construction
        # for each newly materialized class even on an inconclusive SAT call.
        rows.append((z,a,b,i))
    out=list(map(read,g.out))
    align=all(pool.equal(x,y,1200) for x,y in zip(out,binding.roots,strict=True))
    added=set()
    for z,a,b,i in rows:
        count=len(pool.candidates[z>>1]) if z>>1>pool.n else 0
        pool.record(z,a,b,name,i,prices[i],prices[i])
        if z>>1>pool.n and len(pool.candidates[z>>1])>count:
            added.add((z>>1,(min(a,b),max(a,b),z&1)))
    # If the fast congruence check missed an equivalent node, copy a
    # definition across the boundary only after explicit equality.
    if align:
        for x,y in zip(out,binding.roots,strict=True):
            if x==y:continue
            for (a,b,p),r in list(pool.candidates.get(x>>1,{}).items()):
                tag=y^(x&1)^p
                before=len(pool.candidates.get(y>>1,{}))
                pool.record(tag,a,b,name,r[4],r[0]/r[2],r[1]/r[2])
                if len(pool.candidates.get(y>>1,{}))>before:added.add((y>>1,(a,b,tag&1)))
    return align,added

def expand(pool,src,table,model,*,sites=80,beam=4,limit=7,borrow=3,single=False):
    if not (1<=sites<=384 and 1<=beam<=32 and 2<=limit<=10 and 0<=borrow<=4):
        raise ValueError('saturation budget')
    if len(table)!=len(src.gates):raise ArithmeticError('wrong source labels')
    signals=dependencies(pool)
    view=Enumerate(src)
    paid=set(v>>1 for v in table)
    groups=defaultdict(list)
    stats=Counter()
    for _,patches in view.proposals(sites*2,depth=0):
        for q in patches[:24]:
            if len(groups)>=4*sites:break
            example=task(q,table,signals,paid,borrow,10)
            if example is None:continue
            p,b,missing=example
            stats.update(considered=1,removed=missing.bit_count(),outside=int(bool(b.novel)),
                         extended=int(b.base<len(b.labels)))
            groups[p].append(b)
    def priority(p):
        batch=groups[p]
        return (max(b.cost for b in batch)+1.5*any(b.novel for b in batch))*len(batch)**.38/len(p.inputs)**.3
    tasks=sorted(groups,key=priority,reverse=True)[:sites]
    stats['tasks']=len(tasks)
    requests=[(p,min(limit,max(b.cost for b in groups[p]))) for p in tasks]
    decoder=model[2] if isinstance(model,tuple) and model[0]=='contract' else model
    if hasattr(decoder,'begin'):decoder.begin(tasks)
    plans,counts=solve(requests,model,beam=beam,limit=limit,extra=0)
    stats['expanded']=sum(counts)
    digest=hashlib.sha256()
    added=set()
    original=len(pool.gates)
    for p,options in zip(tasks,plans,strict=True):
        stats.update(solved=int(bool(options)))
        for s in options[:1 if single else 3]:
            s.verify(p)
            uses={v for x in s.gates for v in x[:2]}|{z>>1 for z in s.roots}
            for b in groups[p]:
                if len(s.gates)>b.cost:continue
                ok,new=install(pool,b,s,'crosscut')
                digest.update(repr((b.roots,b.labels,s,ok,sorted(new))).encode())
                stats.update(tried=1,aligned=int(ok),added=len(new),
                    new_choices=sum(k<original for k,_ in new),
                    reuse=int(any(b.base<=v<len(b.labels) for v in uses)),
                    cross=int(bool(uses&b.novel)))
                added.update(new)
    pool.enrich()
    return dict(stats,digest=digest.hexdigest(),vertices=len(pool.gates)-original),added

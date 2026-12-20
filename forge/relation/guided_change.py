"""Synthesize and compose edits priced at the observing boundary.

A program may spend more AIG nodes at the replaced signals if it simplifies
their consumers. Each edit satisfies the complete external truth table of
its window. All composed edits also require a global output check.
"""
from specification import Graph,axes
from ledger import sha
from ripple import costs
from replace import benefit,combine
from windows import Enumerate
from search import solve
from predicate import Predicates
from collections import Counter
from dataclasses import dataclass
import math

def extract(g,view,q,answer=None):
    """Build the observed cut at runtime without importing any training data.

    The traversal is independent of the training mapper in measured.py.
    Rebuild the two sides at exactly the divisors used by the solver.
    """
    n=len(q.divisors)
    mask,axes0=axes(n)
    h=Graph(n)
    ids={k>>1:2*j for j,k in enumerate(q.divisors,1)}
    if (len(ids)!=n or any(v&1 for v in q.divisors)
            or (mask,axes0)!=(q.problem.mask,q.problem.inputs)):
        raise ArithmeticError('divisor order')
    if answer is not None:
        pair=answer.verify(q.problem).emit(h,list(ids.values()))
        ids.update(zip(q.roots,pair,strict=True))
    for node in sorted(q.footprint if answer is None else q.tail):
        if node in ids:continue
        a,b=g.gates[node]
        ids[node]=h.AND(ids[a//2]^(a&1),ids[b//2]^(b&1))
    table=[0,*axes0]
    def value(x):return table[x//2]^(mask if x&1 else 0)
    for a,b in h.gates[n+1:]:table.append(value(a)&value(b))
    keep={0,mask,*axes0}
    signature=[]
    for node in sorted(q.tail):
        if node not in view.sinks and view.used[node]<=q.tail:continue
        wire=ids[node]
        y=value(wire)
        signature.append(y)
        if y not in keep:h.out.append(wire);keep.add(y)
    return h.prune(),tuple(signature)

@dataclass
class Offer:
    move:object
    weight:float
    local_change:float
    shared:int

def pack(offers):
    # Greedy independent sets with several normalizations followed by
    # improving exchanges. No actual mapping label enters this search.
    best=[];score=0.
    if not offers:return best
    for power in (0.,.5,1.):
        rows=sorted(offers,key=lambda o:(-o.weight/o.move.size**power,o.move.height,
                                         -o.move.gain,o.move.patch.roots))
        owners={};keep={}
        def add(i):
            keep[i]=rows[i]
            for u in rows[i].move.patch.footprint:owners[u]=i
        for i,o in enumerate(rows):
            if o.move.patch.footprint.isdisjoint(owners):add(i)
        for i,o in enumerate(rows):
            if i in keep:continue
            rivals={owners[x] for x in o.move.patch.footprint if x in owners}
            if sum(keep[k].weight for k in rivals)>=o.weight-1.e-7:continue
            for k in sorted(rivals):
                for x in keep.pop(k).move.patch.footprint:del owners[x]
            add(i)
        value=sum(o.weight for o in keep.values())
        if value>score:best=list(keep.values());score=value
    return best

def options(src,view,model,amount,depth,beam,limit):
    jobs=view.proposals(amount,depth=depth,cap=8)
    requests=[(p,min(limit,max(q.cost for q in parts)+1)) for p,parts in jobs]
    if not jobs:return [],Counter()
    if hasattr(model[2],'begin'):model[2].begin([p for p,parts in jobs])
    answers,visits=solve(requests,model,beam=beam,limit=limit,extra=1)
    stats=Counter(tasks=len(jobs),solved=sum(map(bool,answers)),expanded=sum(visits),
                  plans=sum(map(len,answers)),joint=sum(not p.cartesian() for p,parts in jobs))
    # Avoid letting a heavily repeated lane consume every slot.
    active=[(parts,plans) for (_,parts),plans in zip(jobs,answers,strict=True) if plans]
    output=[]
    for k in range(max((len(parts) for parts,_ in active),default=0)):
        for parts,plans in active:
            if k<len(parts):output.append((parts[k],plans))
            if len(output)>=amount*3:return output,stats
    return output,stats

def offer(g,src,view,work,model,height,alpha,margin,stats):
    graphs={};queue=[]
    def remember(h):
        if not h.out or not h.score()[0]:return
        key=sha(h.binary())
        graphs.setdefault(key,h)
        return key
    bound=len(g.gates)
    for patch,plans in work:
        original,signature=extract(src,view,patch)
        key=remember(original)
        if not key:continue
        seen={key}
        for plan in plans:
            h,truth=extract(src,view,patch,plan)
            if truth!=signature:raise ArithmeticError('observation contract')
            node=remember(h)
            if node is None or node in seen:continue
            seen.add(node)
            item=benefit(g,view,patch,plan,bound)
            if item.height>height:continue
            savings=original.score()[0]-h.score()[0]
            # Outside the isolated cut a divisor can be reused, but also
            # charge any loss of sharing. Do not count these vertices twice.
            shared=item.gain-savings
            queue.append((key,node,item,shared))
    ordered=list(graphs)
    prices={}
    for i in range(0,len(ordered),128):
        keys=ordered[i:i+128]
        pred=costs([graphs[t] for t in keys],model)
        if any(not 0<x<1.e5 or not math.isfinite(x) for x in pred):raise ArithmeticError('pricing')
        prices.update(zip(keys,pred,strict=True))
    proposals=[]
    for key,node,item,shared in queue:
        local=float(prices[key]-prices[node])
        weight=local+alpha*shared
        if weight>margin:proposals.append(Offer(item,weight,local,shared))
    stats.update(choices=len(queue),graphs=len(graphs),offers=len(proposals),
                 nongreedy=sum(x.move.gain<=0 for x in proposals))
    return pack(proposals)

def run(src,g,model,scorer,*,amount,beam,depth,limit,height,alpha,margin):
    view=Enumerate(src)
    work,stats=options(src,view,model,amount,depth,beam,limit)
    chosen=offer(g,src,view,work,scorer,height,alpha,margin,stats)
    accepted=[];result=src
    def attempt(part):
        nonlocal result,accepted
        if not part or stats['checks']>=40:return
        joined=accepted+part
        stats['checks']+=1
        try:out=combine(g,[o.move for o in joined],src.out)
        except (RecursionError,ArithmeticError):out=None
        if out is not None:
            g.out=out
            candidate=g.prune()
            if (candidate.score()[0]<=src.score()[0]+max(2,src.score()[0]//16) and
                    candidate.score()[1]<=src.score()[1]+height):
                bad=g.ANY(g.XOR(a,b) for a,b in zip(src.out,out,strict=True))
                if bad==0 or g.witness(bad) is False:
                    accepted=joined
                    result=candidate
                    return
                stats['inconclusive']+=1
        if len(part)>1:
            split=len(part)//2
            attempt(part[:split]);attempt(part[split:])
    attempt(chosen)
    stats.update(available=len(chosen),selected=len(accepted),countertrend=sum(o.move.gain<=0 for o in accepted),
                 mutual=sum(o.move.coupled for o in accepted),unknown=g.hist['unknown'],
                 saved=src.score()[0]-result.score()[0],sat=g.hist['sat'])
    detail=[dict(roots=o.move.patch.roots,divisors=o.move.patch.divisors,area=round(o.local_change,6),
                weight=round(o.weight,6),shared=o.shared,gain=o.move.gain,delay=o.move.height,
                coupled=o.move.coupled,gates=o.move.plan.gates,outputs=o.move.plan.roots) for o in accepted]
    return result,dict(stats),detail

def apply(original,model,scorer,*,amount=128,beam=6,depth=3,limit=7,height=2,alpha=.60,margin=.14):
    if not (1<=amount<=512 and 1<=beam<=12 and 1<=depth<=5 and 2<=limit<=10
            and 0<=height<=5 and 0<=alpha<=2. and 0<=margin<=2.):raise ValueError('proposal limits')
    if not isinstance(model,tuple) or model[0]!='contract':raise ValueError('proposal policy')
    if scorer=='nodes':alpha=1.
    src=original.prune()
    g=Predicates(src.n,max_queries=8192)
    try:
        for i,(a,b) in enumerate(src.gates[src.n+1:],src.n+1):
            v=g.add(a,b)
            if v!=2*i:raise ArithmeticError('source numbering')
            g.hash[tuple(sorted((a,b)))]=v
        return run(src,g,model,scorer,amount=amount,beam=beam,depth=depth,limit=limit,
                   height=height,alpha=alpha,margin=margin)
    finally:g.close()

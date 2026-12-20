"""Place a batch of disjoint joint rewrites and re-prove the whole circuit."""
from dataclasses import dataclass
from collections import Counter
from math import sqrt
from windows import Enumerate
from search import solve,restricted
from predicate import Predicates

@dataclass
class Move:
    patch:object
    plan:object
    gain:int
    height:int
    coupled:bool
    @property
    def size(self):return len(self.patch.footprint)

def combine(g,changes,outputs):
    # Rebuild a new DAG. A divisor can be later than the root in the
    # original numbering. Reject feedback rather than cutting a cycle.
    picked={}
    for q in changes:
        for j,k in enumerate(q.patch.roots):
            if k in picked:raise ArithmeticError('double edit')
            picked[k]=q,j
    assigned={};visiting=set()
    def value(v):
        i=v>>1
        if i<=g.n:return v
        if i in visiting:raise ArithmeticError('circular patch')
        if i not in assigned:
            visiting.add(i)
            if i in picked:
                move,index=picked[i]
                y=move.plan.emit(g,[value(q) for q in move.patch.divisors])
                for k,x in zip(move.patch.roots,y):assigned[k]=x
            else:
                a,b=g.gates[i]
                assigned[i]=g.AND(value(a),value(b))
            visiting.remove(i)
        return assigned[i]^(v&1)
    return [value(v) for v in outputs]

def benefit(g,view,patch,answer,bound):
    # Charge an existing neighbouring divisor only once. Account for
    # downstream simplifications inside the observation cone as well.
    ans=answer.verify(patch.problem).emit(g,patch.divisors)
    signals=dict(zip(patch.roots,ans))
    values=[]
    old=[]
    def read(v):return signals.get(v>>1,(v>>1)*2)^(v&1)
    for k in sorted(patch.tail):
        if k not in signals:
            a,b=g.gates[k]
            signals[k]=g.AND(read(a),read(b))
        if k in view.sinks or not view.used[k]<=patch.tail:
            values.append(signals[k])
            old.append(g.level[k])
    footprint=patch.footprint
    found=set()
    stack=[v>>1 for v in values]
    while stack:
        i=stack.pop()
        if (i<bound and i not in footprint) or i in found:continue
        found.add(i)
        for x in g.gates[i]:stack.append(x>>1)
    gain=len(footprint)-len(found)
    diff=max(g.level[v>>1]-a for a,v in zip(old,values))
    return Move(patch,answer,gain,diff,patch.nonlocal_change(answer))

def pack(moves):
    def select(p):
        used=set();items=[]
        for q in sorted(moves,key=lambda q:(-q.gain/q.size**p,q.height,q.size,q.plan.charge(),q.patch.roots)):
            if used.isdisjoint(q.patch.footprint):
                items.append(q)
                used.update(q.patch.footprint)
        return items
    return max((select(p) for p in [0.,.5,1.]),key=lambda items:sum(q.gain for q in items))

def apply(original,model,*,amount=160,beam=4,relation='joint',cap=8,
          depth=3,limit=7,extra=0,allow_height=2):
    src=original.prune()
    view=Enumerate(src)
    groups=view.proposals(amount,depth,cap)
    jobs={}
    for p,items in groups:
        for q in items:
            task=restricted(p,q.goal,relation)
            jobs.setdefault(task,[]).append(q)
    # Individual contracts may differ for distinct incumbent codes.
    # Cap the number of unique neural queries in every arm.
    batch=sorted(jobs,key=lambda p:-sum(q.cost for q in jobs[p])/(len(jobs[p])**.6))[:amount]
    requests=[(p,min(limit,max(q.cost for q in jobs[p]))) for p in batch]
    active=model[2] if isinstance(model,tuple) and model[0]=='contract' else model
    if batch and hasattr(active,'begin'):active.begin(batch)
    solutions,visits=solve(requests,model,beam=beam,limit=limit,extra=extra)
    stats=Counter(tasks=len(batch),joint=sum(not p.cartesian() for p in batch),expanded=sum(visits),
                  sites=sum(len(jobs[p]) for p in batch),solved=sum(map(bool,solutions)))
    g=Predicates(src.n)
    try:
        for i,(a,b) in enumerate(src.gates[src.n+1:],src.n+1):
            v=g.add(a,b)
            g.hash[tuple(sorted((a,b)))]=v
        bound=len(g.gates)
        proposals=[]
        for p,plans in zip(batch,solutions):
            if not plans:continue
            for q in jobs[p]:
                for ans in plans:
                    move=benefit(g,view,q,ans,bound)
                    if move.gain<=0 or move.height>allow_height:continue
                    proposals.append(move)
        chosen=pack(proposals)
        stats.update(moves=len(proposals),available=len(chosen),nominal=sum(item.gain for item in chosen))
        # Check actual size, level and all-output SAT before taking a batch.
        # Failure or an unknown result can never displace src.
        result=src
        accepted=[]
        def attempt(rows):
            nonlocal result,accepted
            if not rows or stats['proofs']>=40:return
            stats['proofs']+=1
            cand=accepted+rows
            try:out=combine(g,cand,src.out)
            except (ArithmeticError,RecursionError):out=None
            if out is not None:
                g.out=out
                check=g.prune()
                if (check.score()[0]<result.score()[0] and
                        check.score()[1]<=src.score()[1]+allow_height):
                    bad=g.ANY(g.XOR(a,b) for a,b in zip(src.out,out,strict=True))
                    if bad==0 or g.witness(bad) is False:
                        result=check
                        accepted=cand
                        return
                    stats['inconclusive']+=1
            if len(rows)>1:
                i=len(rows)//2
                attempt(rows[:i]);attempt(rows[i:])
        attempt(chosen)
        stats.update(selected=len(accepted),mutual=sum(q.coupled for q in accepted),unknown=g.hist['unknown'],
                     saved=src.score()[0]-result.score()[0])
        records=[dict(roots=q.patch.roots,divisors=q.patch.divisors,gain=q.gain,delay=q.height,
                      coupled=q.coupled,gates=q.plan.gates,outputs=q.plan.roots) for q in accepted]
        return result,dict(stats),records
    finally:g.close()

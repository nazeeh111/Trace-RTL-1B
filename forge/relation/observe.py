"""Simultaneous edits with global counterexample recycling.

A sample of primary assignments guides the generator. Each surviving
program must independently pass a full-cone SAT check. After packing we
prove all outputs again, including interactions between disjoint cones.
A rejected program can supply observations to *all* subsequent sites.
"""
from dataclasses import replace
from collections import Counter,defaultdict
import random
from windows import Enumerate
from search import restricted
from forecast import dispatch as solve
from specification import Problem,axes,corr
from predicate import Predicates
from replace import benefit,combine,pack

def simulate(g,patterns):
    m=(1<<len(patterns))-1
    signals=[0]
    for i in range(g.n):
        signals.append(sum(((bits>>i)&1)<<j for j,bits in enumerate(patterns)))
    def read(x):return signals[x>>1]^(m if x&1 else 0)
    for u,v in g.gates[g.n+1:]:
        signals.append(read(u)&read(v))
    return signals,m

def stimulus(n,size,rng):
    if size<8:raise ValueError('sample count')
    mask=(1<<n)-1
    values=[0,mask]
    for i in range(size-2):
        x=rng.getrandbits(n)
        if i%4<2:x&=rng.getrandbits(n)&rng.getrandbits(n)
        if i%4==1:x^=mask
        values.append(x)
    return values

def project(columns,m,legal):
    """Intersect allowed codes on observations with equal divisor values."""
    n=len(columns)
    allrows,_=axes(n)
    allowed=[allrows]*4
    def visit(i,key,active):
        if not active:return
        if i==n:
            for k,v in enumerate(legal):
                if active&~v:allowed[k]^=1<<key
            return
        r=active&columns[i]
        visit(i+1,key,active^r)
        visit(i+1,key|(1<<i),r)
    visit(0,0,m)
    return tuple(allowed)

class Watch:
    def __init__(self,view):
        self.view=view
        self.src=view.g
        self.descendants={}
    def scope(self,roots):
        if roots not in self.descendants:
            fan=set(roots)
            q=list(roots)
            while q:
                more=self.view.used[q.pop()]-fan
                fan.update(more);q.extend(more)
            self.descendants[roots]=(sorted(fan-set(roots)),sorted(fan&self.view.sinks))
        return self.descendants[roots]
    def legal(self,roots,signals,m):
        # A program may be wrong at an intermediate root and correct
        # at every externally visible output. Check all four interventions.
        order,probes=self.scope(roots)
        allowed=[]
        for code in range(4):
            changed={v:m if (code>>k)&1 else 0 for k,v in enumerate(roots)}
            def read(lit):
                k=lit>>1
                return changed.get(k,signals[k])^(m if lit&1 else 0)
            for k in order:
                a,b=self.src.gates[k]
                changed[k]=read(a)&read(b)
            ok=m
            for k in probes:ok&=~(signals[k]^changed[k])
            allowed.append(ok)
        return tuple(allowed)

    def add(self,patterns,patches,old):
        y,m=simulate(self.src,patterns)
        cached={}
        for j,q in enumerate(patches):
            if q.roots not in cached:cached[q.roots]=self.legal(q.roots,y,m)
            columns=[y[v>>1]^(m if v&1 else 0) for v in q.divisors]
            observed=project(columns,m,cached[q.roots])
            if j in old:observed=tuple(x&z for x,z in zip(old[j].allowed,observed))
            p=Problem(q.problem.inputs,observed,q.problem.mask)
            if not p.valid(*q.goal):raise ArithmeticError('inconsistent incumbent')
            if any(x&~z for x,z in zip(q.problem.allowed,p.allowed)):
                raise ArithmeticError('contract tightened beyond a sound local condition')
            old[j]=p

def all_outputs(g,src,changes):
    try:out=combine(g,changes,src.out)
    except (ArithmeticError,RecursionError):return None,None
    diff=g.ANY(g.XOR(a,b) for a,b in zip(src.out,out,strict=True))
    return (False if diff==0 else g.witness(diff)),out

def work(src,view,g,model,patches,*,relation,beam,limit,allow_height,
         extra,amount,rounds,samples,seed,feedback,novelty='plain'):
    rng=random.Random(seed)
    tracker=Watch(view)
    reference={(q.roots,q.divisors):q.problem for q in patches}
    def original_valid(q):
        t=reference[q.patch.roots,q.patch.divisors]
        return t.valid(*q.plan.run(t))
    bound=len(g.gates)
    stats=Counter(sites=len(patches),tasks=0)
    table={}
    if feedback=='local':
        for i,item in enumerate(patches):table[i]=item.problem
    else:tracker.add(stimulus(src.n,samples,rng),patches,table)
    stats.update(relaxed=sum(table[i]!=q.problem for i,q in enumerate(patches)))
    net=model[2] if isinstance(model,tuple) and model[0]=='contract' else model
    waiting=set(range(len(patches)))
    good={}
    memo={}
    witnesses=set()
    by_round=[]
    for step in range(rounds):
        jobs=defaultdict(list)
        for i in sorted(waiting):
            q=patches[i]
            task=restricted(table[i],q.goal,relation)
            if novelty!='plain':
                from support_drop import intervene
                allowed,flags=intervene(len(task.inputs),task.allowed,q.goal,mode=novelty)
                task=Problem(task.inputs,allowed,task.mask)
                stats.update({'novelty_'+k:int(v) for k,v in flags.items()})
            jobs[task].append(i)
        batch=sorted(jobs,key=lambda p:-sum(patches[i].cost for i in jobs[p])/(len(jobs[p])**.6))[:amount]
        if not batch:break
        if hasattr(net,'begin'):net.begin(batch)
        req=[(p,min(limit,max(patches[i].cost for i in jobs[p]))) for p in batch]
        ans,visits=solve(req,model,beam=beam,limit=limit,extra=extra)
        stats.update(tasks=len(batch),solved=sum(map(bool,ans)),expanded=sum(visits))
        more=set()
        fresh=set()
        for p,plans in zip(batch,ans):
            if not plans:continue
            for i in jobs[p]:
                q=replace(patches[i],problem=table[i])
                moves=[]
                for plan in plans:
                    mv=benefit(g,view,q,plan,bound)
                    if mv.gain>0 and mv.height<=allow_height:moves.append(mv)
                for move in sorted(moves,key=lambda e:(-e.gain,e.height,e.plan.charge())):
                    key=(i,move.plan)
                    if key not in memo:
                        stats['proposed']+=1
                        memo[key]=all_outputs(g,src,[move])[0]
                    result=memo[key]
                    if result is False:
                        good[i]=move
                        stats['proved']+=1
                        if step:stats['refined']+=1
                        more.discard(i)
                        break
                    if result is None:continue
                    if feedback=='local':raise ArithmeticError('unsound local patch')
                    fresh.add(result);more.add(i)
                if i in good or i in more:continue
        fresh-=witnesses
        witnesses.update(fresh)
        by_round.append(dict(tasks=len(batch),new_patterns=len(fresh),proved=len(good),pending=len(more)))
        if not more or not fresh or step+1>=rounds or feedback=='local':break
        if feedback=='random':more_patterns=[rng.getrandbits(src.n) for _ in fresh]
        else:more_patterns=sorted(fresh)
        tracker.add(more_patterns,patches,table)
        waiting=more
    stats['counterexamples']=len(witnesses)
    chosen=pack(list(good.values()))
    stats.update(available=len(chosen),nominal=sum(q.gain for q in chosen))
    accepted=[]
    result=src
    def attempt(items):
        nonlocal accepted,result
        if not items or stats['checks']>=48:return
        stats['checks']+=1
        value,out=all_outputs(g,src,accepted+items)
        if value is False:
            g.out=out
            candidate=g.prune()
            if candidate.score()[0]<result.score()[0] and candidate.score()[1]<=src.score()[1]+allow_height:
                accepted+=items;result=candidate
                return
        if len(items)>1:
            mid=len(items)//2
            attempt(items[:mid]);attempt(items[mid:])
    attempt(chosen)
    # In sample-based arms a failed isolated edit has an external
    # witness. The local control uses only the internal contract.
    stats.update(selected=len(accepted),mutual=sum(q.coupled for q in accepted),
                 relaxed_selected=sum(not original_valid(q) for q in accepted),
                 sat=g.hist['sat'],unknown=g.hist['unknown'],saved=src.score()[0]-result.score()[0])
    detail=[dict(roots=q.patch.roots,divisors=q.patch.divisors,gain=q.gain,delay=q.height,
                 coupled=q.coupled,relaxed=not original_valid(q),
                 gates=q.plan.gates,outputs=q.plan.roots) for q in accepted]
    return result,dict(stats,refinement=by_round),detail

def apply(original,model,*,amount=120,beam=4,relation='joint',cap=8,depth=3,limit=7,
          extra=0,allow_height=2,iterations=3,samples=512,seed=823,feedback='counterexample',novelty='plain'):
    if feedback not in ('local','counterexample','random'):raise ValueError('mode')
    if not 2<=cap<=8 or not 1<=amount<=2048 or not 1<=iterations<=8 or not 8<=samples<=4096:
        raise ValueError('observation budget')
    src=original.prune()
    view=Enumerate(src)
    groups=view.proposals(amount,depth,cap)
    patches=[q for p,items in groups for q in items[:8]]
    g=Predicates(src.n,max_queries=8192)
    try:
        for i,(a,b) in enumerate(src.gates[src.n+1:],src.n+1):
            v=g.add(a,b)
            g.hash[tuple(sorted((a,b)))]=v
        return work(src,view,g,model,patches,relation=relation,beam=beam,limit=limit,
                    allow_height=allow_height,extra=extra,amount=amount,rounds=iterations,
                    samples=samples,seed=seed,feedback=feedback,novelty=novelty)
    finally:g.close()

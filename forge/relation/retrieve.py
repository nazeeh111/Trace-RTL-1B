"""Use predicted *intermediate functions* to retrieve reusable circuit signals.

An existing signal may implement a useful step far outside the removable
cone. It may also be useful in only one output mode. Ask the operand model
what operations it would perform on the local problem, simulate them in
the whole circuit, and retrieve approximate functional neighbours. Query
the model again in this enlarged basis. No approximate match is a proof.
"""
from dataclasses import replace
from collections import Counter,defaultdict
import random,math,hashlib
import numpy as np
from windows import Enumerate
from predicate import Predicates
from specification import Problem,step,signed
from shrink import oracle
from search import solve
from observe import Watch,stimulus,simulate,all_outputs
from replace import benefit,pack

def decode(index,n):
    h,k=divmod(int(index),5)
    i,j=divmod(h,n)
    if not 0<=i<j<n:raise ValueError('bad operands')
    return i,j,k

def predict(patches,model,seed,count):
    rng=np.random.default_rng(seed)
    tasks=defaultdict(list)
    for q in patches:tasks[q.problem].append(q)
    by_size=defaultdict(list)
    for p in tasks:by_size[len(p.inputs)].append(p)
    net=model[2]
    if hasattr(net,'begin'):net.begin(list(tasks))
    result={}
    for n,rows in by_size.items():
        for offset in range(0,len(rows),48):
            group=rows[offset:offset+48]
            z,_=oracle([(p.inputs,p) for p in group],net,rng,.55)
            for p,row in zip(group,z,strict=True):
                result[p]=[decode(x,n) for x in np.argsort(-row,kind='stable')[:count] if row[x]>-1000]
    return result

def correlation(x,y,care):
    # Magnitude of phi coefficient. Either output sign is free in the AIG.
    n=care.bit_count()
    x=x&care;y=y&care
    a,b=x.bit_count(),y.bit_count()
    den=a*b*(n-a)*(n-b)
    if den<=0:return 0.
    return abs(n*(x&y).bit_count()-a*b)/math.sqrt(den)

def truths(q,signals,mask):
    return tuple(signals[v>>1]^(mask if v&1 else 0) for v in q.divisors)

def retrieve(view,q,probes,signals,m,allowed,count,kind,seed):
    """Exclude ancestors using an internal removed node as well as all descendants."""
    g=view.g
    cols=truths(q,signals,m)
    care=m^(allowed[0]&allowed[1]&allowed[2]&allowed[3])
    if care.bit_count()<4:return ()
    targets=[]
    if kind=='active':
        targets=[(step(i,j,k,cols,m),1./(1.+.075*l)) for l,(i,j,k) in enumerate(probes)]
    targets.extend((signals[u],.86) for u in q.roots)
    # A high match against parity also captures binate rewrites.
    targets.append((signals[q.roots[0]]^signals[q.roots[1]],.78))
    blocked=sum(1<<x for x in q.inner)
    leaves={v>>1 for v in q.divisors}
    support=0
    for k in leaves:support|=view.pred[k]
    support&=(1<<(g.n+1))-1
    bound=max(g.level[i] for i in q.roots)+1
    seen={signed(v,m) for v in cols}
    seen.add(0)
    eligible=[]
    for i in range(g.n+1,len(g.gates)):
        if i in leaves or g.level[i]>bound or view.pred[i]&blocked:continue
        if not support&view.pred[i]:continue
        v=signals[i]
        if signed(v,m) in seen:continue
        eligible.append(i)
    if len(eligible)>256:
        # Spend a bounded number of comparisons on highly related cones.
        eligible=sorted(eligible,key=lambda k:(-(view.pred[k]&support).bit_count(),
                            -len(view.used[k]),g.level[k],k))[:256]
    rng=random.Random(seed+q.roots[0]*1009+q.roots[1])
    candidates=[]
    for k in eligible:
        v=signals[k]
        scores=[scale*correlation(y,v,care) for y,scale in targets]
        if kind=='random':value=rng.random()
        else:value=max(scores)+.014*min(4,len(view.used[k]))-.002*g.level[k]
        candidates.append((value,-k))
    chosen=[]
    for value,index in sorted(candidates,reverse=True):
        i=-index
        key=signed(signals[i],m)
        if key in seen:continue
        seen.add(key);chosen.append(2*i)
        if len(chosen)==count:break
    return tuple(chosen)

def targeted(g,patches,n,seed,limit):
    # Expose rare cases without assuming that all local minterms are reachable.
    points=stimulus(n,144,random.Random(seed))
    simulated,m=simulate(g,points)
    score={}
    for q in patches:
        for i in q.roots:
            hits=simulated[i].bit_count()
            if min(hits,len(points)-hits)<3:
                lit=i*2+int(hits*2>len(points))
                score[lit]=max(score.get(lit,0),q.cost)
    for lit in sorted(score,key=lambda k:(-score[k],k))[:limit*3]:
        w=g.witness(lit)
        if w is not None and w is not False and w not in points:points.append(w)
        if len(points)>=144+limit:break
    return points

def snapshot(src,wat,patterns,patches):
    if not 1<=len(patterns)<=256:raise ValueError('native observation cap')
    sig,m=simulate(src,patterns)
    ok={k:wat.legal(k,sig,m) for k in dict.fromkeys(q.roots for q in patches)}
    return sig,m,ok

def expand(view,wat,points,patches,net,kind,count,seed):
    if kind not in ('active','random','goals','none'):raise ValueError('retrieval')
    if kind=='none':return patches
    sig,m,ok=snapshot(view.g,wat,points,patches)
    queries=predict(patches,net,seed,6) if kind=='active' else {}
    output=[]
    for q in patches:
        z=retrieve(view,q,queries.get(q.problem,[]),sig,m,ok[q.roots],count,kind,seed)
        output.append(replace(q,divisors=q.divisors+z))
    return output

def measure(q,sig,m,allowed,more):
    def bind(signals,mask,ok):
        return truths(q,signals,mask),ok,tuple(signals[i] for i in q.roots)
    x,r,t=bind(sig,m,allowed)
    if more:
        y,s,z=bind(*more)
        shift=m.bit_length()
        def cat(a,b):return tuple(u|(v<<shift) for u,v in zip(a,b,strict=True))
        x,r,t=cat(x,y),cat(r,s),cat(t,z)
        m|=more[1]<<shift
    if m.bit_length()>256:raise ArithmeticError('too many patterns')
    problem=Problem(x,r,m)
    if not problem.valid(*t):raise ArithmeticError('invalid incumbent')
    return replace(q,problem=problem,goal=t)

def refers(plan,ordinary,total):
    refs={j for i,k,_ in plan.gates for j in (i,k)}|{r>>1 for r in plan.roots if r>=0}
    return any(ordinary<=j<total for j in refs)

def run(src,view,solver,model,*,kind,count,sites,iterations,beam,limit,seed,bias,scorer):
    table=Watch(view)
    groups=view.proposals(sites)
    patches=[q for p,items in groups for q in items[:3]][:sites]
    first=targeted(solver,patches,src.n,seed,32)
    pool=expand(view,table,first,patches,model,kind,count,seed)
    sizes=[len(q.divisors) for q in patches]
    active=list(range(len(patches)))
    witnesses=defaultdict(set)
    guesses={};cache={};details=[]
    stats=Counter(tasks=0,sites=len(active),features=sum(len(q.divisors)-n for q,n in zip(pool,sizes)),
                  targeted=len(first)-144)
    safety=set()
    for k in range(iterations):
        if not active:break
        # Keep local refutations at every future step. Share other tasks'
        # counterexamples up to the fixed truth-table capacity.
        common=first+sorted(safety)[:208-len(first)]
        sig,m,ok=snapshot(src,table,common,[pool[i] for i in active])
        jobs=defaultdict(list)
        for i in active:
            q=pool[i]
            personal=sorted(witnesses[i]-set(common))
            suffix=None
            if personal:
                if len(common)+len(personal)>256:continue
                y,s=simulate(src,personal)
                suffix=(y,s,table.legal(q.roots,y,s))
            problem=measure(q,sig,m,ok[q.roots],suffix)
            jobs[problem.problem].append((i,problem))
        problems=list(jobs)
        if not problems:break
        if hasattr(model[2],'begin'):model[2].begin(problems)
        requests=[(p,min(limit,max(item.cost for i,item in jobs[p]))) for p in problems]
        result,counts=solve(requests,model,beam=beam,limit=limit)
        stats.update(tasks=len(problems),expanded=sum(counts),solved=sum(bool(a) for a in result))
        pending=set();incoming=set()
        for p,plans in zip(problems,result,strict=True):
            for i,q in jobs[p]:
                prior_witnesses=frozenset(witnesses[i])
                trials=[]
                for program in plans:
                    move=benefit(solver,view,q,program,len(src.gates))
                    if move.gain<=0 or move.height>2:continue
                    remote=refers(program,sizes[i],len(q.divisors))
                    trials.append((move,remote))
                trials.sort(key=lambda t:(-t[0].gain-bias*t[1],t[0].height,t[0].plan.charge()))
                for move,remote in trials:
                    key=(i,move.plan)
                    if key not in cache:
                        cache[key]=all_outputs(solver,src,[move])[0]
                        stats.update(tested=1,remote_tested=int(remote))
                    witness=cache[key]
                    if witness is False:
                        guesses[i]=(move,remote)
                        pending.discard(i)
                        break
                    if witness is None:continue
                    if witness in common or witness in prior_witnesses:
                        raise ArithmeticError('proposal violates visible output')
                    incoming.add(witness)
                    witnesses[i].add(witness)
                    pending.add(i)
        safety.update(incoming)
        active=sorted(pending)
        details.append(dict(tasks=len(problems),witnesses=len(incoming),
                            proved=len(guesses),pending=len(active)))
    ids={id(mv):(i,flag) for i,(mv,flag) in guesses.items()}
    values=[mv for mv,flag in guesses.values()]
    stats.update(proved=len(guesses),remote_proved=sum(flag for _,flag in guesses.values()),
                 witnesses=len(safety))
    chosen=pack(values)
    # Assemble alternatives only from independently proved proposals.
    # Overlapping choices need a fresh all-output proof. Try several
    # subsets to keep a failed combination from hiding independent wins.
    candidates=[]
    seen=set()
    def attempt(group):
        if not group or len(seen)>=48:return
        key=tuple(sorted(ids[id(t)][0] for t in group))
        if key in seen:return
        seen.add(key)
        counter,z=all_outputs(solver,src,group)
        if counter is False:
            solver.out=z
            net=solver.prune()
            saving=src.score()[0]-net.score()[0]
            if saving>0 and net.score()[1]<=src.score()[1]+2:
                candidates.append((net,group))
                if not scorer:return
        if len(group)>1 and (counter is not False or len(seen)<7):
            h=len(group)//2
            attempt(group[:h]);attempt(group[h:])
    attempt(chosen)
    if scorer:
        attempt(pack([mv for mv,remote in guesses.values() if remote]))
        attempt(pack([mv for mv,remote in guesses.values() if not remote]))
        attempt(pack([mv for mv in values if mv.gain>=2]))
    output=src;selected=[]
    if candidates:
        if scorer:
            contexts=scorer.batch([src]+[x for x,_ in candidates])
            def risk(x):return x[0]*(1.+.78*max(0.,(x[1] or 0.)-1.72))
            rank=min(range(len(candidates)),key=lambda k:(risk(contexts[k+1]),candidates[k][0].score()))
            if risk(contexts[rank+1])<=risk(contexts[0])*1.005:output,selected=candidates[rank]
        else:
            output,selected=max([(src,[])]+candidates,key=lambda t:-t[0].score()[0])
    stats.update(available=len(chosen),proved_subsets=len(candidates),checks=len(seen),
                 selected=len(selected),remote_selected=sum(ids[id(t)][1] for t in selected),
                 sat=solver.hist['sat'],unknown=solver.hist['unknown'],saved=src.score()[0]-output.score()[0])
    edits=[dict(roots=t.patch.roots,divisors=t.patch.divisors,extra=t.patch.divisors[sizes[ids[id(t)][0]]:],
                gain=t.gain,delay=t.height,gates=t.plan.gates,outputs=t.plan.roots,
                retrieved=ids[id(t)][1]) for t in selected]
    return output,dict(stats,rounds=details),edits

def apply(original,model,*,kind='active',count=3,sites=80,iterations=3,beam=4,
          limit=7,seed=823,bias=0.,scorer=None):
    if not (1<=sites<=512 and 1<=iterations<=6 and 1<=count<=4
            and 1<=beam<=8 and 2<=limit<=8):raise ValueError('retrieval budget')
    if not isinstance(model,tuple) or model[0]!='contract':raise ValueError('retrieval policy')
    src=original.prune()
    view=Enumerate(src)
    g=Predicates(src.n,max_queries=8192)
    try:
        for i,(a,b) in enumerate(src.gates[src.n+1:],src.n+1):
            t=g.add(a,b)
            if t!=2*i:raise ArithmeticError('reference numbering')
            g.hash[tuple(sorted((a,b)))]=t
        return run(src,view,g,model,kind=kind,count=count,sites=sites,iterations=iterations,
                   beam=beam,limit=limit,seed=seed,bias=bias,scorer=scorer)
    finally:g.close()

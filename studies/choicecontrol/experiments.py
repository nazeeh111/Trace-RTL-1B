"""Spend a fixed number of speculative completions at selected decisions.

The writer selects a rival obligation before any speculative suffix is
built. Each temporary completion modifies exactly one action. Re-applying
all admitted changes in order requires new care masks and may produce
an implementation absent from every speculative completion.
"""
from collections import Counter
from dataclasses import dataclass
import random
from writer_tools import conventional
from contrasts import describe,prior,parent
from design import STYLES,Method,proposals
from domain import cpu,sha,raw,checked
from hand import Grammar,Costs
from hidden import hidden
from opportunity import Opportunity
from responses import current_care,advance,roots,render,LINK
from runtime import FastObserver


@dataclass(frozen=True)
class Budget:
    styles: tuple = (0,1,4)
    queries: int = 4
    strategy: str = 'impact'
    value: str = 'nodes'
    risk: float = .25
    distinct: bool = True
    seed: int = 9477


def plan_queries(obs,points,style,budget,model,salt):
    rng = random.Random(salt)
    all_ = []
    for point in points:
        step,pending,t,care,choices,prices = point
        if budget.strategy in ('learned','scrambled','joint'):
            obs.prepare(pending,t)
            rows,joint,scale = describe(obs,pending,t,care,choices,prices,style)
        else:
            scale = .9+.085*prices[0]
            joint = [0.]*len(prices)
        if budget.strategy in ('learned','scrambled'):
            checked(model is not None,'missing intervention policy')
            if isinstance(model,Opportunity):
                potential = model(rows)
                priorities = [scale*(float(a)-budget.risk*float(b)) for a,b in potential]
            else:
                corrections = model(rows)
                priorities = [prices[0]-prices[j]+scale*float(corrections[0]-corrections[j])
                              for j in range(1,len(prices))]
        else:
            checked(model is None,'unapplied policy')
            priorities = []
            for j in range(1,len(choices)):
                d = prices[0]-prices[j]
                priorities.append(dict(impact=scale+.10*d,nearest=d,
                                       joint=d+.80*(joint[j]-joint[0]),uniform=rng.random())
                                  [budget.strategy])
        for i,y in enumerate(priorities,1):
            all_.append((y,step,i,point))
    if budget.strategy=='scrambled':
        scores = [x[0] for x in all_]
        rng.shuffle(scores)
        all_ = [(s,*v[1:]) for s,v in zip(scores,all_,strict=True)]
    order = sorted(all_,key=lambda x:(-x[0],x[1],x[2]))
    chosen = []
    used = set()
    for item in order:
        if budget.distinct and item[1] in used:
            continue
        chosen.append(item)
        used.add(item[1])
        if len(chosen)==budget.queries:
            break
    return chosen,len(order)


def estimate(graph,budget,forecast):
    if forecast is not None:
        from provisional import describe as forecast_inputs
        checked(budget.value=='forecast','unapplied estimator')
        x,base,n = forecast_inputs(graph)
        return base+n*float(forecast([x])[0])
    if budget.value=='nodes':
        return graph.score()[0]
    if budget.value=='virtual':
        return conventional(graph)
    raise ValueError('missing provisional price')


def apply_edits(obs,style,suggestions,baseline):
    g = obs.g
    spec = Method()
    plan = {}
    pending = roots(g)
    counts = Counter()
    first = None
    while pending:
        t = max(pending,key=g.rank)
        care = current_care(g,plan,t)
        available = proposals(g,pending,t,care,spec)
        if len(available)>1:
            obs.prepare(pending,t)
            options = [prior(obs,pending,x,style) for x in available]
            a = available[min(range(len(available)),key=options.__getitem__)]
            counts['menus'] += 1
        else:
            a = available[0]
        offer = suggestions.get(t)
        if offer is not None:
            option = offer['action']
            if option in available and option!=a:
                if first is None:
                    # The first commit still has the exact state at which
                    # the two temporary suffixes were constructed.
                    checked(t==offer['target'] and care==offer['care'] and
                            a==offer['reference'] and len(plan)==offer['step'],'prefix change')
                    h = parent(g,t,option)
                    delta = h^parent(g,t,a)
                    first = dict(target=t,choice=option,alternative=a,care=care,
                                 different=(h!=t and bool(delta)),delta=delta,
                                 prices=[[prior(obs,pending,a,style),baseline,0.],
                                         [prior(obs,pending,option,style),offer['value'],0.]])
                a = option
                counts['changed'] += 1
                offer['applied'] = True
            else:
                counts['obsolete'] += 1
        v = parent(g,t,a)
        checked(not ((v^t)&care),'invalid recombination')
        if v!=t:
            counts.update(rewritten=a[0]!=LINK,links=a[0]==LINK,hidden=(v^t).bit_count())
        counts['borrowed'] += sum(h in pending for h in set(map(g.norm,a[1:])))
        plan[t] = a
        pending = advance(g,pending,t,a)
    counts['unreached'] += len(suggestions)-counts['changed']-counts['obsolete']
    counts['changed'] += 0
    counts['menus'] += 0
    return plan,counts,first


def experiment(n,out,model,forecast,budget):
    from counter_teacher import complete
    start = cpu()
    g = Grammar(n,out)
    obs = FastObserver(Costs(g))
    pool = {}
    total = Counter()
    hidden_set = set()
    seen = set()
    tracked = not model and not forecast
    def inspect(graph):
        key = sha(graph.binary())
        seen.add(key)
        if tracked:
            hidden_set.update(hidden(graph))
        return key
    for style_id in budget.styles:
        style = STYLES[style_id]
        checked(style.temp==style.randomize==0.,'deterministic continuation expected')
        factual,points = complete(obs,style,collect=True)
        gold = render(g,factual)
        before = estimate(gold,budget,forecast)
        ref = inspect(gold)
        salt = int(sha(raw([budget.seed,n,out,style_id]))[:16],16)
        questions,options = plan_queries(obs,points,style,budget,model,salt)
        prefix = list(factual.items())
        edits = {}
        probes = []
        this = {ref}
        for q,step,j,point in questions:
            pos,pending,t,care,acts,prices = point
            a = acts[j]
            alt = dict(prefix[:step])
            alt[t] = a
            branch,_ = complete(obs,style,alt,advance(g,pending,t,a))
            graph = render(g,branch)
            key = inspect(graph)
            this.add(key)
            cost = estimate(graph,budget,forecast)
            note = dict(priority=q,step=step,target=t,care=care,action=a,reference=acts[0],
                        aig=key,value=cost,applied=False)
            probes.append(note)
            if cost<before and (t not in edits or cost<edits[t]['value']):
                edits[t] = note
        plan,events,switch = apply_edits(obs,style,edits,before)
        final = render(g,plan)
        key = inspect(final)
        events.update(speculations=len(probes),admitted=len(edits),candidates=options,
                      recombined=key not in this,scored=options if model else 0)
        if events['changed']==0:
            checked(key==ref,'lost factual program')
        if events['changed']==1:
            checked(key in this,'wrong single substitution')
        total.update(events)
        if key not in pool:
            pool[key] = final,dict(id=style_id,aig=key,score=final.score(),virtual=conventional(final),
                                   reference=ref,base_value=before,questions=probes,
                                   trace=list(plan.items()),events=dict(events),switch=switch)
    offered = sorted(pool.values(),key=lambda x:x[1]['virtual'])[:3]
    stats = dict(cpu=cpu()-start,rounds=len(budget.styles),distinct=len(pool),
                 counts=dict(total),provisional_and_final=len(seen))
    if tracked:
        stats['available'] = sorted(hidden_set)
    return offered,stats

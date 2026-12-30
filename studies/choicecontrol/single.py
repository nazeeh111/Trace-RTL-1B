"""Preserve each exploration style and try a single learned deviation per walk."""
from collections import Counter
from domain import checked,cpu,raw,sha
from writer_tools import conventional
from contrasts import neighboring,parent,describe
from advantages import evidence
from design import walk,Method
from experiments import Budget,plan_queries
from hand import Costs,Grammar
from hidden import hidden
from runtime import FastObserver


def run(n,out,recipe,model):
    start = cpu()
    method = Method(**recipe.get('method',{}))
    control = Budget(**recipe.get('budget',{}))
    checked(control.queries==1,'one question per walk')
    grammar = Grammar(n,out)
    observer = FastObserver(Costs(grammar))
    seen = {}
    totals = Counter()
    available = set()
    for j in range(method.rounds):
        points = []
        style = None
        def collect(current,step,pending,t,care,actions,prior,factual):
            nonlocal style
            style = current
            ids = neighboring(grammar,pending,t,actions,prior)
            if ids and ids[0]==factual:
                points.append((step,pending,t,care,[actions[k] for k in ids],[prior[k] for k in ids]))
        base,old = walk(observer,None,method,j,observe=collect)
        old['virtual'] = conventional(base)
        if model is None:
            available.update(hidden(base))
        salt = int(sha(raw([control.seed,n,out,j]))[:16],16)
        choices,count = plan_queries(observer,points,style,control,model,salt)
        graph,answer = base,old
        if choices:
            value,step,index,point = choices[0]
            pos,pending,t,care,actions,prices = point
            alternative = actions[index]
            witness = None
            if model is not None and control.strategy=='learned':
                observer.prepare(pending,t)
                rows,_,scale = describe(observer,pending,t,care,actions,prices,style)
                context = (list(range(len(prices))),rows,scale,prices,0.)
                witness = evidence(context,0,index)
                fixed,_ = plan_queries(observer,points,style,Budget(queries=1),None,salt)
                _,_,rival,site = fixed[0]
                witness.update(fixed_target=site[2],fixed_action=site[4][rival])
            forced = dict(step=step,target=t,reference=actions[0],action=alternative,care=care)
            other,changed = walk(observer,None,method,j,force=forced)
            checked(changed['trace'][step]==(t,alternative),'forced deviation missing')
            if model is None:
                available.update(hidden(other))
            changed['virtual'] = conventional(other)
            def estimate(record):
                nodes = record['score'][0]
                virtual = record['virtual']
                return dict(nodes=nodes,virtual=virtual,mixed=.60*nodes+.40*virtual)[control.value]
            original,substitution = map(estimate,[old,changed])
            accepted = substitution<original
            if accepted:
                graph,answer = other,changed
                h = parent(grammar,t,alternative)
                delta = h^parent(grammar,t,actions[0])
                answer['switch'] = dict(target=t,choice=alternative,alternative=actions[0],care=care,
                                        different=h!=t and bool(delta),delta=delta,
                                        prices=[[prices[0],original,0.],[prices[index],substitution,0.]])
            answer['questions'] = [dict(forced,aig=changed['aig'],priority=value,value=substitution,
                                        applied=accepted)]
            if witness:
                answer['questions'][0]['activation'] = witness
            answer['reference'] = old['aig']
            answer['base_value'] = original
        answer['events'].update(speculations=len(choices),candidates=count,
                                scored=count if model else 0,recombined=0)
        totals.update(answer['events'])
        if answer['aig'] not in seen:
            seen[answer['aig']] = graph,answer
    ranked = sorted(seen.values(),key=lambda p:p[1]['virtual'])
    stats = dict(rounds=method.rounds,counts=dict(totals),distinct=len(seen),cpu=cpu()-start)
    if model is None:
        stats['available'] = sorted(available)
    return ranked[:3],stats

"""Construct one signed program per trajectory. No external mapper calls.

Each decision creates new truth-table demands for unresolved children.
A local neural head estimates area paid now. A second head estimates the
portion of the bill introduced by this action and all its descendants.
Both are computed before materializing the remaining program.
"""
from collections import Counter
from dataclasses import dataclass
import math
import numpy as np
import random

from writer_tools import conventional
from domain import checked, cpu, raw, sha
from hand import Grammar, Costs
from runtime import FastObserver
from hidden import hidden
from advantages import contrast,evidence
from responses import (BASE, LINK, PRICE, Observer, current_care, links, repairs, roots,
                       advance, apply, invoke, render, replay)


@dataclass(frozen=True)
class Style:
    value: str
    share: float
    temp: float
    randomize: float = 0.


STYLES = (
    Style('mixed',.30,0.),
    Style('tree',0.,0.),
    Style('tree',.60,.07),
    Style('mixed',.45,.14),
    Style('edges',0.,0.),
    Style('tree',.20,.21,.24),
    Style('mixed',0.,.15,.24),
    Style('mixed',.80,.30,.24),
    Style('arity',.30,.0),
    Style('tree',.10,.12,.35),
    Style('mixed',.50,.40,.25),
    Style('mixed',.20,.21,.35),
)


@dataclass(frozen=True)
class Method:
    rounds: int = 8
    observable: str = 'gates'   # off, links or gates
    immediate: float = 1.
    continuation: float = .52
    shuffle: bool = False
    scramble: bool = False
    usepeers: bool = True
    strength: float = 1.
    seed: int = 37765
    cone_weight: float = .72
    joint: float = 0.
    margin: float = 0.
    flexible_only: bool = False


def cost_hint(obs,pending,a,style,cone,weight):
    g = obs.g
    c = 0.
    for h in dict.fromkeys(map(g.norm,a[1:])):
        if h not in g.leaves and h not in pending:
            fee = obs.costs.value(style.value,h)
            if cone is not None and len(g.support(h))>=4:
                learned = obs.costs.value('mixed',h)*cone.cache[h]
                fee = (1.-weight)*fee+weight*learned
            c += fee/(1.+style.share*obs.availability.get(h,0))
    return c


def guide(model,method,observer,pending,t,care,actions,rng):
    if not np.any(model.norm[1,BASE:]):
        # A mask fixed at training time eliminates all error observations.
        inputs = np.zeros((len(actions),model.norm.shape[1]),np.float32)
        inputs[:,:BASE] = [observer.base(pending,t,a) for a in actions]
    else:
        inputs = np.array([observer.observation(pending,t,a,care) for a in actions],np.float32)
    if method.shuffle:
        # Preserve slot shape and the multiset of feedback values for
        # each operator. The controller uses the unbiased proof masks
        # for legality even when input observations are scrambled.
        for kind in range(5):
            ids = [i for i,a in enumerate(actions) if a[0]==kind]
            if len(ids)>1:
                perm = ids.copy()
                rng.shuffle(perm)
                inputs[ids,BASE:] = inputs[perm,BASE:]
    prices = model(inputs)
    if method.scramble:
        # Within each operator and state, keep the full multiset of
        # learned local and continuation prices and disturb only which
        # child specifications those paired estimates are attached to.
        for kind in range(5):
            ids = [i for i,a in enumerate(actions) if a[0]==kind]
            if len(ids)>1:
                perm = ids.copy()
                rng.shuffle(perm)
                prices[ids] = prices[perm]
    return prices


def proposals(g,pending,t,care,method):
    extras = links(g,t,pending,care) if method.observable!='off' else {}
    free = [a for a,w in extras.items() if not w or w[0] in pending]
    if free:
        pick = min(free,key=lambda a:(len(g.support(g.norm(a[1]))),a))
        return [pick]
    items = dict(g.options(t))
    if method.usepeers:
        items.update(g.peers(t,pending))
    if method.observable=='gates' and care!=g.m:
        items.update(repairs(g,t,pending,care))
    items.update(extras)
    return list(items)


def walk(obs,model,method,i,cone=None,observe=None,force=None):
    g = obs.g
    seed = int(sha(raw([method.seed,g.n,g.out,i]))[:16],16)
    rng = random.Random(seed)
    shuffle = random.Random(seed+4079)
    style = STYLES[i] if i<len(STYLES) else rng.choice(STYLES[2:])
    factors = [rng.uniform(1.-style.randomize,1.+style.randomize) for _ in PRICE]
    plan = {}
    pending = roots(g)
    nominal, predicted = 0.,0.
    events = Counter()
    switch = None
    while pending:
        t = max(pending,key=g.rank)
        care = current_care(g,plan,t) if method.observable!='off' or model is not None else g.m
        actions = proposals(g,pending,t,care,method)
        # The non-link actions form a contiguous prefix in this menu.
        if len(actions)==1 and actions[0][0]==LINK:
            chosen = actions[0]
            events['free'] += 1
        else:
            obs.prepare(pending,t)
            known = [a for a in actions if a[0]!=LINK]
            paired = method.joint!=0. or getattr(model,'paired',False)
            weights = None
            if model and not paired:
                weights = guide(model,method,obs,pending,t,care,known,shuffle)
                events['scored'] += len(known)
            if cone is not None:
                demanded = {h for a in actions for h in map(g.norm,a[1:])
                            if h not in pending and h not in g.leaves}
                cone.fill(obs.costs,sorted(demanded))
            def estimates(index,a):
                rest = cost_hint(obs,pending,a,style,cone,method.cone_weight)
                prior = rest if cone is None else cost_hint(obs,pending,a,style,None,0.)
                if a[0]==LINK:
                    return prior,rest,0.
                fee = PRICE[a[0]]
                hand = factors[a[0]]*fee+rest
                if weights is None:
                    return factors[a[0]]*fee+prior,hand,.84*fee
                c,q = map(float,weights[index])
                # Normalize to the physical scale used during fitting.
                now = fee*factors[a[0]]*(1.+method.immediate*(c/.84-1.))
                primary = rest+now
                tail = hand*q/.79
                mix = (1.-method.continuation)*primary+method.continuation*tail
                return factors[a[0]]*fee+prior,hand+method.strength*(mix-hand),c*fee
            cost = [estimates(j,a) for j,a in enumerate(actions)]
            context = None
            if paired:
                context = contrast(model,method,style,obs,pending,t,care,actions,cost,shuffle,events)
            noise = ([style.temp*(.75+.12*h)*math.log(-math.log(1.-rng.random()))
                      for h,_,_ in cost] if style.temp else [0.]*len(cost))
            best = min(range(len(actions)),key=lambda j:cost[j][1]+noise[j])
            original = min(range(len(actions)),key=lambda j:cost[j][0]+noise[j])
            if observe is not None:
                observe(style,len(plan),pending,t,care,actions,[x[0] for x in cost],original)
            if force is not None and len(plan)==force['step']:
                checked(t==force['target'] and care==force['care'] and
                        actions[original]==force['reference'],'state changed before intervention')
                best = actions.index(force['action'])
            chosen = actions[best]
            predicted += cost[best][2]
            events.update(changed=best!=original, menus=1, options=len(actions))
            if best!=original and force is None:
                # Retain the first intervention, preferring an actual
                # change of hidden truth if one occurs later.
                alt = actions[original]
                v = invoke(chosen,*chosen[1:]) ^ (g.m if apply(g,t,chosen) else 0)
                h0 = invoke(alt,*alt[1:]) ^ (g.m if apply(g,t,alt) else 0)
                hidden_change = v!=t and v!=h0
                if switch is None or (not switch['different'] and hidden_change):
                    switch = dict(target=t,choice=chosen,alternative=alt,care=care,
                                  different=hidden_change,delta=v^h0,
                                  prices=[[cost[j][0],cost[j][1],noise[j]]
                                          for j in (original,best)])
                    if context and model and not method.scramble:
                        switch['local'] = evidence(context,original,best)
        if chosen[0]!=LINK:
            nominal += PRICE[chosen[0]]
        h = invoke(chosen,*chosen[1:]) ^ (g.m if apply(g,t,chosen) else 0)
        if h!=t:
            checked(not ((h^t)&care),'illegal observed substitution')
            events.update(links=chosen[0]==LINK,rewritten=chosen[0]!=LINK,
                          hidden=(h^t).bit_count())
        else:
            events['use_'+g.proofs.get(chosen,'existing')] += 1
        children = set(map(g.norm,chosen[1:]))
        events['borrowed'] += sum(x in pending for x in children)
        plan[t] = chosen
        pending = advance(g,pending,t,chosen)
        if len(g.extensions)>30000:
            g.extensions.clear()
    graph = render(g,plan)
    key = sha(graph.binary())
    return graph,dict(id=i,aig=key,score=graph.score(),events=dict(events),
                      trace=list(plan.items()),charge=predicted,nominal=nominal,switch=switch)


def generate(n,out,model=None,method=Method(),cone=None):
    start = cpu()
    checked(not (method.joint and model),'fixed correction and model overlap')
    checked(not (cone and (method.joint or getattr(model,'paired',False))),'overlapping estimators')
    g = Grammar(n,out)
    obs = FastObserver(Costs(g))
    if cone is not None:
        cone.reset()
    pool = {}
    calls = Counter()
    for i in range(method.rounds):
        graph,item = walk(obs,model,method,i,cone)
        calls.update(item['events'])
        if item['aig'] not in pool:
            item['virtual'] = conventional(graph)
            pool[item['aig']] = graph,item
    summary = dict(cpu=cpu()-start,rounds=method.rounds,distinct=len(pool),
                   counts=dict(calls),grammar=dict(g.metrics),
                   valued=len(cone.cache) if cone is not None else 0)
    if model is None and cone is None:
        # Diagnostic only. Include all internal attempts made by fixed
        # writers, even candidates they would never send to verification.
        summary['available'] = sorted(set().union(*(hidden(graph) for graph,_ in pool.values())))
    return list(pool.values()),summary


def select(circuits,order='analytic',weight=.5):
    def key(i):
        h,r = circuits[i]
        virtual = r['virtual']
        return dict(analytic=virtual, charge=r['charge'], nominal=r['nominal'],
                    nodes=r['score'][0], direct=r['id'],
                    mixed=virtual*(1.-weight)+weight*r['charge'])[order]
    ids = sorted(range(len(circuits)),key=key)
    return [circuits[i] for i in ids[:3]]


def confirmed(g,out,note,exhaustive=False):
    grammar = Grammar(g.n,out)
    commands = replay(grammar,note['trace'],exhaustive)
    graph = render(grammar,commands)
    checked(g.binary()==graph.binary() and sha(graph.binary())==note['aig'],'trace audit')
    return True

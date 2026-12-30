"""Prices and exact deletion experiments at a shared decision state.

Omitting two wire computations can fail even when either omission alone
would pass. Probe candidate children individually, then test joint edits
on the same external care set. Use these observations to predict the
area difference between alternate continuations of a common prefix.
"""
from itertools import product
from math import log1p
from domain import checked
from responses import invoke, apply, PRICE, LINK

LIMIT = 3


def fee(a):
    return 0. if a[0]==LINK else PRICE[a[0]]


def fresh(g,pending,a):
    return tuple(h for h in dict.fromkeys(map(g.norm,a[1:]))
                 if h not in pending and h not in g.leaves)


def parent(g,t,a):
    return invoke(a,*a[1:]) ^ (g.m if apply(g,t,a) else 0)


def prior(obs,pending,a,style):
    rest = 0.
    for h in fresh(obs.g,pending,a):
        rest += obs.costs.value(style.value,h)/(1.+style.share*obs.availability.get(h,0))
    return fee(a)+rest


def neighboring(g,pending,t,actions,prices):
    """Bound support for the learned policy to plausible alternatives.

    Keep the least expensive, its nearest structurally distinct rival
    and a different operation or a different kind of use, if available.
    Ties retain the grammar's order. The final choice always remains
    subject to a separate full-program proof.
    """
    if len(actions)<2:
        return []
    ranked = sorted(range(len(actions)),key=prices.__getitem__)
    head = ranked[0]
    cap = prices[head]*1.43+1.25
    backup = None
    types = set()
    shapes = set()
    rivals = []
    for i in ranked:
        if prices[i]>cap:
            break
        a = actions[i]
        shape = (a[0],tuple(sorted(map(g.norm,a[1:]))))
        if shape in shapes:
            continue
        shapes.add(shape)
        kind = (a[0],parent(g,t,a)!=t,any(g.norm(h) in pending for h in a[1:]))
        if len(rivals)<2 or kind not in types:
            rivals.append(i)
            types.add(kind)
        elif len(rivals)==2 and len(shapes)==3:
            backup = i
        if len(rivals)==LIMIT:
            break
    if len(rivals)==2 and backup is not None:
        rivals.append(backup)
    return rivals if len(rivals)>=2 else []


def projected(g,t,a,care,children,fees,live):
    """A bounded joint removal experiment local to this proposed action.

    All occurrences of a new child have a single external fanout cone
    here. Flip every occurrence together, preserving signed polarity.
    Probe constants, literals and existing lower-ranked demands. A set of
    individually admissible changes is usable together only after the
    original gate is evaluated with the entire set installed.
    """
    m = g.m
    base = parent(g,t,a)
    checked(not ((base^t)&care),'illegal candidate')
    phase = m if apply(g,t,a) else 0
    slots = tuple(g.norm(x) for x in a[1:])
    def change(update):
        args = (x^h^update.get(h,h) for h,x in zip(slots,a[1:]))
        return invoke(a,*args)^phase
    total = sum(fees)
    den = max(.1,total)
    eligible = []
    contributions = []
    obs = [0.]*8
    for h,price in zip(children,fees,strict=True):
        rank = g.rank(h)
        support = rank[0]
        local = care&(base^change({h:m^h}))
        high = h&local
        low = local^high
        count = local.bit_count()
        few = min(high.bit_count(),low.bit_count())
        nearest = few
        candidates = []
        peer = False
        for q in live:
            if g.rank(q)>=rank:
                continue
            delta = ((q^h)&local).bit_count()
            nearest = min(nearest,delta,count-delta)
            if delta in (0,count):
                if q not in g.leaves:
                    peer = True
                if len(candidates)<3:
                    candidates.append(q if not delta else m^q)
        mandatory = 0
        for i in g.support(h):
            shift = 1<<i
            mandatory += bool((((high<<shift)&low)|((low<<shift)&high))&g.pins[i])
        kg = max(1,count)
        values = (count/(1<<g.n),few/kg,nearest/kg,mandatory/support,
                  int(bool(candidates)),int(peer),int(not mandatory),int(not count))
        for i,v in enumerate(values):
            obs[i] += price*v/den
        if candidates:
            eligible.append((h,candidates))
            contributions.append(price)
    individual = sum(contributions)
    joint = individual
    if len(eligible)>1:
        joint = 0.
        groups = [(None,*options) for _,options in eligible]
        for selection in product(*groups):
            saved = sum(p for p,v in zip(contributions,selection) if v is not None)
            if saved<=joint:
                continue
            changes = {h:v for (h,_),v in zip(eligible,selection) if v is not None}
            if not ((change(changes)^t)&care):
                joint = saved
                if joint==individual:
                    break
    return obs+[joint/den,(individual-joint)/den],joint


def describe(obs,pending,t,care,choices,prices,style):
    g = obs.g
    n = 1<<g.n
    live = (*g.leaves,*sorted(pending,key=g.rank))
    level = min(prices)
    scale = .9+.085*level
    rows,opportunities = [],[]
    for a,hint in zip(choices,prices,strict=True):
        new = fresh(g,pending,a)
        old = {g.norm(h) for h in a[1:] if g.norm(h) in pending}
        costs = obs.costs
        fees = [costs.value(style.value,h)/(1.+style.share*obs.availability.get(h,0))
                for h in new]
        pure = sum(costs.value(style.value,h) for h in new)
        sizes = [len(g.support(h)) for h in new]
        avail = [obs.availability.get(h,0) for h in new]
        shared = [len(pending[h]) for h in old]
        tree = sum(costs.tree(h) for h in new)
        edges = sum(costs.nonlinear(h) for h in new)
        uses = pending[t]
        flip = apply(g,t,a)
        inversion = sum(p!=flip for k,p,s in uses)
        active = [g.norm(v) for v in a[1:] if g.norm(v)!=0]
        widths = [sum(1<<j for j in g.support(v)) for v in active]
        overlap = sum((x&y).bit_count() for i,x in enumerate(widths) for y in widths[i+1:])
        pins = [v for v in a[1:] if g.norm(v) in g.leaves and g.norm(v)!=0]
        struct = [float(a[0]==k) for k in range(6)]+[
            fee(a),len(g.support(t)),int(t in g.goals),int(bool(inversion)),
            inversion/len(uses),log1p(len(uses)),len(new),len(old),len(pins),
            sum(bool(g.leaves[g.norm(h)]&1)^bool(h!=g.norm(h)) for h in pins),
            max(sizes,default=0),sum(sizes),overlap,max(avail,default=0),
            sum(avail),sum(shared),log1p(len(pending)),log1p(tree),log1p(edges),
            log1p(pure),log1p(hint),log1p(level),(hint-level)/scale,
            (tree-edges)/(pure+1.),(pure-sum(fees))/(pure+1.),style.share,
            int(style.value=='tree'),int(style.value=='edges')]
        values,joint = projected(g,t,a,care,new,fees,live)
        y = parent(g,t,a)
        annotation = [(y^t).bit_count()/n,int(y!=t),care.bit_count()/n,
                      (t&care).bit_count()/n,*values,joint/scale]
        checked(len(struct)==STRUCT and len(annotation)==ERRORS,'counterfactual features')
        rows.append(struct+annotation)
        opportunities.append(joint)
    return rows,opportunities,scale


STRUCT = 34
ERRORS = 15
WIDTH = STRUCT+ERRORS

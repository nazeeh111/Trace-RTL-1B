"""Closed-form costs and constructive action policies used as controls."""
from collections import Counter
from functools import lru_cache
from math import log
from random import Random
from rewrite import Grammar, PRICE, AND, XOR, MUX, DAVIO, RISE
from domain import checked


class Costs:
    def __init__(self,g):
        self.g = g
        self.table = {}
        self.rough = {}
        self.branch = {}

    def nonlinear(self,v):
        # Growth with arity, minority mass and edge density. A conjunction
        # has little residual work. In parity-like tables many edges flip.
        if v in self.rough:
            return self.rough[v]
        g = self.g
        cols = g.support(v)
        k = len(cols)
        rows = 1 << g.n
        if k <= 1:
            fee = 0.
        elif k == 2:
            fee = PRICE[XOR] if 2*v.bit_count()==rows else PRICE[AND]
        else:
            rare = min(v.bit_count(),(g.m^v).bit_count())/rows
            edges = sum(((v^(v<<(1<<i)))&g.pins[i]).bit_count() for i in cols)
            spread = (edges/rows)*4/k
            fee = .76*(k-1) + (.41*(1<<k)-.55*k)*min(1.,(2*rare*spread)**.6)
        self.rough[v] = fee
        return fee

    def tree(self,v):
        """Minimum additive Shannon tree price with cheap complementary cases."""
        if v in self.table:
            return self.table[v]
        g = self.g
        if v in g.leaves:
            return 0.
        best = float('inf')
        for i in g.support(v):
            a,b = map(g.norm,g.cof(v,i))
            if a==b:
                cost = PRICE[XOR] + self.tree(a)
            elif a==0 or b==0:
                cost = PRICE[AND] + self.tree(a|b)
            else:
                cost = PRICE[MUX] + self.tree(a) + self.tree(b)
            if cost < best:
                best = cost
        self.table[v] = best
        return best

    def value(self,name,v):
        if name=='tree':
            return self.tree(v)
        if name=='mixed':
            return .5*(self.tree(v)+self.nonlinear(v))
        if name=='arity':
            return (2**(len(self.g.support(v))-1)-1)**.91
        if name=='edges':
            return self.nonlinear(v)
        raise KeyError(name)

    def shared(self,t):
        # Prospective fanouts without assuming that every alternative is
        # simultaneously available. Each demand contributes at most once.
        if t not in self.branch:
            self.branch[t] = set(w for children in self.g.options(t).values() for w in children)
        return self.branch[t]


def draw(costs, policy='mixed', seed=0, temperature=0., share=0., fees=PRICE,
         peers=True, overrides=None):
    """Write a program in decreasing rank, charging active obligations once."""
    g = costs.g
    rng = Random(seed)
    plan = {}
    open_ = set(g.goals)
    hints = Counter()
    if share:
        for y in open_:
            hints.update(costs.shared(y))
    while open_:
        t = max(open_,key=g.rank)
        open_.remove(t)
        options = g.options(t)
        if peers:
            options = options | g.peers(t,open_)
        if share:
            hints.subtract(costs.shared(t))
        price = {}
        def fee(w):
            if w in open_:
                return 0.
            if w not in price:
                c = costs.value(policy,w)
                price[w] = c/(1.+share*max(0,hints[w]))
            return price[w]
        def score(pair):
            action, goals = pair
            amount = fees[action[0]] + sum(map(fee,goals))
            if temperature:
                amount += temperature * (.75+.12*amount) * log(-log(1.-rng.random()))
            return amount
        a,kids = min(options.items(),key=score)
        if overrides and t in overrides:
            a = overrides[t]
            kids = options[a]
        if share:
            for h in kids:
                if h not in open_:
                    hints.update(costs.shared(h))
        open_.update(kids)
        plan[t] = a
    return plan


def population(g, count, seed):
    """A fit-only population. No mapper feedback or validation peeking."""
    costs = Costs(g)
    choices = [('arity',0.,0.),('edges',0.,0.),('tree',0.,0.),('mixed',0.,.5),
               ('edges',0.,.35),('tree',.11,.65),('mixed',.23,.9),('mixed',.07,.3),
               ('tree',.38,0.),('mixed',.22,0.),('arity',.45,.3),('edges',.8,0.)]
    rng = Random(seed)
    known = set()
    for i in range(count+16):
        policy,temp,share = choices[i] if i<len(choices) else rng.choice(choices[5:])
        fees = PRICE if i<6 else tuple(v*rng.uniform(.64,1.4) for v in PRICE)
        plan = draw(costs, policy, rng.getrandbits(63),temp,share,fees,peers=i%8!=4)
        graph, trace = g.emit(plan)
        b = graph.binary()
        if b in known:
            continue
        known.add(b)
        yield graph,dict(plan=sorted(trace.items()),variant=i)
        if len(known)>=count:
            return

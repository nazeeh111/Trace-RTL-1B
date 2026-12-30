"""Signed multi-output programs with partial truth-table corrections.

For a demanded function t, materialize a proposal a as one, two or three
gates over lower-rank demands. A correction after a provisional wire b
only needs to be specified on rows where a bypass can change t. Project a
partial specification by deleting coordinates while its zero and one
witnesses remain separated. Recheck every production on the full cube.
"""
from collections import Counter, defaultdict
from itertools import combinations
from domain import Graph, checked, axes, evaluate, extend

AND, XOR, MUX, DAVIO, RISE = range(5)
NAMES = ('and','xor','mux','davio','rise')
# Hand price in units of a unit load two-input gate. Fused cases
# distinguish the cost of a selector and a single polarity correction.
PRICE = (1.0,1.85,2.2,2.85,1.56)


def result(a):
    op,u,v,s = a
    if op == AND:
        return u & v
    if op == XOR:
        return u ^ v
    if op == MUX:
        return (u & ~s) | (v & s)
    if op == DAVIO:
        return u ^ (s & v)
    if op == RISE:
        return u | (s & v)
    raise KeyError(op)


def build(g, op, u, v, s):
    if op == AND:
        return g.AND(u,v)
    if op == XOR:
        return g.XOR(u,v)
    if op == MUX:
        return g.MUX(s,u,v)
    if op == DAVIO:
        return g.XOR(u,g.AND(s,v))
    if op == RISE:
        return g.OR(u,g.AND(s,v))
    raise KeyError(op)


class Grammar:
    def __init__(self, n, out, partial=True):
        self.n = n
        self.out = tuple(out)
        self.m, self.pins = axes(n)
        self.leaves = {self.norm(v):2*i+int(v!=self.norm(v))
                       for i,v in enumerate([0,*self.pins])}
        self.goals = tuple(dict.fromkeys(self.norm(y) for y in self.out
                                         if self.norm(y) not in self.leaves))
        self.partial = partial
        self.data = {}
        self.extensions = {}
        self.menus = {}
        self.arity = {}
        self.metrics = Counter()
        self.siblings = {}
        self.proofs = {}

    def norm(self,v):
        w = self.m ^ v
        return v if v < w else w

    def support(self,t):
        if t not in self.data:
            self.data[t] = tuple(i for i,p in enumerate(self.pins)
                                 if (t^(t<<(1<<i)))&p)
        return self.data[t]

    def rank(self,t):
        return (len(self.support(t)), t)

    def cof(self,t,i):
        return (extend(t,i,self.m,self.pins[i]), extend(t,i,self.m,self.pins[i],True))

    def project(self,ones,zeros,cols):
        """A bounded search through exact coordinate projections.

        A row with conflicting target values after deletion is a witness
        that this particular coordinate must remain in any further
        projection. Expanding don't-cares uses both forced sets.
        """
        if not ones or not zeros:
            return (0 if not ones else self.m,)
        key = ones,zeros,cols
        if key in self.extensions:
            return self.extensions[key]
        checked(not (ones&zeros), 'conflicting correction')
        m = self.m
        seen = set()
        terms = set()
        def visit(p,z,start):
            if (p,z,start) in seen:
                return
            seen.add((p,z,start))
            changed = False
            for k in range(start,len(cols)):
                i = cols[k]
                pin = self.pins[i]
                skip = 1 << i
                # Pull each forced row into the other half of its edge.
                if ((p&(z<<skip)) | (z&(p<<skip))) & pin:
                    continue
                x = (p | (p << skip)) & pin
                y = (z | (z << skip)) & pin
                p1 = x | (x >> skip)
                z1 = y | (y >> skip)
                if p1 == p and z1 == z:
                    continue
                changed = True
                visit(p1,z1,k+1)
                if len(seen) > 48:
                    break
            if not changed:
                terms.add(p)
                terms.add(m^z)
        visit(ones,zeros,0)
        chosen = sorted(terms,key=lambda v:(len(self.support(v)),v))[:8]
        checked(all(not (ones&~h) and not (zeros&h) for h in chosen),'illegal projection')
        self.extensions[key] = tuple(chosen)
        return self.extensions[key]

    def options(self,t):
        """Unconditional choices. Every dependency has lower support."""
        if t in self.menus:
            return self.menus[t]
        cols = self.support(t)
        k = len(cols)
        m = self.m
        items = {}
        def add(op,u,v,s=0,origin='basic'):
            if op == XOR:
                u,v = self.norm(u),self.norm(v)
            if op <= XOR and v < u:
                u,v = v,u
            a = op,u,v,s
            if a in items:
                return
            checked(self.norm(result(a))==t,'invalid production')
            children = tuple(dict.fromkeys(h for h in map(self.norm,(u,v,s))
                                            if h not in self.leaves))
            if any(len(self.support(w))>=k for w in children):
                return
            items[a] = children
            self.proofs[a] = origin
        def split(a,b,s,origin):
            if a==b:
                return
            if a==0:
                add(AND,s,b,origin=origin)
            elif b==0:
                add(AND,s^m,a,origin=origin)
            elif a==m:
                add(AND,s,b^m,origin=origin)
            elif b==m:
                add(AND,s^m,a^m,origin=origin)
            elif a^b==m:
                add(XOR,a,s,origin=origin)
            else:
                add(MUX,a,b,s,origin)
        cofs = []
        for i in cols:
            a,b = self.cof(t,i)
            s = self.pins[i]
            split(a,b,s,'shannon')
            cofs.append((i,a,b,s))
            if a in (0,m) or b in (0,m) or a^b==m:
                continue
            e = a^b
            for u,w in [(a,s),(b,s^m)]:
                # u is a provisional cofactor. The failed rows of this
                # substitution are exactly w & e.
                if len(self.support(e)) < k-1:
                    add(XOR,u,w&e,origin='difference')
                else:
                    add(DAVIO,u,e,w,'difference')
            if not self.partial:
                continue
            if not (a&~b) or not (b&~a):
                if b&~a == 0:
                    a,b,s = b,a,m^s
                # For a <= b, f=a|(s&h). Omitting the correction
                # fails exactly on s & (a^b). Rows with a=1 are free.
                rest = tuple(j for j in cols if j!=i)
                for u,v,p in [(a,b,s),(m^b,m^a,m^s)]:
                    for h in self.project(e,m^v,rest):
                        if h==m:
                            add(AND,m^u,m^p,origin='correction')
                        elif h:
                            add(RISE,u,h,p,'correction')
            # General AND and OR decomposition. The existential
            # projection covers t. Repair both positive and negative
            # excursions using all valid smaller supports.
            for hit,g in [(t,a|b),(m^t,m^(a&b))]:
                if g==m:
                    continue
                forced = g^hit
                for h in self.project(hit,forced,cols):
                    if h not in (0,m):
                        add(AND,g,h,origin='restriction')

        # Factor a nonlinear selector shared by multiple partial tables.
        if k>=3 and self.partial:
            for (i,a,b,s),(j,_,_,p) in combinations(cofs,2):
                rows = (*self.cof(a,j),*self.cof(b,j))
                if len(set(rows))!=2:
                    continue
                lo = rows[0]
                hi = next(x for x in rows if x!=lo)
                pivots = (p&~s,s&~p,s&p)
                gate = 0
                for u,q in zip(rows[1:],pivots,strict=True):
                    if u==hi:
                        gate |= q
                split(lo,hi,gate,'selector')
        checked(bool(items),'no constructive decomposition')
        self.menus[t] = items
        self.metrics.update(functions=1,actions=len(items))
        return items

    def peers(self,t,others):
        """Using another outstanding output as the predictor costs no new wire.

        Only lower-ranked or equal-size lower-numbered targets may be
        borrowed. An unrelated sibling can permit information about a pin
        outside the original support. Price and check those pins too.
        """
        if not self.partial:
            return {}
        out = {}
        m = self.m
        rank = self.rank(t)
        for u in others:
            if u==t or self.rank(u)>=rank or u in self.leaves:
                continue
            key = t,u
            if key not in self.siblings:
                r = {}
                def add(op,a,h):
                    if h in (0,m) or self.rank(self.norm(h))>=rank:
                        return
                    if op==XOR:
                        a,h = self.norm(a),self.norm(h)
                    action = op,min(a,h),max(a,h),0
                    checked(self.norm(result(action))==t,'invalid sibling')
                    r[action] = tuple(x for x in dict.fromkeys((u,self.norm(h))) if x not in self.leaves)
                    self.proofs[action] = 'sibling'
                e = t ^ u
                if len(self.support(e)) < rank[0]:
                    add(XOR,u,e)
                for hit,g in [(t,u),(t,m^u),(m^t,u),(m^t,m^u)]:
                    if hit&~g:
                        continue
                    cols = tuple(sorted(set(self.support(t))|set(self.support(u))))
                    for h in self.project(hit,g^hit,cols):
                        add(AND,g,h)
                self.siblings[key] = r
            out.update(self.siblings[key])
        return out

    def emit(self,plan):
        g = Graph(self.n)
        terms = dict(self.leaves)
        active = set()
        trace = {}
        def take(w):
            h = self.norm(w)
            if h not in terms:
                checked(h not in active,'cyclic program')
                active.add(h)
                op = plan[h]
                r = result(op)
                checked(self.norm(r)==h,'production mismatch')
                u,v,s = map(take,op[1:])
                terms[h] = build(g,op[0],u,v,s) ^ (r!=h)
                active.remove(h)
                trace[h] = op
            return terms[h]^(h!=w)
        g.out = list(map(take,self.out))
        g = g.prune()
        checked(evaluate(g)==self.out,'exhaustive output check')
        return g,trace

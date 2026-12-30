"""Dynamic substitution and measurements of exact failing inputs.

A state is a partial logic network with all missing wires temporarily
standing for their exact specifications. Two complete evaluations with
one such wire forced give its external care set. After a substitution
the next state recomputes this proof, including reconvergent fanout.
"""
import math
from domain import Graph, checked, evaluate
from rewrite import AND, XOR, MUX, DAVIO, RISE, result, build, PRICE

LINK, PORT = 5, 6


def invoke(a,u,v,s):
    return u if a[0]==LINK else result((a[0],u,v,s))


def apply(g,t,a):
    """Return complement flag at the consumer boundary."""
    if a[0]==LINK:
        return 0
    v = result(a)
    if g.norm(v)==t:
        return int(v!=t)
    # For a local gate on a restricted care set, slot three is
    # otherwise unused and records the required output polarity.
    checked(a[0] in (AND,XOR) and a[3] in (0,g.m), 'incorrect literal')
    return int(a[3]!=0)


def execute(g,plan,forced=None):
    """Evaluate the partial program in reverse demand order."""
    m = g.m
    regs = {} if forced is None else dict(forced)
    def wire(x):
        k = g.norm(x)
        return regs.get(k,k) ^ (m if k!=x else 0)
    for t,a in reversed(plan.items()):
        regs[t] = invoke(a,*map(wire,a[1:])) ^ (m if apply(g,t,a) else 0)
    return tuple(map(wire,g.out))


def external(g,plan,t):
    # Witness masks for this state, with the current unresolved goals
    # interpreted as exact functions. Union over all output positions.
    if t in g.goals:
        return g.m
    if not plan:
        return 0
    m = g.m
    failed = 0
    for p in (0,m):
        vals = execute(g,plan,{t:p})
        for u,y in zip(vals,g.out,strict=True):
            delta = u ^ y
            checked(not (delta&~(t^p)),'current program invalid')
            failed |= delta
    return failed


def render(g,plan):
    """Construct an independent hashed AIG including all signed links."""
    graph = Graph(g.n)
    regs = dict(g.leaves)
    active = set()
    def wire(x):
        k = g.norm(x)
        if k not in regs:
            checked(k not in active,'recursive substitution')
            active.add(k)
            a = plan[k]
            u,v,s = map(wire,a[1:])
            regs[k] = u if a[0]==LINK else build(graph,a[0],u,v,s)^apply(g,k,a)
            active.remove(k)
        return regs[k]^int(k!=x)
    graph.out = list(map(wire,g.out))
    final = graph.prune()
    checked(evaluate(final)==g.out,'failed whole-graph truth check')
    return final


def links(g,t,pending,care):
    """Replace an unobserved part by an active or newly completed wire."""
    if care==g.m:
        return {}
    ones,zeros = t&care, (~t)&care
    rank = g.rank(t)
    out = {}
    def insert(h):
        if ones&~h or zeros&h:
            return
        v = g.norm(h)
        if g.rank(v)>=rank:
            return
        out[LINK,h,0,0] = () if v in g.leaves else (v,)
    for u in (*g.leaves,*pending):
        insert(u)
        insert(g.m^u)
    # Existentially remove unrelated axes. Their forced sets remain
    # disjoint since the original t is itself a legal completion.
    cols = g.support(t)
    p,z = ones,zeros
    for j,pin in enumerate(g.pins):
        if j in cols:
            continue
        skip = 1<<j
        p1,z1 = (p|(p<<skip))&pin,(z|(z<<skip))&pin
        p,z = p1|(p1>>skip),z1|(z1>>skip)
    for h in g.project(p,z,cols):
        insert(h)
    return out


def roots(g):
    pending = {}
    for y in g.out:
        h = g.norm(y)
        if h not in g.leaves:
            pending[h] = pending.get(h,())+((PORT,int(h!=y),0),)
    return pending


def advance(g,pending,t,a):
    fresh = pending.copy()
    del fresh[t]
    for slot,x in enumerate(a[1:]):
        h = g.norm(x)
        if h in g.leaves:
            continue
        checked(g.rank(h)<g.rank(t),'nondecreasing demand')
        fresh[h] = fresh.get(h,())+((a[0],int(x!=h),slot),)
    return fresh


def replay(g,trace,check_every=False):
    pending = roots(g)
    plan = {}
    source = {t:tuple(a) for t,a in trace}
    checked(len(source)==len(trace),'duplicate command')
    while pending:
        t = max(pending,key=g.rank)
        a = source[t]
        phase = apply(g,t,a)
        produced = invoke(a,*a[1:]) ^ (g.m if phase else 0)
        if produced!=t:
            care = external(g,plan,t)
            checked(not ((produced^t)&care),'observable substitution')
        pending = advance(g,pending,t,a)
        plan[t] = a
        if check_every:
            checked(execute(g,plan)==g.out,'incorrect partial state')
    checked(len(plan)==len(source),'unreachable command')
    return plan


def influence(m,a):
    """Rows on which flipping one slot changes the proposed result."""
    op,u,v,s = a
    if op==AND:
        return v,u,0
    if op==XOR:
        return m,m,0
    if op==MUX:
        return m^s,s,u^v
    if op==DAVIO:
        return m,s,v
    if op==RISE:
        return m^(v&s),s&~u,v&~u
    raise ValueError('missing slot rule')


# Physical and structural features are available independently of any
# forced-value experiment. A separate block captures all measured errors.
BASE = 5+7+6+3*11+4
FAIL = 4*11
SIZE = BASE+FAIL


class Observer:
    def __init__(self,costs):
        self.costs = costs
        self.g = g = costs.g
        self.rows = 1 << g.n
        self.inv = 1./self.rows
        self.errors = {}
        self.features = {}
        self.availability = {}

    def prepare(self,pending,t):
        self.availability = {}
        for q in pending:
            if q==t:
                continue
            for h in self.costs.shared(q):
                self.availability[h] = self.availability.get(h,0)+1

    def prior(self,pending,a):
        g = self.g
        value = PRICE[a[0]] if a[0]!=LINK else 0.
        for h in dict.fromkeys(map(g.norm,a[1:])):
            if h in pending or h in g.leaves:
                continue
            value += self.costs.value('mixed',h)/(1.+.30*self.availability.get(h,0))
        return value

    def structural(self,h):
        if h not in self.features:
            g = self.g
            self.features[h] = (int(h in g.leaves), int(h in g.goals),
                                len(g.support(h))/7.,math.log1p(self.costs.tree(h))*.25)
        return self.features[h]

    def base(self,pending,t,a):
        g = self.g
        op = a[0]
        uses = pending[t]
        invert = apply(g,t,a)
        same = sum(phase==invert for kind,phase,slot in uses)
        row = [int(op==i) for i in range(5)]
        row.extend([PRICE[op]*.4, len(g.support(t))/7., int(t in g.goals),
                    math.log1p(len(uses))*.5, int(not same), int(same==len(uses)),
                    same/len(uses)])
        row.extend(sum(kind==i for kind,p,s in uses)/len(uses) for i in [*range(5),PORT])
        known = 0
        widths = []
        for j,x in enumerate(a[1:]):
            if j==2 and op<=XOR:
                row.extend([0]*11)
                continue
            h = g.norm(x)
            support = g.support(h)
            widths.append(len(support))
            act = pending.get(h,())
            prior = sum(phase==int(h!=x) for kind,phase,slot in act)
            known += int(bool(act) or h in g.leaves)
            pin = g.leaves.get(h,0)
            row.extend(self.structural(h))
            row.extend([math.log1p(self.costs.nonlinear(h))*.25,
                        math.log1p(self.availability.get(h,0))*.5])
            row.extend((int(h!=x), int(bool(act)), math.log1p(len(act))*.5,
                        int(bool(prior)), int(bool(pin) and (pin^int(h!=x))&1)))
        u,v = (g.norm(x) for x in a[1:3])
        overlap = len(set(g.support(u))&set(g.support(v)))
        row.extend((known/3., min(widths)/7.,max(widths)/7.,overlap/7.))
        checked(len(row)==BASE,'physical feature count')
        return row

    def failed(self,v,c,pending,source):
        """Exact responses to forcing a literal or substituting a pin."""
        if not c:
            return (0.,)*11
        g = self.g
        h = g.norm(v)
        key = h,c
        if key not in self.errors:
            p = c&h
            z = c^p
            count = c.bit_count()
            few = min(p.bit_count(),z.bit_count())
            nearest = few
            conflicts = []
            for j,pin in enumerate(g.pins):
                diff = ((h^pin)&c).bit_count()
                nearest = min(nearest,diff,count-diff)
                step = 1<<j
                edges = (((p<<step)&z)|((z<<step)&p))&pin
                if edges:
                    conflicts.append(edges.bit_count())
            self.errors[key] = (count, few, (count*self.inv, few*self.inv, few/count,
                nearest/count, int(not nearest), len(conflicts)/7.,
                min(conflicts,default=0)/count,max(conflicts,default=0)/count,
                sum(conflicts)/(count*g.n)))
        count,few,desc = self.errors[key]
        left = few
        for q in pending:
            if q in (h,source):
                continue
            d = ((q^h)&c).bit_count()
            left = min(left,d,count-d)
            if not left:
                break
        return (*desc,left/count,int(not left))

    def observation(self,pending,t,a,care):
        row = self.base(pending,t,a)
        row.extend(self.failed(t,care,pending,t))
        for v,c in zip(a[1:],influence(self.g.m,a),strict=True):
            row.extend(self.failed(v,c&care,pending,t))
        checked(len(row)==SIZE,'observation size')
        return row

    def trace(self,plan):
        g = self.g
        pending = roots(g)
        prefix = {}
        rows = []
        for t,a in plan.items():
            checked(max(pending,key=g.rank)==t,'order')
            if a[0]!=LINK:
                self.prepare(pending,t)
                care = external(g,prefix,t)
                rows.append(self.observation(pending,t,a,care))
            prefix[t] = a
            pending = advance(g,pending,t,a)
        checked(not pending,'missing productions')
        return rows


def repairs(g,t,pending,care,limit=16):
    """Construct context-specific corrections. One wire may use a pin or
    another open demand as a predictor, even when its full truth would
    conflict with t. Return a finite menu of freshly created obligations.
    """
    if not care or care==g.m:
        return {}
    m = g.m
    rank = g.rank(t)
    active = {h for h in pending if g.rank(h)<rank}
    choices = {}

    def add(op,q,h,neg):
        if h in (0,m):
            return
        u,v = g.norm(q),g.norm(h)
        if u==v or g.rank(v)>=rank:
            return
        candidate = (op,min(q,h),max(q,h),m if neg else 0)
        built = result(candidate) ^ candidate[3]
        if built==t:
            return
        checked(not ((built^t)&care),'incorrect repair')
        children = tuple(x for x in (u,v) if x not in g.leaves)
        choices[candidate] = children

    visible = (*g.pins,*sorted(active))
    for q in visible:
        # For t = q XOR h all disagreements are forced. If the gate
        # is an intersection, only rows passing q constrain h.
        on, off = (t^q)&care, (m^t^q)&care
        specs = [(XOR,q,on,off,False)]
        for inv in (False,True):
            yes = (m^t if inv else t)&care
            no = care^yes
            for p in (q,m^q):
                if not (yes&~p):
                    specs.append((AND,p,yes,no&p,inv))
        for op,p,x,z,neg in specs:
            if not x or not z:
                continue
            # Mandatory pins have an explicit pair of disagreeing rows.
            must = sum(bool((((x<<(1<<i))&z)|((z<<(1<<i))&x))&pin)
                       for i,pin in enumerate(g.pins))
            if must>rank[0]:
                continue
            for h in g.project(x,z,tuple(range(g.n)))[:3]:
                add(op,p,h,neg)
            # No search is necessary if a live sibling already covers it.
            for h in active:
                if not ((x&~h)|(z&h)):
                    add(op,p,h,neg)
                if not ((x&h)|(z&~h)):
                    add(op,p,m^h,neg)

    def price(a):
        fresh = [w for w in choices[a] if w not in pending]
        return (sum(len(g.support(w))**2 for w in fresh)+PRICE[a[0]],a)
    return {k:choices[k] for k in sorted(choices,key=price)[:limit]}


def batch_care(g,plan):
    """Bit-sliced replay of all forced wire experiments in exact programs.

    In the copy for wire t, flip t for every input row. The resulting
    differences are precisely the union of force-0 and force-1 failures.
    Unresolved wires in a partial state already equal their specifications.
    Later exact expansions of those specifications cannot change the
    experiment because edges strictly decrease rank. This shortcut is
    disabled once a state-specific correction enters the program.
    """
    count = len(plan)
    if not count:
        return {}
    step = 1 << g.n
    mask = (1 << (count*step))-1
    repeat = mask//g.m
    regs = {v:v*repeat for v in g.leaves}
    def read(x):
        h = g.norm(x)
        return regs[h] ^ (mask if h!=x else 0)
    ids = {v:i for i,v in enumerate(plan)}
    for t,a in reversed(plan.items()):
        checked(a[0]!=LINK and g.norm(result(a))==t,'inexact program')
        u = invoke(a,*map(read,a[1:])) ^ (mask if apply(g,t,a) else 0)
        regs[t] = u ^ (g.m << (ids[t]*step))
    mismatch = 0
    for y in g.out:
        mismatch |= read(y) ^ (y*repeat)
    return {h:(mismatch>>(i*step))&g.m for h,i in ids.items()}


def current_care(g,plan,t):
    if t in g.goals:
        return g.m
    failure = 0
    for x,y in zip(execute(g,plan,{t:g.m^t}),g.out,strict=True):
        failure |= x^y
    return failure

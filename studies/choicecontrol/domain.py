"""MIT synthetic control tables. Only the truth table reaches the synthesizer.

Bit i of a column is the response at unsigned input i. Width, polarity,
pin and output order, and parameters vary within a family after the
partition is assigned. No external circuits or weights.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import random
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for sub in ('agent','relation'):
    sys.path.append(str(REPO/'forge'/sub))
from graph import Graph
from specification import axes


def checked(test, message):
    if not test:
        raise ValueError(message)


def raw(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(b):
    return sha256(b).hexdigest()


def cpu():
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + kids.ru_utime + kids.ru_stime


def evaluate(g):
    mask, axes_ = axes(g.n)
    cache = [0, *axes_]
    def read(w):
        return cache[w//2] ^ (mask if (w&1) else 0)
    for a,b in g.gates[g.n+1:]:
        cache.append(read(a) & read(b))
    return tuple(map(read,g.out))


def extend(t, j, m, pin, high=False):
    stride = 1 << j
    low = (t >> stride if high else t) & (m ^ pin)
    return low | (low << stride)


def shannon(n, out, order=None):
    """Complement-edge LUT expansion. A fixed pin order is the reference."""
    m, pins = axes(n)
    order = tuple(range(n)) if order is None else tuple(order)
    g = Graph(n)
    leaves = {0:0, **{p:2*i+2 for i,p in enumerate(pins)}}
    @lru_cache(None)
    def make(v):
        if v in leaves:
            return leaves[v]
        if m ^ v in leaves:
            return leaves[m ^ v] ^ 1
        if v > m ^ v:
            return make(m ^ v)^1
        for j in order:
            a = extend(v, j, m, pins[j])
            if a != v:
                b = extend(v, j, m, pins[j], True)
                return g.MUX(2*j+2, make(a), make(b))
        raise ValueError('incomplete order')
    g.out = list(map(make,out))
    return g.prune()


# Assign families before generating any variants.
PROTOCOL = 'cc-mask-03'
PARTS = {
    'fit': ('regions','arbitration','folds','distance','alarms',
            'sequences','routes','reservoir','samples','classify'),
    'dev': ('interrupts','sensors','population'),
    'test': ('readiness','serial','segments','buckets','priority_grid',
             'precision','matching','tokens'),
}
LICENSE = 'MIT'
COUNT = {'fit':96, 'dev':20, 'test':24}


def settings(family, i):
    r = random.Random(f'{PROTOCOL}/{family}/{i}')
    n = 5 + r.randrange(3)
    order = r.sample(range(n), n)
    invert = r.randrange(1 << n)
    xs = [sum((((i >> j) & 1) << k) for k,j in enumerate(order)) ^ invert
          for i in range(1 << n)]
    return r, n, xs


def bits(value, k):
    return tuple((value >> i) & 1 for i in range(k))


def tape(family, n, r):
    """Return a complete scalar control function. Independent PRNG per origin."""
    domain = 1 << n
    k = r.randint(4,7)
    flag = lambda: r.randrange(2)
    def key():
        m = sum(1 << j for j in r.sample(range(n), r.randint(1, n-1)))
        return m, r.randrange(domain) & m
    def matches(x, q):
        return (x & q[0]) == q[1]
    def integers(z):
        return [r.getrandbits(k) for _ in range(z)]

    if family == 'regions':
        # Overlapping authorizations with higher priority vetoes.
        rows = [(key(), *integers(2)) for _ in range(r.randint(5,11))]
        def regions(x):
            w = 0
            for q,on,off in rows:
                if matches(x,q):
                    w = (w|on) & ~off
            return bits(w,k)
        return regions
    if family == 'arbitration':
        # Two arbiter orders, grant encodings and busy flags.
        seq = [r.sample(range(n-1),n-1) for _ in range(2)]
        tag = integers(n)
        def grants(x):
            active = [j for j in seq[x&1] if (x>>(j+1)) & 1]
            return bits(tag[active[0] if active else -1],k) + (len(active)>1,)
        return grants
    if family == 'folds':
        # Piecewise quantizer. Boundary positions and increments vary.
        borders = sorted(r.sample(range(1,domain),r.randint(4,10)))
        inc = [r.randrange(1,8) for _ in borders]
        bias = r.randrange(1 << k)
        return lambda x: bits(bias + sum(j for h,j in zip(borders,inc) if x >= h), k)
    if family == 'distance':
        centers = r.sample(range(domain), r.randint(3,7))
        tags = integers(len(centers))
        def closest(x):
            d, i = min(((x^y).bit_count(), i) for i,y in enumerate(centers))
            return bits(tags[i], k) + (d == 1, d > 2)
        return closest
    if family == 'alarms':
        # Alarm panel with shared threshold subchannels.
        groups = [r.sample(range(n), r.randint(2,4)) for _ in range(7)]
        edges = [r.randint(1,len(y)) for y in groups]
        pair = [r.sample(range(7),2) for _ in range(k)]
        flips = r.getrandbits(k)
        def alarms(x):
            q = [sum((x>>j)&1 for j in y)>=h for y,h in zip(groups,edges)]
            return [q[a] and (q[b]^p) for (a,b),p in zip(pair,bits(flips,k))]
        return alarms
    if family == 'sequences':
        # State, two events. Conditional transitions with illegal codes.
        states = 1 << (n-2)
        edges = [[r.randrange(states) if flag() else s for _ in range(4)] for s in range(states)]
        enables = integers(states)
        def transition(x):
            y = edges[x>>2][x&3]
            return bits(y, n-2) + bits(enables[y],2) + (y != (x>>2),)
        return transition
    if family == 'routes':
        data = n - 2
        wires = [[(r.randrange(data),flag()) for _ in range(k)] for _ in range(4)]
        return lambda x: [(x>>(j+2)&1)^s for j,s in wires[x&3]]
    if family == 'reservoir':
        bound = r.randrange(domain//8,domain//4)
        delta = r.sample(range(-8,9),4)
        def counters(x):
            z = (x >> 2) + delta[x&3]
            return bits(max(0,min(z,bound)), n-2) + (z<0,z>bound,z==bound)
        return counters
    if family == 'samples':
        rates = [r.uniform(.08,.92) for _ in range(k)]
        values = [tuple(int(r.random()<p) for p in rates) for _ in range(domain)]
        return values.__getitem__
    if family == 'classify':
        tests = [key() for _ in range(10)]
        words = integers(11)
        return lambda x: bits(words[next((j for j,q in enumerate(tests)
                                          if matches(x,q)),-1)],k)
    if family == 'interrupts':
        vec = integers(n-2)
        deny = [flag() for _ in vec]
        def dispatch(x):
            q = [i for i,v in enumerate(deny)
                 if (x>>(i+2))&1 and not ((x&1) and v)]
            if x&2:
                q.reverse()
            return bits(vec[q[0]] if q else 0,k) + (len(q)>1,)
        return dispatch
    if family == 'sensors':
        zero, gain, top = r.randrange(4), r.randrange(2,8), (1<<k)-1
        drift = r.randrange(1<<k)
        def sensor(x):
            v = gain * max(x-zero,0)**2 // domain + drift
            return bits(min(top,v),k) + (v>=top,)
        return sensor
    if family == 'population':
        words = integers(2*n+1)
        weights = [r.choice([1,2]) for _ in range(n)]
        return lambda x: bits(words[sum(a*b for a,b in zip(bits(x,n),weights))],k)

    if family == 'readiness':
        # Alternating producer/consumer handshakes with credits.
        masks = r.sample(range(1,1<<(n-2)), 5)
        wait = r.getrandbits(len(masks))
        def ready(x):
            out = []
            busy = (x&3) == 3
            for i,m in enumerate(masks):
                req = bool((x>>2)&m)
                hold = (wait>>i)&1 and (x&2)
                take = req and not busy and not hold
                out.append(take)
                busy = bool(take or (busy and (x&1)))
            return out + [busy]
        return ready
    if family == 'serial':
        # Prefix monitor with feedback. Emit hit, progress and actions.
        width = n-1
        pattern = bits(r.randrange(1<<width),width)
        action = integers(width+1)
        def serial(x):
            q = bits(x,width)
            hit = [0]+[i for i in range(1,width+1) if q[-i:] == pattern[:i]]
            pos = max(hit)
            adv = pos if x>>width else max(0,pos-1)
            return (pos==width, len(hit)>2) + bits(action[adv], k)
        return serial
    if family == 'segments':
        # Irregular boundaries with coupled bank strobes.
        banks = r.randint(5,8)
        edges = sorted(r.sample(range(1,domain-1),banks))
        lag = [r.randint(1,domain//5) for _ in edges]
        def strobes(x):
            return [a<=x<((edges[i+1] if i+1<banks else domain)+lag[i])
                    for i,a in enumerate(edges)]
        return strobes
    if family == 'buckets':
        edge = r.randrange(2,domain)
        span = r.randrange(1<<(k-1),1<<k)
        bias = r.randrange(span)
        return lambda x: bits(bias + x*span//(x+edge), k)
    if family == 'priority_grid':
        nl = n//2
        order = [(i,j) for i in range(nl) for j in range(nl,n)]
        r.shuffle(order)
        words = integers(len(order)+1)
        def grid(x):
            req = [i for i,(a,b) in enumerate(order) if x>>a&1 and x>>b&1]
            return bits(words[req[0]] if req else words[-1],k) + (len(req)>=2,)
        return grid
    if family == 'precision':
        # Integer magnitude rounded under a runtime mode with sticky flags.
        cuts = r.sample(range(1,n-1), 2)
        modes = r.sample(range(4), 4)
        def rounder(x):
            v, ctrl = x>>2, x&3
            places = cuts[ctrl&1]
            base, rem = divmod(v,1<<places)
            ties = 2*rem == 1 << places
            above = 2*rem > 1 << places
            up = (False,rem!=0,above or ties,above or (ties and (base&1)))[modes[ctrl]]
            return bits(base+up,n-2) + (ties,above,rem!=0)
        return rounder
    if family == 'matching':
        width = n//2
        perm = r.sample(range(width),width)
        flips = r.getrandbits(width)
        weights = [r.randrange(1,5) for _ in range(width)]
        def compare(x):
            d = [((x>>i)^(x>>(j+width))^(flips>>i))&1 for i,j in enumerate(perm)]
            error = sum(a*b for a,b in zip(d,weights))
            mode = ((x>>(n-1))&1) if n%2 else 0
            return bits(error if mode else sum(d),3) + (error>2,error>5,not any(d))
        return compare
    if family == 'tokens':
        lanes = n-2
        advance = r.sample(range(lanes+1),4)
        cost = [r.randrange(1,8) for _ in range(lanes)]
        def token(x):
            first = advance[x&3]
            order = [(j+first)%lanes for j in range(lanes)]
            i = next((j for j in order if (x>>(2+j))&1),-1)
            return tuple(i==j for j in range(lanes)) + bits(cost[i] if i>=0 else 0,3)
        return token
    raise KeyError(family)


def invariant(n, out):
    """Conservative duplicate filter including signed pin permutations.

    Edge counts, absolute cofactor mass differences and output
    disagreements are invariant. Collisions overexclude.
    """
    m, pins = axes(n)
    size = 1 << n
    signatures = []
    live = set()
    for y in out:
        directions = []
        for i,p in enumerate(pins):
            h = (y&p).bit_count()
            l = (y&~p).bit_count()
            d = ((y^(y<<(1<<i)))&p).bit_count()
            directions.append((d,abs(h-l)))
            if d:
                live.add(i)
        signatures.append((min(y.bit_count(),size-y.bit_count()), sorted(directions)))
    pairs = [min(t.bit_count(),size-t.bit_count()) for t in
             (u^v for u,v in combinations(out,2))]
    return sha(raw((n,sorted(signatures),sorted(pairs)))), len(live)


@dataclass(frozen=True)
class Example:
    split: str
    family: str
    index: int
    n: int
    out: tuple
    key: str

    @property
    def identity(self):
        return sha(raw((self.n,self.out)))

    @property
    def name(self):
        return self.family + '-' + str(self.index)

    def card(self):
        return dict(fold=self.split,family=self.family,index=self.index,n=self.n,
                    outputs=len(self.out),key=self.key,identity=self.identity)


def draw(split, family, i):
    checked(family in PARTS[split], 'wrong partition')
    r, n, xs = settings(family,i)
    f = tape(family,n,r)
    rows = [f(x) for x in xs]
    m, pins = axes(n)
    used = {min(v,m^v) for v in [0,*pins]}
    out = []
    for col in zip(*rows,strict=True):
        h = sum(int(bool(b))<<i for i,b in enumerate(col))
        w = min(h,m^h)
        if w not in used:
            out.append(h)
            used.add(w)
    r.shuffle(out)
    if len(out) < 3:
        return None
    key, live = invariant(n,out)
    if live != n:
        return None
    return Example(split,family,i,n,tuple(out),key)


def corpus(last='test'):
    checked(last in PARTS, 'fold')
    keys, identities, families = set(), set(), set()
    cases = []
    rejected = Counter()
    for split, names in PARTS.items():
        for family in names:
            checked(family not in families, 'family overlap')
            families.add(family)
            i, k = 0, 0
            while k < COUNT[split]:
                checked(i<10000, 'exhausted '+family)
                e = draw(split,family,i)
                i += 1
                if e is None:
                    rejected['shape'] += 1
                    continue
                if e.key in keys or e.identity in identities:
                    rejected['duplicate'] += 1
                    continue
                keys.add(e.key)
                identities.add(e.identity)
                cases.append(e)
                k += 1
        if split == last:
            break
    return cases,dict(rejected)


if __name__ == '__main__':
    rows, rejects = corpus('dev')
    print(dict(Counter(e.family for e in rows)), rejects,
          sha(raw([e.card() for e in rows])))

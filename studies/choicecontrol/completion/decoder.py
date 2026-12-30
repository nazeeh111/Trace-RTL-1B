"""Write unobserved rows of a cut's truth word, one bit at a time.

The predictor reads the partially written word and local context. Its
output is a bit. A deterministic gate compiler runs only after the last
unconstrained row is filled. No candidate circuit is scored during decoding.
"""
from functools import lru_cache
from itertools import permutations
from math import log1p
from pathlib import Path
import json
import sys
import numpy as np
from holes import Context
from domain import REPO, checked, raw, sha


def phase_prices(ctx, sites):
    """Read costs on the current graph, before synthesizing any alternative."""
    if not hasattr(ctx, 'view'):
        folder = str(REPO/'forge/phase')
        if folder not in sys.path:
            sys.path.append(folder)
        from virtual import coverage
        ctx.view = coverage(ctx.g)[0]
    for node, sign in sites:
        for phase in (sign, 1-sign):
            data = ctx.view[node,phase]
            for index in (1, 2, 3, 4, 7):
                yield float(data[index])
    for _ in range(10*(4-len(sites))):
        yield 0.


@lru_cache(None)
def rotations(width, index):
    """Move the queried cell to zero and consider every order of its axes."""
    return tuple((tuple(index ^ sum((j >> i & 1) << p for i,p in enumerate(order))
                        for j in range(1 << width)), order)
                 for order in permutations(range(width)))


@lru_cache(maxsize=32768)
def orientation(width, high, low, index):
    """Canonicalize the observed ternary pattern, including output phase."""
    best = None
    for ids, order in rotations(width, index):
        a = sum((high >> i & 1) << j for j,i in enumerate(ids))
        b = sum((low >> i & 1) << j for j,i in enumerate(ids))
        candidate = min(a,b), max(a,b), order, ids, int(a>b)
        if best is None or candidate < best:
            best = candidate
    return best


def features(ctx, space, query, high, low, zeros, ones):
    h = space.hole
    t, k = h.target, len(h.divisors)
    hi, lo, order, indices, inv = orientation(k, high, low, query)
    mask = ctx.m
    original = ctx.values[t] ^ (mask if inv else 0)
    graph = ctx.g
    rows = 1 << graph.n
    care = ctx.care[t]
    active = h.cells[query].bit_count()
    count = zeros+ones
    fraction = (zeros if inv else ones) / count
    result = [k, h.size, space.repeat, space.values, count, fraction,
              graph.n, len(graph.out), graph.level[t], (care & original).bit_count()/rows,
              (care & ~original).bit_count()/rows, active/rows,
              log1p(ctx.loads[2*t+inv]), log1p(ctx.loads[2*t+1-inv])]
    for j in range(8):
        if j >= len(indices):
            result.extend((0,)*5)
            continue
        x = h.cells[indices[j]]
        n = x.bit_count()
        result.extend(((hi >> j & 1) - (lo >> j & 1), n/rows, (x & care).bit_count()/rows,
                       (2*(x & original).bit_count()/n-1 if n else 0.), int(n>0)))
    signals = []
    sites = [(t,inv)]
    roots = {w//2 for w in graph.gates[t]}
    for p in order:
        literal = h.divisors[p]
        flip = query >> p & 1
        sites.append((literal,flip))
        v = ctx.values[literal] ^ (mask if flip else 0)
        signals.append(v)
        result.extend((literal<=graph.n, literal in roots, graph.level[literal], flip,
                       log1p(ctx.loads[2*literal+flip]), log1p(ctx.loads[2*literal+1-flip]),
                       v.bit_count()/rows))
    result.extend([0]*(7*(3-k)))
    for i,j in ((0,1),(0,2),(1,2)):
        if j >= k:
            result.extend((0,0,0,0))
            continue
        a, b = signals[i], signals[j]
        for x in (a, a ^ mask):
            for y in (b, b ^ mask):
                v = x & y
                result.append(min(v, v ^ mask) in ctx.existing)
    result.extend(phase_prices(ctx, sites))
    checked(len(result) == WIDTH, 'input width')
    return result, inv


WIDTH = 127
ARCH = (WIDTH, 64, 32, 1)


def labels(ctx, space, costs):
    """Compare the cheapest valid suffix of each branch at every prefix."""
    h = space.hole
    order = h.order
    assignments = space.allowed
    checked(len(costs) == len(assignments), 'incorrect number of labels')
    prices = dict(zip(assignments, costs, strict=True))
    def visit(step, high, low, words):
        if len(words) == 1:
            return prices[words[0]]
        q = order[step]
        flag = 1 << q
        zeros = tuple(w for w in words if not w & flag)
        ones = tuple(w for w in words if w & flag)
        if not ones:
            return (yield from visit(step+1, high, low | flag, words))
        if not zeros:
            return (yield from visit(step+1, high | flag, low, words))
        left = yield from visit(step+1, high, low | flag, zeros)
        right = yield from visit(step+1, high | flag, low, ones)
        checked(space.count(high,low|flag)==len(zeros) and
                space.count(high|flag,low)==len(ones),'exclusion count disagrees')
        x, inv = features(ctx, space, q, high, low, len(zeros), len(ones))
        delta = (right-left) if inv else (left-right)
        yield x, delta, len(words)/len(assignments), int(bool(h.cells[q]))
        return min(left, right)
    yield from visit(0, h.up, h.down, assignments)


class Decoder:
    def __init__(self, path):
        self.digest = sha(Path(path).read_bytes())
        with np.load(path, allow_pickle=False) as z:
            self.meta = json.loads(z['header'].tobytes())
            self.mu, self.scale = z['normal']
            self.layers = [(z[f'w{i}'], z[f'b{i}']) for i in range(len(ARCH)-1)]
        checked(tuple(self.meta['architecture']) == ARCH and self.mu.shape == (WIDTH,),
                'invalid decoder')
        for (w,b), n, m in zip(self.layers, ARCH[:-1], ARCH[1:], strict=True):
            checked(w.shape == (n,m) and b.shape == (m,), 'parameter shape')
            checked(np.isfinite(w).all() and np.isfinite(b).all(), 'invalid weight')

    def __call__(self, values):
        x = (np.asarray(values,np.float32) - self.mu)*self.scale
        for i,(w,b) in enumerate(self.layers):
            x = x @ w + b
            if i < len(self.layers)-1:
                np.maximum(x, 0., out=x)
        return float(x[0])


def decode(model, ctx, space, record=False):
    h = space.hole
    high, low = h.up, h.down
    path = []
    for q in h.order:
        flag = 1 << q
        zeros = space.count(high,low|flag)
        ones = space.count(high|flag,low)
        checked(zeros+ones>0, 'empty continuation')
        if zeros and ones:
            x, inv = features(ctx, space, q, high, low, zeros, ones)
            logit = model(x)
            bit = int(logit > 0.) ^ inv
            if record:
                path.append(dict(bin=q, active=h.cells[q].bit_count(), bit=bit, phase=inv,
                                 logit=logit, features=sha(raw(x))))
        else:
            bit = int(bool(ones))
        if bit:
            high |= flag
        else:
            low |= flag
    checked(high | low == h.full and not high & low and space.count(high,low)==1, 'word not closed')
    if record:
        return high, path
    return high

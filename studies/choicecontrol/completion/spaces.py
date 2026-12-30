"""Construct admissible hidden words before building a replacement AIG."""
from collections import defaultdict
from dataclasses import dataclass
from holes import Hole, Context
from compile_word import compose, completes, library
from hidden import hidden
from domain import axes, checked
from writer_tools import conventional


@dataclass(frozen=True)
class Space:
    hole: Hole
    forbidden: tuple
    repeat: int

    @property
    def values(self):
        return (1 << self.hole.active.bit_count()) - len(self.forbidden)

    @property
    def allowed(self):
        """Reserved for supervision, diagnostics and enumerating controls."""
        h = self.hole
        return tuple(sorted(w for w in completes(h) if w & h.active not in self.forbidden))

    def count(self, high, low):
        """Count legal suffixes of an incomplete word without generating them."""
        h = self.hole
        known = high | low
        observed = h.active & known
        legacy = sum((word ^ high) & observed == 0 for word in self.forbidden)
        real = (1 << (h.active & ~known).bit_count()) - legacy
        unreachable = (h.free & ~(h.active | known)).bit_count()
        return real << unreachable


def exclusions(ctx, h):
    """Only project old wires. Never enumerate possible new functions here."""
    yes = sum(y for i,y in enumerate(h.cells) if h.up>>i & 1)
    no = sum(y for i,y in enumerate(h.cells) if h.down>>i & 1)
    cells = [(1 << i, y) for i,y in enumerate(h.cells) if h.active>>i & 1]
    rejected = set()
    for key in ctx.existing:
        for value in (key, key ^ ctx.m):
            if yes & ~value or no & value:
                continue
            flag = 0
            for bit, fiber in cells:
                lit = fiber & value
                if lit == fiber:
                    flag |= bit
                elif lit:
                    break
            else:
                rejected.add(flag)
    return tuple(sorted(rejected))


def prepare(ctx, limit=16, minimum=2, widths=(2,3), cap=14):
    """At least two distinct, new, realizable signed functions per question."""
    groups = defaultdict(list)
    for h in ctx.holes(widths=widths, limit=cap):
        forbidden = exclusions(ctx,h)
        count = (1 << h.active.bit_count()) - len(forbidden)
        if count < minimum:
            continue
        # A pair that is already a gate may be shared when the word is emitted.
        overlap = 0
        for p, q in ((a,b) for i,a in enumerate(h.divisors) for b in h.divisors[:i]):
            u, v = ctx.values[p], ctx.values[q]
            for x in (u, u ^ ctx.m):
                for y in (v, v ^ ctx.m):
                    s = x & y
                    overlap += min(s, s ^ ctx.m) in ctx.existing
        groups[h.target].append(Space(h, forbidden, overlap))
    def priority(s):
        h = s.hole
        return (len(h.divisors) - h.size, -s.repeat, -s.values, -h.active.bit_count(),
                h.target, h.divisors)
    ranked = []
    for group in groups.values():
        for i, s in enumerate(sorted(group, key=priority)):
            ranked.append((i, priority(s), s))
    return [x[-1] for x in sorted(ranked)[:limit]]


def edit(ctx, space, word):
    """Return only an observed, directly rewritten hidden AND function."""
    h = space.hole
    checked(word & h.active not in space.forbidden, 'legacy function')
    value = h.truth(word)
    graph = compose(ctx, h, word)
    signature = min(value, value ^ ctx.m)
    checked(signature not in ctx.existing, 'old hidden function')
    if signature not in hidden(graph):
        return None
    return graph


def fee(graph):
    return round(1000*conventional(graph))


def compact(ctx, space):
    h = space.hole
    table = library(len(h.divisors))
    target = ctx.values[h.target]
    return min(space.allowed, key=lambda w:(table[w][:3], (h.truth(w) ^ target).bit_count(), w))


def smooth(ctx, space):
    h = space.hole
    pins = axes(len(h.divisors))[1]
    target = ctx.values[h.target]
    def cost(word):
        edges = sum(((word ^ (word << (1<<i))) & pin).bit_count() for i,pin in enumerate(pins))
        return edges, (h.truth(word) ^ target).bit_count(), word
    return min(space.allowed, key=cost)


def nearest(ctx, space):
    h = space.hole
    target = ctx.values[h.target]
    return min(space.allowed, key=lambda w:((h.truth(w) ^ target).bit_count(), w))

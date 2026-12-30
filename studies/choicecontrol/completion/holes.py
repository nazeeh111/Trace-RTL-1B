"""Find places where a hidden signal can be written as a new partial table.

We cut a single AND output and compute the rows on which changing it
would corrupt any visible port. A tuple of live divisors is sufficient
exactly when no conflicting pair of care rows projects to the same bin.
This is a test of function, independent of the original fanin structure.
"""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from domain import axes, checked
from provisional import probe


@dataclass(frozen=True)
class Hole:
    target: int
    divisors: tuple
    cells: tuple
    up: int
    down: int
    active: int
    size: int

    @property
    def full(self):
        return (1 << len(self.cells)) - 1

    @property
    def free(self):
        return self.full ^ (self.up | self.down)

    @property
    def order(self):
        return tuple(sorted((k for k in range(len(self.cells)) if self.free >> k & 1),
                            key=lambda k:(-self.cells[k].bit_count(), k)))

    def truth(self, word):
        checked(self.up & ~word == 0 and self.down & word == 0 and 0 <= word <= self.full,
                'assignment violates forced table')
        return sum(x for k, x in enumerate(self.cells) if word >> k & 1)


def project(mask, signals):
    bins = [mask]
    for sig in signals:
        bins = [x & ~sig for x in bins] + [x & sig for x in bins]
    return tuple(bins)


def forced(bins, high, low):
    up, down, occupied = 0, 0, 0
    for k, x in enumerate(bins):
        if not x:
            continue
        occupied |= 1 << k
        if x & high:
            if x & low:
                return
            up |= 1 << k
        elif x & low:
            down |= 1 << k
    return up, down, occupied & ~(up | down)


def essential(k, up, down):
    """A forced edge with opposite labels witnesses each indispensable input."""
    for i, pin in enumerate(axes(k)[1]):
        d = 1 << i
        if not (((up << d) & down | (down << d) & up) & pin):
            return False
    return True


def reachable(graph):
    """Represent all structurally dependent vertices as a bit set."""
    cones = [1 << v for v in range(len(graph.gates))]
    for v in reversed(range(graph.n + 1, len(cones))):
        a, b = graph.gates[v]
        cones[a//2] |= cones[v]
        cones[b//2] |= cones[v]
    return cones


class Context:
    def __init__(self, graph):
        self.g = graph
        self.m, _ = axes(graph.n)
        self.values, needs = probe(graph)
        self.care = [0]*(graph.n + 1) + needs
        self.loads = Counter(graph.out)
        for a, b in graph.gates[graph.n+1:]:
            self.loads.update((a,b))
        self.users = [self.loads[2*i] + self.loads[2*i+1] for i in range(len(self.values))]
        self.outputs = {w//2 for w in graph.out}
        self.later = reachable(graph)
        self.existing = {min(x, x ^ self.m) for x in self.values}

    def span(self, node):
        """Which gates disappear if an independent wire takes over all fanouts?"""
        remaining = {}
        dead = {node}
        border = set()
        stack = [node]
        while stack:
            i = stack.pop()
            for x in self.g.gates[i]:
                j = x//2
                uses = remaining.get(j, self.users[j]) - 1
                remaining[j] = uses
                if uses == 0 and j > self.g.n:
                    dead.add(j)
                    border.discard(j)
                    stack.append(j)
                else:
                    border.add(j)
        return dead, border

    def candidates(self, node, dead, border, high, low, limit):
        """Keep boundary wires, pins, and informative live divisors outside the hole."""
        forbidden = self.later[node]
        a, b = high.bit_count(), low.bit_count()
        care = high | low
        scores = []
        used = set()
        for j, x in enumerate(self.values):
            if (forbidden >> j) & 1 or j in dead:
                continue
            key = min(x, x ^ self.m)
            if key in used or x & care in (0,care):
                continue
            used.add(key)
            score = abs((x & high).bit_count()*b - (x & low).bit_count()*a)
            scores.append((j not in border, j > self.g.n, -score, -self.users[j], j))
        scores.sort()
        return tuple(sorted(row[-1] for row in scores[:limit]))

    def holes(self, widths=(2,3), limit=14, minimum=2, observable=True,
              require_free=True, irredundant=True):
        for node in range(self.g.n + 1, len(self.g.gates)):
            if node in self.outputs:
                continue
            care = self.care[node] if observable else self.m
            high = care & self.values[node]
            low = high ^ care
            if not high or not low or (require_free and care == self.m):
                continue
            dead, border = self.span(node)
            if len(dead) < minimum:
                continue
            pool = self.candidates(node, dead, border, high, low, limit)
            for width in widths:
                for selected in combinations(pool, width):
                    bins = project(self.m, (self.values[j] for j in selected))
                    assignment = forced(bins, high, low)
                    if assignment is None:
                        continue
                    up, down, active = assignment
                    if require_free and not active:
                        continue
                    if irredundant and not essential(width, up, down):
                        continue
                    yield Hole(node, selected, bins, up, down, active, len(dead))

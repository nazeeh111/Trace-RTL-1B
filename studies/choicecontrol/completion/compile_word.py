"""Compile a complete two- or three-input word into a small AND graph.

The finite library minimizes an additive tree price. Signed literals and
edges are free. AND, XOR and MUX have positive fees 100, 185 and 220.
MUX requires a leaf selector. The graph builder can share subexpressions
after the tree has been chosen.
"""
from functools import lru_cache
from heapq import heappush, heappop
from holes import Context
from domain import Graph, axes, checked, evaluate
from hidden import hidden


@lru_cache(None)
def library(width):
    checked(width in (2, 3), 'unsupported word arity')
    mask, pins = axes(width)
    pending, heap, known = {}, [], {}

    def register(value, fee, size, depth, tree):
        for inverse in (0, 1):
            v = value ^ (mask if inverse else 0)
            if v in known:
                continue
            state = (fee, size, depth, (tree[0], inverse, *tree[1:]))
            if v not in pending or state < pending[v]:
                pending[v] = state
                heappush(heap, (state, v))

    for j, value in enumerate((0, *pins)):
        register(value, 0, 0, 0, (0, j))
    while len(known) < mask + 1:
        state, value = heappop(heap)
        if value in known or pending[value] != state:
            continue
        fee, size, depth, tree = state
        for v, (cost, nodes, levels, rhs) in known.items():
            f, n, d = fee + cost, size + nodes, max(depth, levels)
            register(value & v, f+100, n+1, d+1, (1, tree, rhs))
            register(value ^ v, f+185, n+3, d+2, (2, tree, rhs))
            if value ^ v == mask:
                continue
            for k, pin in enumerate(pins, 1):
                register((value & ~pin) | (v & pin), f+220, n+3, d+2, (3, k, tree, rhs))
                register((v & ~pin) | (value & pin), f+220, n+3, d+2, (3, k, rhs, tree))
        known[value] = state
    return tuple(known[v] for v in range(mask+1))


def emit(graph, choices, word):
    args = (0, *choices)
    def build(expr):
        kind, inv, *parts = expr
        if kind == 0:
            gate = args[parts[0]]
        elif kind == 1:
            gate = graph.AND(build(parts[0]), build(parts[1]))
        elif kind == 2:
            gate = graph.XOR(build(parts[0]), build(parts[1]))
        elif kind == 3:
            gate = graph.MUX(args[parts[0]], build(parts[1]), build(parts[2]))
        else:
            raise ValueError('unknown operation')
        return gate ^ inv
    return build(library(len(choices))[word][3])


def compose(ctx, hole, word):
    """Redirect every use. Divisors may be later in the original gate order."""
    target = hole.target
    dead, _ = ctx.span(target)
    checked(len(dead) == hole.size and not any(j in dead or ctx.later[target] >> j & 1
                                               for j in hole.divisors), 'invalid dependency')
    value = hole.truth(word)
    checked(not ((value ^ ctx.values[target]) & ctx.care[target]), 'observable change')
    src = ctx.g
    dst = Graph(src.n)
    active, memo = set(), {i:2*i for i in range(src.n+1)}
    def edge(x):
        return visit(x//2) ^ (x & 1)
    def visit(j):
        if j in memo:
            return memo[j]
        checked(j not in active, 'cycle')
        active.add(j)
        if j == target:
            wire = emit(dst, tuple(map(visit, hole.divisors)), word)
        else:
            a, b = src.gates[j]
            wire = dst.AND(edge(a), edge(b))
        active.remove(j)
        memo[j] = wire
        return wire
    for j in range(src.n + 1, len(src.gates)):
        if j not in dead or j == target:
            visit(j)
    dst.out = [edge(x) for x in src.out]
    result = dst.prune()
    checked(evaluate(src) == evaluate(result), 'whole controller changed')
    return result


def distinct(ctx, hole, word):
    """A directly written function must differ from every old wire, modulo phase."""
    v = hole.truth(word)
    return min(v, v ^ ctx.m) not in ctx.existing


def completes(hole):
    """Enumerate assignments for teaching or a hand baseline."""
    free = hole.free
    extra = free
    while True:
        yield hole.up | extra
        if not extra:
            break
        extra = (extra - 1) & free

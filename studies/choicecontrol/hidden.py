"""Truth values at actual AND nodes, modulo inversion and local gate IDs."""
from domain import axes


def hidden(graph):
    mask,pins = axes(graph.n)
    nodes = [0,*pins]
    def literal(v):
        return nodes[v//2] ^ (mask if v&1 else 0)
    for a,b in graph.gates[graph.n+1:]:
        nodes.append(literal(a)&literal(b))
    def signature(v):
        return min(v,v^mask)
    used = set(map(signature,nodes[graph.n+1:]))
    used.difference_update(map(signature,nodes[:graph.n+1]))
    used.difference_update(signature(literal(w)) for w in graph.out)
    return used

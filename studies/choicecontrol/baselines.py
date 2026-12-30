"""Classical controls independent of the learned action costs."""
from base64 import b64encode
from heapq import nsmallest
import sys
from archive import conventional
from domain import REPO, checked, evaluate, sha, shannon
from rewrite import Grammar, PRICE


def ordered(grammar,keep=14):
    """K cheapest reduced Shannon orders for an additive structural cost.

    Fixing a set of pins determines a set of residual truth functions
    independently of the order used to fix those pins. Quotient by phase,
    discard all leaves and transfer each set once. The cost approximation
    treats each branch in a layer separately and ignores physical sharing
    between cells implementing different branches.
    """
    g = grammar
    n = g.n
    states = {0:frozenset(g.goals)}
    table = {0:[(0,())]}
    for mask in range((1<<n)-1):
        paths = nsmallest(keep,table.pop(mask))
        demand = states.pop(mask)
        for j in range(n):
            if mask>>j & 1:
                continue
            folded = set()
            score = 0
            for t in demand:
                a,b = g.cof(t,j)
                p,q = g.norm(a),g.norm(b)
                if p not in g.leaves:
                    folded.add(p)
                if q not in g.leaves:
                    folded.add(q)
                if a==b:
                    continue
                kind = 0 if min(p,q)==0 else 1 if p==q else 2
                score += round(100*PRICE[kind])
            nxt = mask | (1<<j)
            if nxt in states:
                checked(states[nxt]==folded,'inconsistent restriction order')
            states[nxt] = frozenset(folded)
            table.setdefault(nxt,[]).extend((s+score,p+(j,)) for s,p in paths)
    checked(not states[(1<<n)-1],'unmet truth obligations')
    return nsmallest(keep,table[(1<<n)-1])


def sift(n,out,keep=14):
    g = Grammar(n,out)
    graphs = {}
    paths = ordered(g,keep)
    for fee,order in paths:
        target = shannon(n,out,order)
        key = sha(target.binary())
        if key not in graphs:
            graphs[key] = (target,dict(aig=key,score=target.score(),order=order,
                                     structural=fee,virtual=conventional(target)))
    ordered_graphs = sorted(graphs.values(),key=lambda v:v[1]['virtual'])
    return ordered_graphs[:3],dict(distinct=len(graphs),orders=len(paths),subsets=1<<n)


def classic(n,out):
    """The earlier explicit choice graph with its three cheapest witnesses."""
    path = str(REPO/'studies/decoders')
    if path not in sys.path:
        sys.path.insert(0,path)
    from states import Catalog,plans
    grammar = Catalog(shannon(n,out))
    grammar.strengthen()
    grammar.close()
    answers = []
    for graph,item in plans(grammar):
        answers.append((graph,dict(aig=item['candidate'],score=graph.score(),
                                   structural=item['price']['cost'],program=item['program'],
                                   serialized=b64encode(graph.binary()).decode('ascii'))))
    return answers,dict(distinct=len(answers),functions=len(grammar.nodes))

"""Construct hidden gates by completing a truth word and recompiling it."""
from collections import Counter
from dataclasses import dataclass
from decoder import Decoder, decode
from domain import checked, cpu, evaluate, raw, sha
from initial import starts
from spaces import Context, prepare, compact, smooth, nearest, edit, fee
from hidden import hidden


@dataclass(frozen=True)
class Config:
    budget: int = 24
    rounds: int = 1
    minimum: int = 2
    cap: int = 14


def outputs(ctx, spaces, strategy):
    decisions = []
    for i, s in enumerate(spaces):
        if isinstance(strategy, Decoder):
            word, act = decode(strategy, ctx, s, record=True)
            decisions.append((i,word,act))
        elif strategy == 'exhaustive':
            decisions.extend((i,w,None) for w in s.allowed)
        else:
            op = {'compact':compact,'smooth':smooth,'nearest':nearest}[strategy]
            decisions.append((i,op(ctx,s),None))
    return decisions


def step(graph, strategy, cfg, counts, catalog=None):
    ctx = Context(graph)
    base = fee(graph)
    spaces = prepare(ctx, limit=cfg.budget, minimum=cfg.minimum, cap=cfg.cap)
    decisions = outputs(ctx, spaces, strategy)
    counts.update(questions=len(spaces), words=len(decisions), steps=1,
                  bits=sum(len(a) for _,_,a in decisions if a))
    best = base
    selected = None
    signatures = set()
    for i, word, acts in decisions:
        s = spaces[i]
        alt = edit(ctx, s, word)
        if alt is None:
            counts.update(collapsed=1)
            continue
        key = sha(alt.binary())
        if key in signatures:
            counts.update(duplicates=1)
            continue
        signatures.add(key)
        counts.update(considered=1)
        if catalog is not None:
            catalog.update(hidden(alt))
        virtual = fee(alt)
        if virtual >= best:
            continue
        best = virtual
        selected = (i,word,acts,alt,key)
    if selected is None:
        return
    i, word, acts, alt, key = selected
    space = spaces[i]
    h = space.hole
    value = h.truth(word)
    original = ctx.values[h.target]
    mask = ctx.care[h.target]
    direct = min(value, value ^ ctx.m)
    counts.update(accepted=1)
    record = dict(index=i, target=h.target, divisors=h.divisors, size=h.size, rows=h.cells,
                  up=h.up, down=h.down, active=h.active, realizable=space.values,
                  care=mask, original=original, word=word, written=value,
                  signature=direct, before=base, after=best, graph=key, confidence=acts)
    checked((original ^ value) and not ((original ^ value) & mask), 'no observed freedom')
    checked(direct not in ctx.existing and direct in hidden(alt), 'missing written value')
    return alt, record


def transform(graph, strategy, cfg=Config(), catalog=None):
    counts = Counter()
    proof = []
    initial = graph
    for _ in range(cfg.rounds):
        offer = step(graph, strategy, cfg, counts, catalog)
        if offer is None:
            break
        graph, item = offer
        proof.append(item)
    checked(evaluate(initial) == evaluate(graph), 'controller truth changed')
    changed = hidden(graph) - hidden(initial)
    surviving = [j for j,p in enumerate(proof) if p['signature'] in changed]
    return graph, dict(start=sha(initial.binary()), steps=proof, search=dict(counts),
                       output=sha(graph.binary()), surviving=surviving, size=graph.score())


def candidate_list(graphs, strategy, cfg=Config(), catalog=None, accounting=None):
    seen = set()
    result = []
    for i, net in enumerate(graphs):
        new, proof = transform(net, strategy, cfg, catalog)
        if accounting is not None:
            accounting.update(proof['search'])
        if proof['output'] in seen:
            continue
        seen.add(proof['output'])
        proof['source'] = i
        result.append((new,proof))
    return result


def propose(n, out, path, cfg=Config()):
    """Infer from truth columns only. No physical measurements appear here."""
    from types import SimpleNamespace
    begin = cpu()
    strategy = Decoder(path)
    graphs = starts(SimpleNamespace(n=n, out=tuple(out)))
    proposals = candidate_list(graphs, strategy, cfg)
    return proposals, dict(cpu=cpu()-begin, weights=strategy.digest, starts=len(graphs))

"""Generate deterministic starting AIGs with the untrained impact rule."""
from base64 import b64encode, b64decode
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from domain import HERE, Graph, PARTS, checked, corpus, cpu, evaluate, raw, sha
from single import run


def impact():
    recipes = json.loads((HERE/'results'/'lock.json').read_bytes())['recipes']
    return recipes['hand']


def examples(split, count=None):
    rows = corpus(split)[0]
    groups = {name:[] for name in PARTS[split]}
    for e in rows:
        if e.split == split:
            groups[e.family].append(e)
    return [x for group in zip(*(v[:count] for v in groups.values()), strict=True) for x in group]


def starts(e):
    records, _ = run(e.n, e.out, impact(), None)
    return [g for g, _ in records]


def save(e, path):
    begin = cpu()
    nets = starts(e)
    data = [b64encode(g.binary()).decode() for g in nets]
    body = dict(parent=e.card(), method=impact(), graphs=data)
    buf = raw(dict(body=body, digest=sha(raw(body)), measured_cpu=cpu()-begin))
    tmp = path.with_suffix('.pending')
    tmp.write_bytes(buf)
    tmp.replace(path)


def initial(e, cache=None):
    if cache is None:
        return starts(e), 0.
    path = cache/(e.name+'.json')
    if not path.exists():
        save(e, path)
    payload = json.loads(path.read_bytes())
    body = payload['body']
    checked(sha(raw(body)) == payload['digest'] and body['parent'] == e.card()
            and body['method'] == impact(), 'invalid start cache')
    items = []
    for encoded in body['graphs']:
        blob = b64decode(encoded, validate=True)
        graph = Graph.load(blob, e.n, len(e.out))
        checked(graph.binary() == blob and evaluate(graph) == e.out, 'changed baseline')
        items.append(graph)
    return items, payload['measured_cpu']


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', choices=tuple(PARTS))
    p.add_argument('cache', type=Path)
    p.add_argument('--count', type=int, help='first N parents per family')
    a = p.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    begin = cpu()
    n = 0
    for i, e in enumerate(examples(a.split, a.count)):
        nets, _ = initial(e, a.cache)
        n += len(nets)
        if i % 10 == 9:
            print(i+1, n, round(cpu()-begin, 3), flush=True)
    print('graphs', n, 'cpu', round(cpu()-begin, 3))

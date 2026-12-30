"""Recover exact specifications as JSON lines in the order of each ledger."""
from argparse import ArgumentParser
from collections import Counter
import json
import sys
from domain import COUNT, HERE, PARTS, checked, corpus, raw, sha


def export(split, name=None):
    cases, exclusions = corpus('test')
    seal = json.loads((HERE/'results'/'lock.json').read_bytes())
    checked(sha(raw([e.card() for e in cases])) == seal['corpus']
            and exclusions == seal['exclusions'], 'generator or partition changed')
    selected = sorted((e for e in cases if e.split == split), key=lambda e:(e.index, e.family))
    checked(Counter(e.family for e in selected) == {k:COUNT[split] for k in PARTS[split]},
            'incomplete partition')
    for e in selected:
        if name is not None and e.name != name:
            continue
        yield dict(split=e.split, name=e.name, family=e.family, index=e.index,
                   inputs=e.n, outputs=[hex(v) for v in e.out], identity=e.identity,
                   signature=e.key)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('split', choices=tuple(PARTS))
    p.add_argument('--name', help='emit one enrolled controller, such as readiness-0')
    a = p.parse_args()
    entries = list(export(a.split, a.name))
    if not entries:
        p.error('no such controller in the selected partition')
    buffer = b''.join(raw(e)+b'\n' for e in entries)
    sys.stdout.buffer.write(buffer)
    print(a.split, len(entries), 'tables', sha(buffer), file=sys.stderr)

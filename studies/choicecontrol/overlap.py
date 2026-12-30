"""Exact small-controller overlap checks without an inference dependency.

build_index() enumerates only the frozen synthetic parents. Keep the optional
serialized lookup index private. manifest(index) contains aggregate hashes.
check(graph, index) returns counts and flags without any input identifiers or
fingerprints. No AIG proposal, mapper or learned model participates.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

VERSION = 'choicecontrol-npn-1'
SPLITS = ('fit', 'dev', 'test')
KINDS = ('ordered', 'npn', 'reduced', 'columns')


def _raw(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _digest(data):
    return sha256(_raw(data)).hexdigest()


def _require(ok, message):
    if not ok:
        raise ValueError(message)


@lru_cache(maxsize=9)
def _axes(n):
    _require(type(n) is int and 0 <= n <= 8, 'expected at most eight inputs')
    mask = (1 << (1 << n)) - 1
    pins = tuple(sum(1 << j for j in range(1 << n) if (j >> i) & 1) for i in range(n))
    return mask, pins


@lru_cache(maxsize=64)
def _level(n, t):
    """Move one remaining pin into position t, the highest unassigned bit."""
    mask, pins = _axes(n)
    changes = tuple(((1 << t) - (1 << i), pins[i] & ~pins[t]) for i in range(t+1))
    step = 1 << t
    slices = tuple(((1 << step)-1) << j for j in range(0, 1 << n, step))
    return changes, step, mask ^ pins[t], slices


def _exchange(y, shift, low):
    v = (y ^ (y >> shift)) & low
    return y ^ v ^ (v << shift)


def _normalize(mask, columns):
    # Complement outputs independently and discard output order. Preserve copies.
    return tuple(sorted(min(y, mask ^ y) for y in columns))


def canonical(n, columns):
    """A complete signed-input, signed-output permutation representative.

    At each step try all remaining pins in both phases. The multiset of
    per-prefix one-count vectors modulo output complementation is invariant
    under every permutation and phase of the remaining pins. Keep its least
    value and recurse over *all* ties. Equality of representatives is exact
    because every returned candidate is in the original orbit.
    """
    mask, _ = _axes(n)
    columns = tuple(columns)
    _require(1 <= len(columns) <= 16 and all(type(y) is int and 0 <= y <= mask for y in columns),
             'invalid truth columns')

    def visit(ys, t):
        if t < 0:
            return ys
        changes, step, low, slices = _level(n, t)
        possible = set()
        for shift, bits in changes:
            moved = tuple(_exchange(y, shift, bits) for y in ys) if shift else ys
            possible.add(_normalize(mask, moved))
            possible.add(_normalize(mask, (_exchange(y, step, low) for y in moved)))
        if t == 0:
            return min(possible)
        if len(possible) == 1:
            return visit(next(iter(possible)), t-1)

        def profile(ys):
            vectors = []
            for y in ys:
                a = tuple((y & section).bit_count() for section in slices)
                vectors.append(min(a, tuple(step-v for v in a)))
            return tuple(sorted(vectors))

        ranks = [(profile(v), v) for v in possible]
        best = min(ranks)[0]
        return min(visit(v, t-1) for rank, v in ranks if rank == best)

    return n, visit(_normalize(mask, columns), n-1)


def _project(n, columns):
    """Delete pins outside the common support, preserving the truth row order."""
    mask, pins = _axes(n)
    active = [i for i, p in enumerate(pins)
              if any((y ^ (y >> (1 << i))) & (mask ^ p) for y in columns)]
    if len(active) == n:
        return n, columns
    words = [0]
    for i in active:
        words += [w | (1 << i) for w in words]
    return len(active), tuple(sum(((y >> w) & 1) << j for j,w in enumerate(words))
                              for y in columns)


def _fingerprints(n, outputs, encode):
    mask, pins = _axes(n)
    outputs = tuple(outputs)
    normalized = _normalize(mask, outputs)
    whole = encode(n, normalized)
    leaves = {min(y, mask ^ y) for y in (0, *pins)}
    retained = tuple(y for y in normalized if y not in leaves)
    unique = tuple(dict.fromkeys(retained))
    reduced = encode(*_project(n, unique)) if unique else None
    columns = tuple(encode(*_project(n, (y,))) for y in retained)
    return dict(ordered=_digest((n, outputs)), npn=whole, reduced=reduced, columns=columns)


def _encoder():
    @lru_cache(maxsize=8192)
    def encode(n, outputs):
        return _digest(canonical(n, outputs))
    return encode


def _truth(graph):
    n = graph.n
    _require(type(n) is int and 2 <= n <= 8 and 1 <= len(graph.out) <= 16,
             'unsupported control shape')
    mask, pins = _axes(n)
    values = [0, *pins]

    def read(literal):
        _require(type(literal) is int and 0 <= literal < 2*len(values), 'invalid AIG literal')
        return values[literal >> 1] ^ (mask if literal & 1 else 0)

    for a, b in graph.gates[n+1:]:
        values.append(read(a) & read(b))
    return n, tuple(read(w) for w in graph.out)


def fingerprint(graph):
    """Private-use equality keys. Use check() to avoid exposing them."""
    return _fingerprints(*_truth(graph), _encoder())


def build_index():
    """Build the lookup once from the exact, enrolled synthetic families."""
    from domain import corpus
    rows, exclusions = corpus('test')
    lock = json.loads((Path(__file__).resolve().parent/'results'/'lock.json').read_bytes())
    _require(lock['corpus'] == _digest([e.card() for e in rows])
             and exclusions == lock['exclusions'], 'changed synthetic enrollment')
    data = {kind:{} for kind in KINDS}
    families = {}
    counts = Counter()
    encode = _encoder()
    for e in rows:
        _require(families.setdefault(e.family, e.split) == e.split, 'partition collision')
        counts[e.family] += 1
        keys = _fingerprints(e.n, e.out, encode)
        _require(e.identity == keys['ordered'] and keys['npn'] == keys['reduced'],
                 'unreduced synthetic example')
        for kind, keys_for_kind in keys.items():
            for key in (keys_for_kind if kind == 'columns' else (keys_for_kind,)):
                data[kind].setdefault(key, set()).add(e.family)
    lookup = {k:{sig:sorted(labels) for sig,labels in bank.items()} for k,bank in data.items()}
    _require(len(lookup['npn']) == len(rows), 'repeated signed-permutation class')
    return dict(version=VERSION, corpus=lock['corpus'], families=families, counts=dict(counts),
                lookup=lookup)


def manifest(index):
    """Aggregate set counts and hashes only, without individual fingerprints."""
    _require(index['version'] == VERSION, 'different index format')
    families = index['families']
    def group(names):
        labels = set(names)
        result = dict(parents=sum(index['counts'][k] for k in labels))
        for kind in KINDS:
            signatures = sorted(k for k, values in index['lookup'][kind].items()
                                if not labels.isdisjoint(values))
            result[kind] = dict(classes=len(signatures), sha256=_digest(signatures))
        return result
    return dict(version=VERSION, corpus=index['corpus'], index_sha256=_digest(index),
                all=group(families),
                splits={s:group(k for k,v in families.items() if v == s) for s in SPLITS},
                families={k:dict(split=v, **group([k])) for k,v in sorted(families.items())})


def check(graph, index):
    """Count whole matches and matched nontrivial columns in each partition.

    'whole' allows trivial outputs, repeated columns and unused input pins
    to be dropped. 'any_column' is a diagnostic of constituent reuse.
    """
    _require(index['version'] == VERSION, 'different index format')
    keys = fingerprint(graph)
    found = {s:dict.fromkeys(KINDS, 0) for s in SPLITS}
    totals = dict.fromkeys(KINDS, 0)
    for kind, value in keys.items():
        for key in (value if kind == 'columns' else (value,)):
            labels = index['lookup'][kind].get(key, ())
            totals[kind] += int(bool(labels))
            for split in {index['families'][k] for k in labels}:
                found[split][kind] += 1
    return dict(whole=bool(totals['reduced']), any_column=bool(totals['columns']),
                nontrivial_columns=len(keys['columns']), counts=totals, splits=found)


def load_index(path, expected):
    """Read an optional private local cache and require the expected manifest."""
    data = json.loads(Path(path).read_bytes())
    _require(_digest(data) == expected['index_sha256'] and manifest(data) == expected,
             'changed closure index')
    return data


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--private', type=Path, help='new local file for internal lookups')
    p.add_argument('--check', type=Path, help='require the published aggregate manifest')
    args = p.parse_args()
    index = build_index()
    report = manifest(index)
    if args.check:
        _require(report == json.loads(args.check.read_bytes()), 'changed closure manifest')
    if args.private:
        with args.private.open('xb') as f:
            f.write(_raw(index))
    print(json.dumps(report, sort_keys=True, indent=2))

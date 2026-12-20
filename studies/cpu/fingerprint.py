"""Conservative duplicate screening on binary combinational AIGs."""
from hashlib import shake_256, sha256


def fingerprint(aag):
    rows = iter(aag.splitlines())
    fmt, M, I, L, O, A = next(rows).split()
    if fmt != 'aag' or int(L):
        raise ValueError('Expected a combinational ascii AIG')
    vals = {0: 0}
    struct = {0: b'0'}
    mask = (1 << 4096) - 1
    for n in range(int(I)):
        key = int(next(rows))
        vals[key] = int.from_bytes(shake_256(f'blind-v1-{n}'.encode()).digest(512),'little')
        struct[key] = b'i'
    outputs = [int(next(rows)) for _ in range(int(O))]
    def sim(i):
        return vals[i & ~1] ^ (mask if i&1 else 0)
    def root(i):
        return bytes([i & 1]) + struct[i & ~1]
    for _ in range(int(A)):
        key, a, b = map(int,next(rows).split())
        vals[key] = sim(a) & sim(b)
        struct[key] = sha256(b''.join(sorted([root(a),root(b)]))).digest()
    # Keep multiplicity but disregard output order and complemented outputs.
    sims = sorted(min(sim(v),mask^sim(v)).to_bytes(512,'little') for v in outputs)
    trees = sorted(sha256(root(v)).digest() for v in outputs)
    return {'sim': sha256(b''.join(sims)).hexdigest(),
            'tree': sha256(b''.join(trees)).hexdigest()}

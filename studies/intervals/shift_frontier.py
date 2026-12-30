"""Exact peak and simultaneous edit tradeoff for a one-position shift.

For a block of size m = 2**k, each output j from 2 to m can request
either the suffix [1,j] or [2,j]. Resource cost counts distinct internal
suffix intervals. The theorem, including arbitrary reversions, is in
SHIFT.md. These independent checks need only the standard library.
"""
from barrier_data import Path, raw, require, sha
from structural_paths import costs as split_counts, optimize
import argparse
import random


def dyadic(n):
    """Number of complete aligned nonsingleton binary intervals in a prefix."""
    return n-n.bit_count()


def exponent(m):
    require(m >= 4 and m & (m-1) == 0, "block size must be a power of two at least four")
    return m.bit_length()-1


def limits(m):
    k = exponent(m)
    peak = m//2-k
    return dict(size=m, start=k*(m//2), end=k*(m//2-1), serial_peak=peak,
                serial_uphill_sum=peak, serial_rises=int(peak > 0),
                serial_largest_rise=k-2, nonincreasing_batch=max(1, m-k-2))


def tradeoff(m, peak):
    """Smallest peak-limited batch size and compact witness in O(log m) iterations."""
    k = exponent(m)
    require(isinstance(peak, int) and peak >= 0, "nonnegative integer peak allowance")
    lo, hi = 0, m//2
    while lo+1 < hi:
        mid = (lo+hi)//2
        if dyadic(mid) <= peak:
            lo = mid
        else:
            hi = mid
    q = lo
    bound = max(1, m-k-1-peak-q)
    r = m-bound
    require(dyadic(q) <= peak and (q == m//2-1 or dyadic(q+1) > peak), "wrong threshold")
    if peak < m//2-k:
        require(2*q+1 < r < m, "overlapping batches")
    else:
        require(q == m//2-1 and bound == 1, "serial case")
    # First switch the odd outputs 3 through odd_end, individually.
    # Switch batch_start through m together, then all remaining outputs
    # one at a time in descending order.
    return dict(peak=peak, batch=bound, odd_end=2*q+1, batch_start=r+1)


def levels(m, changed):
    """Exact resource cost by endpoint decomposition, for finite checks only."""
    k = exponent(m)
    require(all(2 <= j <= m for j in changed), "output number")
    r = max(j for j in range(1, m+1) if j not in changed)
    t = max(changed, default=1)
    gap = sum((j-1).bit_count()-j.bit_count() for j in changed)
    return k*(m//2)+dyadic(r)+dyadic(t-1)-dyadic(m)+gap


def literal(m, changed):
    """Reconstruct the suffix tree for each output, taking the set union."""
    used = set()

    def visit(a, b):
        if a == b or (a, b) in used:
            return
        used.add((a, b))
        left = 1
        while 2*left <= b-a:
            left *= 2
        visit(a, a+left-1)
        visit(a+left, b)

    for j in range(2, m+1):
        visit(1+int(j in changed), j)
    return len(used)


def schedule(m, peak):
    cert = tradeoff(m, peak)
    changed = set()
    yield changed.copy()
    for j in range(3, cert["odd_end"]+1, 2):
        changed.add(j)
        yield changed.copy()
    changed.update(range(cert["batch_start"], m+1))
    yield changed.copy()
    for j in range(m, 1, -1):
        if j not in changed:
            changed.add(j)
            yield changed.copy()


def check_witness(m, peak, cost):
    cert = tradeoff(m, peak)
    path = list(schedule(m, peak))
    require(not path[0] and path[-1] == set(range(2, m+1)), "wrong endpoints")
    edits = [(a < b, len(a ^ b)) for a, b in zip(path, path[1:])]
    require(all(v for v, _ in edits) and max(n for _, n in edits) == cert["batch"],
            "wrong step size")
    prices = [cost(s) for s in path]
    bound = limits(m)
    charges = [max(0, b-a) for a, b in zip(prices, prices[1:])]
    require(prices[0] == bound["start"] and prices[-1] == bound["end"] and
            max(prices)-prices[0] == sum(charges) == min(peak, bound["serial_peak"]),
            "wrong peak or total rise")
    if peak == 0:
        require(max(charges) == 0 and cert["batch"] == bound["nonincreasing_batch"],
                "wrong nonincreasing budget")
    if peak >= bound["serial_peak"]:
        require(cert["batch"] == 1 and max(charges) == bound["serial_largest_rise"],
                "wrong single step")


def crossing(costs, peak):
    """Minimum Hamming distance across the last bit at this level.

    A distance transform considers *all* pairs of states on opposite
    sides, independently of the formula for the bound. Intermediate
    positions in the transform only compute distance between two states.
    """
    size = len(costs)//2
    threshold = costs[0]+peak
    gap = [0 if x <= threshold else size+1 for x in costs[:size]]
    bit = 1
    while bit < size:
        for start in range(0, size, 2*bit):
            for x in range(start, start+bit):
                y = x+bit
                gap[x], gap[y] = min(gap[x], gap[y]+1), min(gap[y], gap[x]+1)
        bit *= 2
    return 1+min(d for d, c in zip(gap, costs[size:], strict=True) if c <= threshold)


def serial(costs):
    """Independent minima over direct orders on a finite cube."""
    best = [(0, 0, 0, 0)]
    for y in range(1, len(costs)):
        candidates = []
        bits = y
        while bits:
            b = bits & -bits
            bits ^= b
            x = y ^ b
            increase = max(0, costs[y]-costs[x])
            steps, total, edge, peak = best[x]
            candidates.append((steps+int(increase > 0), total+increase, max(edge, increase),
                               max(peak, costs[y]-costs[0])))
        best.append(tuple(map(min, zip(*candidates))))
    return best[-1]


def exhaustive(m):
    c = split_counts(m, 1)
    bound = limits(m)
    for mask, expected in enumerate(c):
        chosen = {j for j in range(2, m+1) if mask & (1 << (j-2))}
        require(levels(m, chosen) == expected, "state cost mismatch")
    for p in range(bound["serial_peak"]+1):
        require(crossing(c, p) == tradeoff(m, p)["batch"], "cut disagrees")
        check_witness(m, p, lambda s:c[sum(1 << (j-2) for j in s)])
    require(serial(c) == (bound["serial_rises"], bound["serial_uphill_sum"],
            bound["serial_largest_rise"], bound["serial_peak"]), "serial minima")
    for mode, key in ((False, "serial_largest_rise"), (True, "nonincreasing_batch")):
        require(optimize(c, mode)["value"] == bound[key], "reversible path mismatch")
    return dict(states=len(c), cost_sha256=sha(raw(c)), thresholds=bound["serial_peak"]+1)


def check():
    rng = random.Random(749201)
    table = []
    for m in (4, 8, 16, 32, 64, 128):
        result = limits(m)
        if m <= 16:
            result["exhaustive"] = exhaustive(m)
        else:
            for _ in range(64):
                s = {j for j in range(2, m+1) if rng.getrandbits(1)}
                require(literal(m, s) == levels(m, s), "large-block cost mismatch")
            for p in range(result["serial_peak"]+1):
                check_witness(m, p, lambda s:literal(m, s))
        order = [m-1, m, *range(m-2, 1, -1)]
        prices = [literal(m, set(order[:i])) for i in range(m)]
        require(sum(a < b for a, b in zip(prices, prices[1:])) == result["serial_rises"],
                "rise-count witness")
        result["frontier"] = [tradeoff(m, p) for p in range(result["serial_peak"]+1)]
        table.append(result)
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, help="one power-of-two block, compact certificate")
    p.add_argument("--peak", type=int, default=0)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--write", type=Path)
    g.add_argument("--check", type=Path)
    a = p.parse_args()
    if a.size is not None:
        require(not a.write and not a.check, "single-size mode does not use a table")
        print(raw(dict(bounds=limits(a.size), witness=tradeoff(a.size, a.peak))).decode())
    else:
        table = check()
        data = raw(table)+b"\n"
        if a.write:
            a.write.write_bytes(data)
        if a.check:
            require(data == a.check.read_bytes(), "different shift table")
        for x in table:
            print(x["size"], "serial peak", x["serial_peak"], "nonincreasing batch",
                  x["nonincreasing_batch"], "thresholds", len(x["frontier"]))
        print("table", sha(data))

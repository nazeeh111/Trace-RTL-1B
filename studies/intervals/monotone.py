"""Exact serial and reversible path checks on a small measured Boolean cube.

All costs and all differences are integers. A mask records which outputs
use the final predecessor. Every coordinate has exactly two possible
predecessors. Feasibility is a property of vertices. No surrogate is used.
"""
from itertools import permutations
from collections import deque
from heapq import heappop, heappush
import random


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def dimensions(c, ready):
    n = len(c).bit_length() - 1
    require(1 <= n <= 10 and len(c) == len(ready) == 1 << n, "cube dimensions")
    require(all(isinstance(x, int) and x >= 0 for x in c), "nonnegative integer costs")
    return n


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def direct(c, ready):
    """Count possible orders and minimize four costs independently."""
    dimensions(c, ready)
    ways = [0] * len(c)
    downhill = [0] * len(c)
    ways[0] = downhill[0] = int(ready[0])
    best = [None] * len(c)
    best[0] = (0, 0, 0, 0)
    for y in range(1, len(c)):
        if not ready[y]:
            continue
        for bit in bits(y):
            x = y ^ bit
            if not ways[x]:
                continue
            ways[y] += ways[x]
            gap = max(0, c[y] - c[x])
            if not gap:
                downhill[y] += downhill[x]
            rises, total, largest, peak = best[x]
            change = (rises + (gap > 0), total + gap, max(largest, gap),
                      max(peak, c[y] - c[0]))
            best[y] = change if best[y] is None else tuple(map(min, best[y], change))
    keys = ("rises", "total_up", "max_step", "peak_over_start")
    optimum = dict(zip(keys, best[-1], strict=True)) if ways[-1] else None
    return dict(feasible=ways[-1], nonincreasing=downhill[-1], minima=optimum)


def edge_costs(c, ready, batch):
    """A serial edge charges its rise. A nonincreasing batch charges its size."""
    n = dimensions(c, ready)
    for x, live in enumerate(ready):
        edges = []
        if live:
            if batch:
                edges = [(y, (x ^ y).bit_count()) for y, ok in enumerate(ready)
                         if ok and x != y and c[y] <= c[x]]
            else:
                for j in range(n):
                    y = x ^ (1 << j)
                    if ready[y]:
                        edges.append((y, max(0, c[y] - c[x])))
        yield edges


def reachable(edges, threshold, start):
    """Explore edges whose cost is strictly below threshold."""
    seen = {0} if start else set()
    queue = deque(seen)
    while queue:
        x = queue.popleft()
        for y, price in edges[x]:
            if y not in seen and (threshold is None or price < threshold):
                seen.add(y)
                queue.append(y)
    return sorted(seen)


def verify(c, ready, answer, batch=False):
    """Check an upper-bound path and a matching lower-bound cut."""
    edges = list(edge_costs(c, ready, batch))
    value = answer["value"]
    cut = answer["below"]
    require(cut == reachable(edges, value, ready[0]) and len(c)-1 not in cut,
            "unproved lower bound")
    path = answer["path"]
    if value is None:
        require(not path, "unexpected witness for a disconnected problem")
        return
    require(path and path[0] == 0 and path[-1] == len(c)-1 and
            len(set(path)) == len(path), "path endpoints or repeated state")
    steps = [dict(edges[x]).get(y) for x, y in zip(path, path[1:])]
    require(None not in steps and max(steps) == value, "invalid upper bound")


def minimax(c, ready, batch=False):
    """Dijkstra with max along a path and min across alternative paths."""
    edges = list(edge_costs(c, ready, batch))
    best = [None] * len(c)
    previous = [None] * len(c)
    todo = []
    if ready[0]:
        best[0] = 0
        todo.append((0, 0))
    while todo:
        cost, x = heappop(todo)
        if best[x] != cost:
            continue
        if x == len(c)-1:
            break
        for y, price in edges[x]:
            candidate = max(cost, price)
            if best[y] is None or candidate < best[y]:
                best[y] = candidate
                previous[y] = x
                heappush(todo, (candidate, y))
    value = best[-1]
    path = []
    x = len(c)-1 if value is not None else None
    while x is not None:
        path.append(x)
        x = previous[x]
    answer = dict(value=value, path=path[::-1], below=reachable(edges, value, ready[0]))
    verify(c, ready, answer, batch)
    return answer


def analyze(c, ready, left):
    """Separate endpoint utility, timing disconnects and necessary rises."""
    dimensions(c, ready)
    last = len(c)-1
    require(0 < left < last, "missing intermediate state")
    right = last ^ left
    endpoints = bool(ready[0] and ready[last])
    useful = bool(endpoints and c[last] < c[0])
    quartet = bool(endpoints and ready[left] and ready[right])
    reversal = bool(quartet and useful and c[0] < min(c[left], c[right]))
    orders = direct(c, ready)
    serial = minimax(c, ready)
    batch = minimax(c, ready, batch=True)
    delta = serial["value"]
    eligible = bool(useful and delta is not None)
    forced = bool(eligible and delta > 0)
    if orders["feasible"]:
        require(delta is not None and delta <= orders["minima"]["max_step"],
                "reversions cannot hurt")
    if useful:
        require(batch["value"] is not None and
                (batch["value"] == 1) == (delta == 0), "inconsistent batch result")
    return dict(endpoints=endpoints, useful=useful, quartet=quartet, reversal=reversal,
                eligible=eligible, forced=forced, robust=bool(forced and 100 * delta > c[0]),
                direct=orders, serial=serial, batch=batch)


def literal(c, ready):
    """Slow independent check by explicit permutation enumeration."""
    n = dimensions(c, ready)
    count = good = 0
    rows = []
    for order in permutations(range(n)):
        x = 0
        path = [0]
        for index in order:
            x |= 1 << index
            path.append(x)
        if not all(ready[v] for v in path):
            continue
        count += 1
        prices = [c[v] for v in path]
        uphill = [max(0, b-a) for a, b in zip(prices, prices[1:])]
        good += int(max(uphill) == 0)
        rows.append((sum(v > 0 for v in uphill), sum(uphill), max(uphill),
                     max(prices)-c[0]))
    return count, good, tuple(map(min, zip(*rows))) if rows else None


def test():
    rng = random.Random(71437)
    cases = 0
    for n in range(2, 8):
        for j in range(12):
            c = [rng.randrange(1, 90) for _ in range(1 << n)]
            ready = [rng.random() >= 0.2 for _ in c]
            if j % 3:
                ready[0] = ready[-1] = True
            v = analyze(c, ready, 1)
            d = v["direct"]
            minima = tuple(d["minima"].values()) if d["minima"] else None
            require((d["feasible"], d["nonincreasing"], minima) == literal(c, ready),
                    "permutation enumeration differs")
            cases += 1
    # A nonincreasing path may genuinely require an intermediate reversion.
    c = [100] * 32
    for i, mask in enumerate((0, 1, 3, 7, 6, 14, 30, 31)):
        c[mask] = 20-i
    v = analyze(c, [True]*32, 3)
    require(v["direct"]["nonincreasing"] == 0 and v["serial"]["value"] == 0,
            "reversion example")
    # A strict reversal at two complementary states need not be unavoidable.
    c = [10, 9, 15, 8, 16, 15, 16, 7]
    v = analyze(c, [True]*8, 2)
    require(v["reversal"] and not v["forced"], "avoidable example")
    v = analyze([10, 14, 13, 9], [True]*4, 1)
    require(v["forced"] and v["serial"]["value"] == 3 and v["batch"]["value"] == 2,
            "necessary rise")
    v = analyze([10, 14, 13, 9], [True, False, False, True], 1)
    require(v["useful"] and not v["eligible"] and v["batch"]["value"] == 2,
            "timing disconnect")
    print("permutation checks", cases, "plus reversible, avoidable, forced and disconnected cases")


if __name__ == "__main__":
    test()

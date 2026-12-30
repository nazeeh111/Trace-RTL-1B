"""Minimum simultaneous edits for the structural carry intervals in one block.

Every affected output can switch either way, any number of times. Search
all such states, including all detours through partially reverted programs.
Unchanged blocks contribute a constant and are omitted. Costs here are
counts of shared unanchored intervals, before any mapping.
"""
from collections import Counter, deque
from functools import lru_cache
from barrier_data import Path, raw, require, sha
import argparse


@lru_cache(None)
def resources(i, j):
    """One bit per possible interval inside the largest 16-output block."""
    if i == j:
        return 0
    k = i + (1 << ((j-i).bit_length()-1))
    return (1 << (16*(i-1)+j-1)) | resources(i, k-1) | resources(k, j)


def costs(size, offset):
    require(2 <= size <= 16 and 0 < offset < size, "unsupported block")
    inventories = [0]
    for j in range(2, size+1):
        old = resources(1, j)
        new = resources(min(offset+1, j), j)
        inventories = [s | old for s in inventories] + [s | new for s in inventories]
    return [t.bit_count() for t in inventories]


def search(c, edits, rise):
    """Reachability with a Hamming limit and a maximum permitted cost increase."""
    n = len(c)
    # Use the smaller of a Hamming ball and all admissible destination masks.
    flips = [x for x in range(1, n) if x.bit_count() <= edits]
    viable = [x for x in range(n) if rise or c[x] <= c[0]]
    queue = deque([0])
    previous = {0:None}
    while queue:
        x = queue.popleft()
        if x == n-1:
            path = []
            while x is not None:
                path.append(x)
                x = previous[x]
            return path[::-1], None
        if len(flips) <= len(viable):
            destinations = (x ^ y for y in flips)
        else:
            destinations = (y for y in viable if (x ^ y).bit_count() <= edits)
        for y in destinations:
            if y not in previous and c[y] <= c[x]+rise:
                previous[y] = x
                queue.append(y)
    return None, sorted(previous)


def optimize(c, batch):
    """Return an optimal path and all reachable states just below the optimum."""
    cut = None
    for budget in range(1 if batch else 0, len(c).bit_length() if batch else max(c)+1):
        edits, rise = (budget, 0) if batch else (1, budget)
        path, reachable = search(c, edits, rise)
        if path:
            require(path[0] == 0 and path[-1] == len(c)-1 and
                    all((x ^ y).bit_count() <= edits and c[y] <= c[x]+rise
                        for x, y in zip(path, path[1:])), "invalid witness")
            if cut is not None:
                # Check the cut independently without the neighbor optimization.
                excluded = set(range(len(c))) - set(cut)
                require(0 in cut and len(c)-1 in excluded, "invalid cut")
                for x in cut:
                    for y in excluded:
                        require((x ^ y).bit_count() > edits-int(batch) or
                                c[y] > c[x]+rise-int(not batch), "cut can be crossed")
            return dict(value=budget, path=path, levels=[c[x] for x in path], below=cut)
        cut = reachable
    raise ValueError("unable to reach final state")


def table(check=False):
    results = []
    for size, offsets in ((4, (1, 2, 3)), (8, (1, 3, 7)), (16, (1, 3, 5))):
        for delta in offsets:
            c = costs(size, delta)
            serial = optimize(c, False)
            batch = optimize(c, True)
            if check:
                from switch_barrier import inventory
                require(inventory(size, delta)[1] == c, "different structural costs")
                if size <= 8:
                    from monotone import minimax
                    for mode, result in ((False, serial), (True, batch)):
                        other = minimax(c, [True]*len(c), mode)
                        require(other["value"] == result["value"], "minimax disagreement")
            entry = dict(size=size, offset=delta, states=len(c), start=c[0], end=c[-1],
                         serial=serial, batch=batch, costs_sha256=sha(raw(c)))
            if delta == 1 and size >= 8:
                require(c[:4] == [c[0]]*4, "initial plateau")
                radius = Counter((x >> 2).bit_count() for x, v in enumerate(c)
                                 if x > 3 and v <= c[0])
                require(min(radius) == batch["value"] and batch["below"] == [0, 1, 2, 3],
                        "distance from the initial plateau")
                entry["distance_histogram"] = dict(radius)
            results.append(entry)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="also compare the pinned circuit code")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    rows = table(args.check)
    for r in rows:
        print(r["size"], r["offset"], r["start"], r["end"], r["serial"]["value"],
              r["batch"]["value"], r["batch"]["path"])
    if args.out:
        args.out.write_bytes(raw(rows)+b"\n")

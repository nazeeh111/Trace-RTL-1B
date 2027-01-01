"""Generate unrestricted predecessor programs and improve complete fanouts.

All predecessors from 0 to j-1 are legal at output j. The actor and the
mirror control share prices, conditional-expectation rounding, the exact
same local search and a ticket ordering function. Their only difference
is the initial distribution. They obtain no map or timing measurements.
"""
from block_optimizer import (
    Path, Prefix, RATES, atlas, design, direct, enumerate_all, estimate,
    lru_cache, mirror, np, order, price, proposal, require, rollout,
    sha, shape, tickets, time_metric, torch, code as optimizer,
)
from condition import Conditioner, code as conditioning
from collections import Counter
import argparse
import ctypes as C


ROUNDS = 4


def code():
    return sha(Path(__file__).read_bytes()+Path(__file__).with_suffix(".cpp").read_bytes()
               +(optimizer()+conditioning()).encode())


def trees(n, pred):
    jumps = torch.arange(1, n+1) - pred.reshape(-1, n)
    return [Prefix(tuple(x)) for x in jumps.tolist()]


class Rewire:
    """Search and record every intermediate assignment, one cell at a time."""
    def __init__(self, path):
        op = C.CDLL(str(path.resolve())).rewire
        op.restype = C.c_int
        op.argtypes = [C.c_int]*6 + [C.c_double] + [C.c_void_p]*14
        self.op = op

    def __call__(self, h, p, initial, fees, joint, rounds=ROUNDS):
        n = h.n
        k = len(fees)
        pred = initial.long().contiguous()
        require(1 <= rounds <= 10 and pred.shape == (k, n) and fees.shape == (k,),
                "initial shape")
        require(1 <= k <= 64 and h.route.shape == h.demand.shape and
                h.route.dtype == h.demand.dtype == torch.long, "menu")
        arrays = [t.detach().double().contiguous() for t in p.arrays()]
        require([v.shape for v in arrays] == [(1, h.r), (1,n,n), (1,), (1,n,n),
                 (1,n,n), (1,n+1), (1,)], "price shape")
        fees = fees.detach().double().contiguous()
        assignments = torch.empty((k, rounds+1, n), dtype=torch.long)
        bills = torch.empty((k, rounds+1, 2), dtype=torch.float64)
        events = torch.empty((k, rounds, 4), dtype=torch.long)
        args = [h.route, h.demand, *arrays, fees, pred, assignments, bills, events]
        require(all(t.device.type == "cpu" and t.is_contiguous() for t in args), "CPU buffers")
        status = self.op(n, h.r, len(h.route), k, rounds, int(joint), p.beta,
                         *(a.data_ptr() for a in args))
        require(status == 0, "rewire status "+str(status))
        totals = bills[..., 0]+fees[:, None]*bills[..., 1]
        require(torch.isfinite(bills).all() and (bills > 0).all()
                and (totals.diff(dim=1) <= 1.e-7).all(), "descent check")
        require(torch.equal(assignments[:,0], pred) and
                torch.equal((assignments[:,1:] != assignments[:,:-1]).sum(2), events[:,:,1]),
                "edit receipt")
        return assignments, bills, events


def predict(terms, ids, programs):
    vals = direct(terms.cut(ids), *design(terms.n, programs))
    return time_metric(*vals, terms.beta)


def seeds(terms, who, native):
    """Round arbitrary row distributions without the grouped atlas projection."""
    n = terms.n
    h = shape(n)
    p = price(terms)
    k = len(terms.fixed)
    scale = torch.tensor(RATES, dtype=torch.float64)*n
    ids = torch.arange(k).repeat_interleave(len(scale))
    batch = p.cut(ids)
    fees = scale.repeat(k)
    if who == "mirror":
        distributions = mirror(h, batch, fees, steps=5)
    else:
        with torch.no_grad():
            distributions = who(h, batch, fees)[-1]
    h.verify(distributions)
    ready = []
    for j, block in enumerate(distributions.split(len(scale))):
        unit = p.cut(torch.tensor([j]))
        vertex, track = native(h, unit, block, scale)
        ready.append((unit, vertex.argmax(2), scale, track))
    require(len(ready) == k, "missing cell")
    return ready


def sweep(terms, initial, solver, joint):
    h = shape(terms.n)
    pool = []
    stats = Counter()
    for j, (p, start, fees, track) in enumerate(initial):
        ids, bills, moves = solver(h, p, start, fees, joint)
        schedules = trees(h.n, ids)
        # Independent tensor recurrence and interval incidence for every path.
        examples = torch.full((len(schedules),), j, dtype=torch.long)
        expected = predict(terms, examples, schedules).reshape_as(bills)
        costs = bills[:,:,0]+fees[:,None]*bills[:,:,1]
        require((expected-bills).abs().max() < 1.e-7 and
                (track[:,-1]-costs[:,0]).abs().max() < 1.e-7, "inconsistent prices")
        changed = moves[:,:,1]
        stats.update(trials=len(start), accepted=int((changed > 0).sum()),
                     examined=int(moves[:,:,3].sum()), joint=int((changed > 1).sum()),
                     redirects=int((moves[:,:,0] == 2).sum()),
                     runs=int((moves[:,:,0] == 3).sum()),
                     costly_in_isolation=int(((changed > 1) & (changed == moves[:,:,2])).sum()),
                     initial_drop=float((track[:,0]-track[:,-1]).sum()),
                     post_drop=float((costs[:,0]-costs[:,-1]).sum()))
        pool.append((schedules, bills.reshape(-1,2).numpy()))
    if not joint:
        require(stats["joint"] == 0, "nonlocal edit")
    return pool, dict(stats)


@lru_cache(None)
def registered(n):
    return frozenset(atlas(n)[1])


def select(pool, labels, conditioned=False, novel=False):
    """Rank the generated programs. The optional off-atlas diagnostic uses one ticket."""
    values = np.stack([cost for _, cost in pool])
    n = pool[0][0][0].n
    unique = np.zeros(values.shape[:2], bool)
    off = np.zeros_like(unique)
    for i, (programs, _) in enumerate(pool):
        seen = set()
        for j, tree in enumerate(programs):
            if (conditioned and j % (ROUNDS+1)) or tree in seen:
                continue
            seen.add(tree)
            unique[i,j] = True
            off[i,j] = tree not in registered(n)
    active = off if novel and off.any() else unique
    positions = order(values, active, labels)
    if novel:
        positions = positions[:1]
    result = [proposal(i, pool[i][0][j], values[i,j]) for i,j in positions]
    return result, dict(generated=int(unique.sum()), off_atlas=int(off.sum()),
                       fallback=bool(novel and not off.any()))


def methods(terms, prior, actor, labels, native, solver):
    """Yield independent arms. The common-reference program is supplied by the caller."""
    initial = seeds(terms, actor, native)
    active, stats = sweep(terms, initial, solver, True)
    for tag, raw, outside in (("generated", False, False), ("conditioned", True, False),
                              ("new_actor", False, True)):
        offers, count = select(active, labels, raw, outside)
        yield tag, offers, dict(count, **(stats if tag == "generated" else {}))
    local, stats = sweep(terms, initial, solver, False)
    offers, count = select(local, labels)
    yield "singles", offers, dict(count, **stats)
    for name, costs in (("mirror", terms), ("analytic", prior)):
        seed = seeds(costs, "mirror", native)
        pool, stats = sweep(costs, seed, solver, True)
        offers, count = select(pool, labels)
        yield name, offers, dict(count, **stats)
        if name == "mirror":
            offers, count = select(pool, labels, novel=True)
            yield "new_mirror", offers, count
    # These references are the registered grouped actor and its exact price scan.
    grid = enumerate_all(terms, False)
    keep, note = rollout(terms, grid, actor)
    yield "blocked", tickets(terms.n, grid.numpy(), keep, labels), note
    yield "grid", tickets(terms.n, grid.numpy(), np.ones_like(keep), labels), {}


def literal(current, joint):
    """Reference move enumeration using tuples and explicit assignment changes."""
    n = len(current)
    for j in range(1, n):
        for i in range(j+1):
            yield current[:j]+(i,)+current[j+1:]
    if joint:
        for old in range(n):
            if current.count(old) < 2:
                continue
            for dest in range(n):
                if dest != old:
                    yield tuple(dest if x == old and j >= dest else x
                                for j, x in enumerate(current))
        for base in range(n-1):
            for end in range(base+2, n+1):
                yield current[:base]+(base,)*(end-base)+current[end:]


def check(native, solver):
    from block_price import Surface
    from interval_actor import Actor
    from expectation import round_plan
    torch.manual_seed(717395)
    torch.set_num_threads(1)
    actor = Actor().eval()
    prices = Surface().eval()
    observations = examined = 0
    for n in (11, 15, 23, 31):
        inp = (torch.rand(1,9), torch.rand(1,n+1,12), torch.tensor([20.*n]),
               torch.rand(1,27,44), torch.full((1,27),20.*n/27))
        with torch.no_grad():
            terms = prices(inp)
        h = shape(n)
        for who in (actor, "mirror"):
            ready = seeds(terms, who, native)
            p, initial, fees, _ = ready[0]
            repeated = p.cut(torch.zeros(len(fees), dtype=torch.long))
            with torch.no_grad():
                v = (mirror(h, repeated, fees, steps=5) if who == "mirror" else
                     actor(h, repeated, fees)[-1])
            require(torch.equal(initial, round_plan(h, repeated, v, fees, True).argmax(2)),
                    "conditional rounding mismatch")
            for joint in (False, True):
                pool, stats = sweep(terms, ready, solver, joint)
                examined += stats["examined"]
                select(pool, [0])
            # Check one complete neighborhood with preselected fees. The C++
            # enumeration is cross-checked against direct tensor circuit prices.
            t = n % len(fees)
            chosen = initial[t].tolist()
            if who == "mirror":
                chosen = [max(0, j-3) for j in range(n)]
            cur = tuple(chosen)
            fixed = torch.tensor([chosen])
            fee = fees[t:t+1]
            for joint in (False, True):
                results, costs, event = solver(h, p, fixed, fee, joint, 1)
                options = [cur]+[q for q in literal(cur, joint) if q != cur]
                require(event[0,0,3] == len(options)-1, "neighborhood count")
                candidates = trees(n, torch.tensor(options))
                ids = torch.zeros(len(candidates), dtype=torch.long)
                bills = predict(terms, ids, candidates)
                y = bills[:,0]+fee*bills[:,1]
                pos = 0
                for i, val in enumerate(y.tolist()):
                    if val+1.e-9 < float(y[pos]):
                        pos = i
                require(tuple(results[0,-1].tolist()) == options[pos] and
                        (bills[pos]-costs[0,-1]).abs().max() < 1.e-7, "best neighbor")
                observations += len(y)
    print("literal candidates", observations, "priced successors", examined)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", type=Path)
    parser.add_argument("rewire", type=Path)
    args = parser.parse_args()
    check(Conditioner(args.condition), Rewire(args.rewire))

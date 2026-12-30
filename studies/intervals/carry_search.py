"""Generate and inspect prefix programs without calling a mapper.

The model predicts additive area for the union of demanded intervals
and a log-sum-exp delay. A nonnegative timing price trades the two. The
rounding guarantee applies only to this predicted scalar objective.
"""
from interval_actor import (
    Actor, Bypass, Price, initialize, load, load_actor, menu, metric, mirror,
    origin, pack, round_plan, torch, code as actor_code,
)
from collect_spans import (
    Path, base, cpu, normalize, require, sha, raw, trace, rebuild, Counter,
    np, math, random, defaultdict, dataclass, argparse, json,
)
from allocate import schedule
from condition import Conditioner, code as kernel_code

# Equivalent area per nanosecond, scaled by the number of decisions.
FEES = (0., .125, .25, .43, .62, .85, 1.13, 1.6, 2.25, 3.25, 4.75, 7., 10.)


def code():
    return sha(Path(__file__).read_bytes() + (actor_code()+kernel_code()).encode())


def descriptor(tree):
    graph = tree.graph()
    count = sum(d - 1 for d in tree.jump)
    extra = len(graph) - tree.n
    edits = sum(d != 1 for d in tree.jump)
    require(0 <= extra <= count, 'bad resource accounting')
    return dict(edits=edits, extra=extra, reuse=count-extra)


@dataclass(frozen=True)
class Choice:
    tree: Bypass
    area: float
    delay: float
    fee: float
    drop: float

    def record(self):
        return dict(tree=normalize(self.tree), area=self.area, delay=self.delay,
                    fee=self.fee, drop=self.drop, **descriptor(self.tree))


def propose(h, price, fee, writer, separate=False):
    if writer == 'mirror':
        return mirror(h, price, fee, steps=5, separate=separate)
    if writer == 'neutral':
        return origin(h, price, fee).softmax(-1)
    require(isinstance(writer, Actor) and writer.cfg['steps'] == 5, 'unexpected writer')
    with torch.no_grad():
        return writer(h, price, fee, separate)[-1]


def evaluate(h, cost, trees, separate=False):
    x = h.table(trees)
    with torch.no_grad():
        out = cost.cut(torch.zeros(len(trees), dtype=torch.long)).evaluate(h, x, separate)
    return list(zip(*(v.tolist() for v in out), strict=True))


def rounded(h, price, fees, writer, separate=False, native=None):
    """One audited conditional-expectation descent per fee."""
    require(len(price.initial) == 1, 'one task at a time')
    batch = price.cut(torch.zeros(len(fees), dtype=torch.long))
    p = propose(h, batch, fees, writer, separate).detach().double()
    before = metric(h, batch, p, fees, separate)
    if native:
        fixed, history = native(h, price, p, fees, separate)
        require((before-history[:,0]).abs().max()<1.e-7, 'initial conditioning score')
    else:
        fixed = round_plan(h, batch, p, fees, check=True, separate=separate)
    trees = h.materialize(fixed)
    require(torch.equal(h.table(trees), fixed), 'round-trip error')
    area, delay = batch.evaluate(h, fixed, separate)
    if native:
        require((area+fees*delay-history[:,-1]).abs().max()<1.e-7, 'final conditioning score')
    drop = before - (area + fees*delay)
    require(bool(torch.isfinite(drop).all() and (drop >= -1.e-7).all()), 'bad rounding')
    return [Choice(*row) for row in zip(trees, area.tolist(), delay.tolist(),
                                          fees.tolist(), drop.tolist(), strict=True)]


def generate(anchor, predictor, writer, separate=False, shapes=(0, 1, 2, 3), rates=FEES, native=None):
    n = len(anchor['pins']) - 1
    fees = torch.tensor(rates, dtype=torch.float64)*n
    stats = Counter()
    pool = {}
    costs = {}
    data = pack([anchor])
    for shape in shapes:
        h = menu(n, shape)
        with torch.no_grad():
            price = initialize(h, data, predictor, 0)
        costs[shape] = price
        drafts = rounded(h, price, fees, writer, separate, native)
        for x in drafts:
            stats.update(trials=1, lower=int(x.drop > 1.e-7), drop=x.drop,
                         increased=int(x.drop < -1.e-7))
            key = raw(schedule(x.tree))
            # Identical wiring may have several shape descriptions. Use
            # first occurrence, never the luckiest predicted duplicate.
            pool.setdefault(key, x)
    stats.update(plans=len(pool), shared=sum(descriptor(x.tree)['reuse'] > 0
                                             for x in pool.values()))
    return list(pool.values()), costs, dict(stats)


def score(x, cutoff=1.84):
    gap = max(0., x.delay-cutoff)
    return x.area*(1. + gap*gap*2.4 + .8*max(0., x.delay-1.98))


def line(n):
    return Bypass((1,)*n, 0)


def ticket_list(pool, costs, separate=False):
    """Budget two active edits and a ripple fallback.

    The first ticket seeks low area with a 160 ps safety margin. The
    second asks for a larger timing margin. No mapping label enters here.
    """
    n = pool[0].tree.n
    anchor = line(n)
    active = [x for x in pool if x.tree.jump != anchor.jump]
    if not active:
        # The policy can choose to abstain entirely.
        selected = []
    else:
        first = min(active, key=score)
        selected = [first]
        rest = [x for x in active if x is not first]
        if rest:
            target = min(1.65, first.delay*.92)
            selected.append(min(rest, key=lambda x: score(x, target)))
    h = menu(n, 0)
    area, delay = evaluate(h, costs[0], [anchor], separate)[0]
    return selected + [Choice(anchor, area, delay, 0., 0.)]


def search(anchor, predictor, writer, separate=False, native=None):
    pool, costs, stats = generate(anchor, predictor, writer, separate, native=native)
    return ticket_list(pool, costs, separate), stats


def example(a):
    """Inspect only the fit subset of the original collection."""
    import sqlite3
    import zlib
    torch.set_num_threads(1)
    db = sqlite3.connect(a.data.resolve().as_uri()+'?mode=ro', uri=True)
    cfg = json.loads(db.execute('select config from header').fetchone()[0])
    require(cfg['part']=='train' and cfg['start']==3200 and cfg['end']==3456, 'data split')
    cases = {}
    for idx, item in db.execute('select idx,item from attempts order by idx'):
        if (idx-3200)%5 == 0:
            continue
        z = json.loads(zlib.decompress(item))
        r = z['anchor']
        cases.setdefault((len(r['pins']), r['encoding']), z)
    native = Conditioner(a.native) if a.native else None
    prices = load(a.model)[0]
    actor = load_actor(a.actor)[0]
    for k, z in sorted(cases.items()):
        obs = z['metrics'][z['anchor']['anchor']]
        print(k, 'ripple', obs['area'], 2-obs['slack'], flush=True)
        for name, p, method in [('actor', prices, actor), ('mirror', prices, 'mirror'),
                                ('analytic', None, 'mirror')]:
            t = cpu()
            pool, costs, stats = generate(z['anchor'], p, method, native=native)
            selected = ticket_list(pool, costs)
            print(name, stats, round(cpu()-t, 3), flush=True)
            print([(round(x.area, 2), round(x.delay, 3), round(x.fee, 1),
                    x.tree.shape, [f'{i}:{d}' for i,d in enumerate(x.tree.jump, 1) if d>1])
                   for x in selected], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('data','model','actor'):
        p.add_argument(k, type=Path)
    p.add_argument('--native', type=Path)
    example(p.parse_args())

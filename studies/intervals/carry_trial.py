"""Compare fixed-cell prefix writers on unseen synthetic TRAIN rows.

Every method submits at most three graphs. Freeze the complete list
before invoking ABC. Equal graph hashes across methods share the mapping
measurement, but never charge another method for proposal time. Keep raw
observations for late and failed circuits. The RTL subset is fixed by
row number before planning.
"""
from carry_search import (
    Bypass, Conditioner, Path, argparse, base, code as search_code, cpu, defaultdict, json,
    line, load, load_actor, math, normalize, np, random, raw, rebuild, require,
    search, sha, torch, trace, Counter,
)
from collect_spans import (
    cell, db_open, gc, lab, library, outcome, read, resource, restore, stamp,
    time, validate, zlib,
)
from allocate import proposals, assess, record
from interval_actor import save_actor
from audit import setup, implement, aig, compare
import tempfile
import subprocess


def code():
    return sha(Path(__file__).read_bytes() + search_code().encode())


def classic(b, w):
    """Run-length dynamic programming with actual AIG evaluation.

    The DP considers every feasible number of additional nodes. Compare
    its proposals and three standard parallel-prefix trees by gate count,
    with a soft penalty for excessive logic depth. Then select a second
    point near the fast end of the measured depth frontier.
    """
    n = w-1
    ripple = base(n, 'linear')
    g, pins = record(b, w, ripple)
    field = assess(None, [(g, pins)], 'proxy')[0]
    trees = [base(n, tag) for tag in ('bk', 'sk', 'ks')]
    for h, _ in proposals(field, limit=n, peak=8):
        trees.extend(Bypass(h.jump, s) for s in range(4))
    lookup = {}
    for t in trees:
        candidate = b.graph(w, t)
        lookup.setdefault(sha(candidate.binary()), (t, *candidate.score()))
    points = list(lookup.values())
    # Approximately 25 ps per gate and 200 ps for I/O in this heuristic.
    merit = lambda a, d: (a*(1+max(0., .025*d+.20-1.84)**2*2.4), d, a)
    x = min(points, key=lambda p: merit(*p[1:]))
    fast = [p for p in points if p is not x]
    y = min(fast, key=lambda p: (p[1]*(1+max(0., p[2]/x[2]-.72)**2*2), p[2]))
    return [x[0], y[0], ripple], dict(trees=len(trees), distinct=len(points))


def conventional(b, w, name):
    n = w-1
    if name == 'dynamic':
        return classic(b, w)
    if name == 'standard':
        return [base(n, k) for k in ('bk', 'sk', 'linear')], {}
    require(name == 'uniform', 'unknown classical arm')
    # One middle bypass, then a regular four-bit block design.
    taps = [1]*n
    taps[n//2] = min(5, n//2)
    stride = [4 if j%4==0 else 1 for j in range(1, n+1)]
    return [Bypass(tuple(taps)), Bypass(tuple(stride)), line(n)], {}


def models(folder):
    sources = {loss: folder/loss/'int8.safetensors'
               for loss in ('joint', 'shuffle', 'separate', 'absolute')}
    sources.update(actor=folder/'actor/int8.safetensors',
                   cold=folder.parent/'actor66/initial.safetensors')
    networks = {}
    ids = {}
    panels = []
    for name, path in sources.items():
        f = load_actor if name in ('actor', 'cold') else load
        net, info = f(path)
        ids[name] = sha(path.read_bytes())
        if name == 'cold':
            require(info['training']['epoch'] == -1, 'cold actor was trained')
            # Match signed arithmetic as well as layer dimensions.
            with tempfile.TemporaryDirectory(prefix='cold-') as tmp:
                dest = Path(tmp)/'initial.safetensors'
                save_actor(dest, net, info['training'], int8=True)
                net, info = load_actor(dest)
                ids['cold_int8'] = sha(dest.read_bytes())
        require(info['precision']=='int8', 'inference precision')
        networks[name] = net
        if name == 'actor':
            cfg = info['training']['config']
            require(cfg['price']==ids['joint'], 'actor price mismatch')
            panels.append(cfg['panel']['panel'])
        if name in ('actor', 'cold'):
            continue
        cfg = info['training']['config']
        panel = cfg['panel']
        panels.append(panel['panel'])
        require(cfg['loss'] == name and panel['parents']==256 and
                panel['cfg']['part']=='train' and panel['cfg']['start']==3200 and
                panel['cfg']['end']==3456, 'foreign fitting bank')
    require(len(set(panels))==1, 'different fitting parents')
    actor = networks['actor']
    require(actor.cfg==networks['cold'].cfg, 'actor architecture mismatch')
    joint = networks['joint']
    specs = dict(actor=(joint, actor, False), mirror=(joint, 'mirror', False),
                 neutral=(joint, 'neutral', False), cold=(joint, networks['cold'], False),
                 shuffled=(networks['shuffle'], actor, False),
                 separate=(networks['separate'], actor, True),
                 absolute=(networks['absolute'], actor, False),
                 analytic=(None, 'mirror', False), analytic_actor=(None, actor, False))
    return specs, ids


def prepare(row, lib):
    values = restore(row)
    k = random.Random('carry.cell.1/'+row['digest']).randrange(3)
    b, note = cell(values, row['width'], lib, 'free', k)
    return values, b, sha(raw(note))


def plan(row, lib, specs, native=None):
    t = cpu()
    w = row['width']
    values, b, body = prepare(row, lib)
    anchor = trace(b, w)
    shared = cpu()-t
    offers = {}
    costs = {}
    diagnostics = {}
    for tag in ['standard', 'uniform', 'dynamic', *specs]:
        tick = cpu()
        if tag in specs:
            selected, stats = search(anchor, *specs[tag], native=native)
            entries = [x.record() for x in selected]
        else:
            trees, stats = conventional(b, w, tag)
            entries = [dict(tree=normalize(h)) for h in trees]
        picked = {}
        for e in entries:
            g = b.graph(w, rebuild(w, e['tree']))
            digest = sha(g.binary())
            picked.setdefault(digest, dict(e, graph=digest, score=g.score()))
        offers[tag] = list(picked.values())
        require(1 <= len(picked) <= 3 and anchor['anchor'] in picked, 'proposal cap')
        diagnostics[tag] = stats
        costs[tag] = cpu()-tick
    return dict(parent=row['digest'], width=w, encoding=b.encoding, body=body,
                anchor=anchor['anchor'], offers=offers, seal=sha(raw(offers)),
                diagnostics=diagnostics, shared=shared, costs=costs, cpu=cpu()-t)


def reconstruct(row, lib, plan):
    values, b, body = prepare(row, lib)
    w = row['width']
    require(plan['parent']==row['digest'] and plan['width']==w and
            plan['body']==body and plan['seal']==sha(raw(plan['offers'])), 'different plan')
    pool = {}
    for entries in plan['offers'].values():
        require(1 <= len(entries) <= 3, 'budget')
        for e in entries:
            g = b.graph(w, rebuild(w, e['tree']))
            h = sha(g.binary())
            require(h==e['graph'] and raw(g.score())==raw(e['score']), 'different implementation')
            pool[h] = g
    require(sha(b.graph(w, line(w-1)).binary()) == plan['anchor'], 'wrong anchor')
    return values, pool


def mapped_rtl(spec, graph):
    """ABC CEC against the BDD-checked ripple before and after synthesis."""
    t = cpu()
    text = lab.verilog(graph)
    with tempfile.TemporaryDirectory(prefix='carry-') as tmp:
        d = Path(tmp)/'mapped'
        setup(d)
        (d/'spec.v').write_bytes(spec)
        (d/'candidate.v').write_bytes(text)
        try:
            aig(d, 'spec', 'top')
            aig(d, 'candidate', 'top')
            compare(d, 'candidate')
            result = implement(d, 'candidate', 'top', style='abc', prove=True)
            require(result['cec'], 'no proof')
            proofs = [sha((d/(name+'cec.log')).read_bytes())
                      for name in ('candidate','candidate_mapped')]
            return dict(result, spec=sha(spec), candidate=sha(text), evidence=proofs, cpu=cpu()-t)
        except (ArithmeticError, ValueError, subprocess.TimeoutExpired) as e:
            return dict(error=type(e).__name__, candidate=sha(text), cpu=cpu()-t)


def verify(row, lib, plan, rtl):
    t = cpu()
    values, pool = reconstruct(row, lib, plan)
    high = validate(values, row['width'], pool)
    proof = cpu()-t
    tick = cpu()
    # Sorting the receipt removes worker completion order from the batches.
    metrics = outcome({h:pool[h] for h in sorted(pool)})
    direct = cpu()-tick
    tick = cpu()
    source = lab.verilog(pool[plan['anchor']])
    emitted = {h:mapped_rtl(source, pool[h]) for h in sorted(pool)} if rtl else {}
    return dict(plan=plan, symbolic=high, metrics=metrics, rtl=emitted,
                proof=proof, map_cpu=direct, rtl_cpu=cpu()-tick, verify_cpu=cpu()-t)


def open_db(path, cfg):
    db = db_open(path, cfg)
    with db:
        db.execute('create table if not exists plans (idx integer primary key, item blob)')
    return db


def sealed(db, i, make):
    prior = db.execute('select item from plans where idx=?', (i,)).fetchone()
    if not prior:
        rec = make()
        require(rec['cpu'] < 180., 'proposal CPU budget across methods')
        with db:
            db.execute('insert into plans values(?,?)', (i, zlib.compress(raw(rec), 5)))
        return rec
    return json.loads(zlib.decompress(prior[0]))


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = cpu()
    wall = time.monotonic()
    book = read(a.book)
    lib = library()
    specs, ids = models(a.folder)
    native = Conditioner(a.native) if a.native else None
    cfg = dict(engine=code(), book=sha(raw(book)), technology=stamp(),
               weights=ids, native=bool(native), start=a.start, end=a.end, fold='train',
               rtl_every=a.rtl_every, cap=3, proposal_seconds=180)
    db = open_db(a.out, cfg)
    initial = cpu()-start
    print('setup', sha(raw(cfg)), round(initial, 4), flush=True)
    totals = Counter()
    for i in range(a.start+a.lane, a.end, a.stride):
        row = book['parts']['train'][i]
        key = row['digest'], 'train', i
        if db.execute('select 1 from attempts where parent=?', (key[0],)).fetchone():
            continue
        record = sealed(db, i, lambda: plan(row, lib, specs, native))
        require(record['cpu']+initial < 180., 'proposal budget with cold start')
        use_rtl = a.rtl_every > 0 and (i-a.start)%a.rtl_every == 0
        item = verify(row, lib, record, use_rtl)
        item.update(index=i, setup=initial, peak=resource.getrusage(0).ru_maxrss)
        with db:
            db.execute('insert into attempts values(?,?,?,?)', (*key, zlib.compress(raw(item), 5)))
        totals.update(n=1, mapped=len(item['metrics']), rtl=len(item['rtl']),
                      errors=sum('area' not in m for q in ('metrics','rtl') for m in item[q].values()))
        print(i, dict(totals), *(round(x,3) for x in [record['cpu'], item['proof'],
              item['map_cpu'], item['rtl_cpu'], cpu()-start, time.monotonic()-wall]),
              item['peak'], flush=True)
        gc.collect()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('book', 'folder', 'out'):
        p.add_argument(k, type=Path)
    for k,v in dict(start=3584, end=3712, rtl_every=8, lane=0, stride=1).items():
        p.add_argument('--'+k, type=int, default=v)
    p.add_argument('--native', type=Path)
    a = p.parse_args()
    require(3456 <= a.start < a.end <= 3800 and 0 <= a.lane < a.stride
            and a.rtl_every >= 0, 'train window')
    run(a)

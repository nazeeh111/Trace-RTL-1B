"""Measure cell choice and synchronized prefix edits on fitting donors.

Each parent contributes the same three carry encodings. At most two
different cell implementations per encoding are selected by AIG size.
The common line, Sklansky and a randomized shift reveal timing tradeoffs.
For one independently chosen cell, evaluate both partial moves and their
union, including the unpromising intermediate graphs.
"""
from block_moves import (
    Prefix, groups, program, classical, canonical, four, check, code as geometry,
)
from collect_spans import (
    Path, argparse, cpu, db_open, gc, json, library, outcome, raw, read, require,
    restore, sha, stamp, time, trace, validate, random, Counter, resource, torch,
    zlib, algebra,
)


def code():
    return sha(Path(__file__).read_bytes()+geometry().encode())


def identity(b):
    return sha(raw([b.encoding,b.cols,b.gate,b.initial,b.enable,b.terminal,b.witness]))


def choices(values, w, lib):
    ops = [()]+[(j,) for j in range(len(algebra.GATES))]
    line = classical(w-1,'linear')
    for enc in range(3):
        t = algebra.contract(values, 'free', enc, lib)
        roots = algebra.gate_seeds(t, ops, w, 12)
        require(bool(roots), 'empty encoding')
        b, _ = min(roots[:6], key=lambda item:item[1]['proxy'])
        yield (enc,0), b
        h = sha(b.graph(w,line).binary())
        alt = sorted(roots, key=lambda item:item[1]['proxy'])
        for u,_ in alt:
            if sha(u.graph(w,line).binary()) != h:
                yield (enc,1), u
                break


def anchor_record(b, w):
    features = trace(b,w)
    g = b.graph(w,classical(w-1,'linear'))
    require(features['anchor']==sha(g.binary()), 'trace')
    return dict(trace=features, gates=g.gates[g.n+1:], out=g.out,
                inputs=g.n, identity=identity(b))


def sample(n, r):
    for _ in range(50):
        offsets = tuple(r.randrange(stop-start) for start,stop in groups(n))
        h = program(n,offsets)
        if h not in (classical(n,'linear'),classical(n,'sk'),program(n,canonical(n))):
            return h
    raise ValueError('no distinct offsets')


def gather(row, lib):
    start = cpu()
    values = restore(row)
    w = row['width']
    n = w-1
    subject = random.Random('carry.cell.1/'+row['digest']).randrange(3)
    rng = random.Random('carry.release.1/'+row['digest'])
    pool = {}
    cells = []
    for (enc,idx), b in choices(values,w,lib):
        rec = anchor_record(b,w)
        arms = dict(line=classical(n,'linear'), root=classical(n,'sk'), offset=sample(n,rng))
        if idx==0 and enc==subject:
            arms.update(four(n,canonical(n)), brent=classical(n,'bk'))
        def record(tree):
            g = b.graph(w,tree)
            h = sha(g.binary())
            pool[h] = g
            return dict(jump=tree.jump, graph=h, score=g.score(), **tree.description())
        plans = {tag:record(h) for tag,h in arms.items()}
        require(rec['trace']['anchor']==plans['line']['graph'], 'root mismatch')
        cells.append(dict(rec, encoding=enc, ordinal=idx, plans=plans))
    require(sum('both' in x['plans'] for x in cells)==1, 'paired observations')
    prep = cpu()-start
    t = cpu()
    high = validate(values,w,pool)
    proof = cpu()-t
    t = cpu()
    metrics = outcome({k:pool[k] for k in sorted(pool)})
    return dict(parent=row['digest'], width=w, cells=cells, metrics=metrics, seal=sha(raw(cells)),
                symbolic=high, plan_cpu=prep, proof=proof, mapping=cpu()-t,
                cpu=cpu()-start, peak=resource.getrusage(0).ru_maxrss)


def run(a):
    torch.set_num_threads(1)
    check()
    start = cpu()
    wall = time.monotonic()
    book = read(a.book)
    lib = library()
    cfg = dict(engine=code(), technology=stamp(), data=sha(raw(book)), fold='train',
               start=3200, end=3456)
    db = db_open(a.out, cfg)
    z = Counter()
    print('settings',sha(raw(cfg)),flush=True)
    for i in range(cfg['start']+a.lane,a.until,a.stride):
        row = book['parts']['train'][i]
        key = (row['digest'],'train',i)
        if db.execute('select 1 from attempts where parent=?',(key[0],)).fetchone():
            continue
        item = gather(row,lib)
        with db:
            db.execute('insert into attempts values(?,?,?,?)',
                       (*key,zlib.compress(raw(item),6)))
        z.update(parents=1,cells=len(item['cells']),graphs=len(item['metrics']),
                 failed=sum('area' not in v for v in item['metrics'].values()))
        print(i,dict(z),round(cpu()-start,3),round(time.monotonic()-wall,3),
              item['peak'],flush=True)
        gc.collect()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('book',type=Path)
    p.add_argument('out',type=Path)
    for k,v in dict(lane=0,stride=1,until=3456).items():
        p.add_argument('--'+k,type=int,default=v)
    a = p.parse_args()
    require(0 <= a.lane < a.stride and 3200 < a.until <= 3456, 'collection window')
    run(a)

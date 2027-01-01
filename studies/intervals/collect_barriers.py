"""Measure the complete seven-output cube on preselected fitting parents.

Run the direct AIG stage first, then append the three specified RTL cubes.
The SQLite journal can resume after each direct parent or emitted circuit.
No model or policy is trained, invoked or adjusted by this measurement.
"""
from barrier_data import (
    PUBLIC_BOOK, RTL, STATES, Path, config, counts, eligible, json, raw, require,
    sha, wiring,
)
from carry_trial import (
    argparse, cpu, db_open, gc, lab, library, mapped_rtl, outcome, prepare, read,
    resource, stamp, time, torch, validate, zlib, code as instrument_code,
)
from journeys import Prefix, classical, paths, code as grammar_code
import barrier_data


def code():
    return sha(Path(__file__).read_bytes() + Path(barrier_data.__file__).read_bytes()
               + (grammar_code()+instrument_code()).encode())


def geometry():
    trees = [Prefix(wiring(mask)) for mask in range(STATES)]
    require(trees[0] == classical(15, "sk"), "root")
    choices = paths(15)
    masks = [trees.index(move.first) for move in choices]
    require(len(masks) == 2 and masks[0] ^ masks[1] == STATES-1, "complementary moves")
    for i, move in enumerate(choices):
        require(any(t.final == trees[-1] and t.other == trees[masks[1-i]]
                    for t in move.continuations), "unreachable endpoint")
    require(counts() == [len(t.inventory()) for t in trees], "interval accounting")
    return trees, masks


def render(index, row, encoding, lib, trees, masks):
    values, body, name = prepare(row, lib)
    require(row["width"] == 16 and body.encoding == encoding, "foreign cell")
    line = body.graph(16, classical(15, "linear"))
    anchor = sha(line.binary())
    pool = {}
    addresses = []
    for tree in trees:
        graph = body.graph(16, tree)
        h = sha(graph.binary())
        pool[h] = graph
        addresses.append(h)
    nodes = validate(values, 16, {anchor:line, **pool})
    require(nodes > 0, "symbolic verification")
    info = dict(index=index, parent=row["digest"], encoding=encoding, body=name,
                partials=masks, anchor=anchor, graphs=addresses)
    return info, pool, line, nodes


def direct(db, info, pool, nodes, prep):
    index = info["index"]
    started = cpu()
    seal = sha(raw(info))
    with db:
        db.execute("insert or ignore into commitments values(?,?)", (index, seal))
        require(db.execute("select seal from commitments where idx=?", (index,)).fetchone()
                == (seal,), "different state cube")
    metrics = outcome({h:pool[h] for h in sorted(pool)})
    require(set(metrics) == set(pool), "missing measurements")
    item = dict(geometry=info, seal=seal, nodes=nodes, metrics=metrics,
                prep=prep, mapping=cpu()-started, peak=resource.getrusage(0).ru_maxrss)
    with db:
        db.execute("insert into attempts values(?,?,?,?)",
                   (info["parent"], "train", index, zlib.compress(raw(item), 6)))
    return metrics


def emit(db, info, pool, line):
    index = info["index"]
    item = db.execute("select item from attempts where idx=?", (index,)).fetchone()
    require(item and json.loads(zlib.decompress(item[0]))["geometry"] == info,
            "missing or different direct parent")
    spec = lab.verilog(line)
    labels = {}
    for i, h in enumerate(sorted(pool), 1):
        row = db.execute("select label from emitted where idx=? and graph=?", (index, h)).fetchone()
        if row:
            result = json.loads(row[0])
        else:
            result = mapped_rtl(spec, pool[h])
            with db:
                db.execute("insert into emitted values(?,?,?)", (index, h, raw(result)))
        if "area" in result:
            require(result.get("cec") is True and result["candidate"] == sha(lab.verilog(pool[h]))
                    and result["spec"] == sha(spec), "unverified RTL")
        labels[h] = result
        if i % 16 == 0:
            print(index, "emitted", i, flush=True)
    return labels


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start, wall = cpu(), time.monotonic()
    bank = read(a.book)
    chosen = eligible(bank)
    cfg = config(bank, stamp(), code())
    lib = library()
    trees, masks = geometry()
    db = db_open(a.out, cfg)
    with db:
        db.execute("create table if not exists commitments(idx integer primary key, seal text)")
        db.execute("create table if not exists emitted(idx integer, graph text, label blob, "
                   "primary key(idx,graph))")
    print("configuration", sha(raw(cfg)), "partials", masks, flush=True)
    ids = list(RTL) if a.rtl else list(chosen)
    for index in ids[a.lane::a.stride]:
        if not a.rtl and db.execute("select 1 from attempts where idx=?", (index,)).fetchone():
            continue
        tick = cpu()
        row = bank["parts"]["train"][index]
        info, pool, line, nodes = render(index, row, chosen[index], lib, trees, masks)
        labels = (emit(db, info, pool, line) if a.rtl else
                  direct(db, info, pool, nodes, cpu()-tick))
        print(index, len(labels), "errors", sum("area" not in v for v in labels.values()),
              "cpu", round(cpu()-start, 3), "wall", round(time.monotonic()-wall, 3),
              "peak", resource.getrusage(0).ru_maxrss, flush=True)
        gc.collect()
    db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--book", type=Path, default=PUBLIC_BOOK)
    p.add_argument("--rtl", action="store_true")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--lane", type=int, default=0)
    args = p.parse_args()
    require(0 <= args.lane < args.stride, "worker selection")
    run(args)

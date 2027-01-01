"""Sealed unrestricted synthesis trial on disjoint public TRAIN positions.

Use the registered grouped models without refitting. All methods propose
before the first implementation. The same BDD, direct AIG and emitted RTL
instruments are used as in the grouped experiment.
"""
from rewire import (
    Conditioner, Path, Prefix, Rewire, argparse, estimate, methods, proposal, registered,
    require, sha, torch, code as search,
)
from block_trial import (
    Counter, anchor_record, classical, combine, cpu, gc, identity, json, library,
    load, load_actor, material, models as original_models, observe, open_db,
    plan as original_plan, raw, read, reconstruct, resource, sealed, stamp,
    time, validate, verify, zlib, code as predecessor,
)
from portable_writer import verify as verify_bundle


HERE = Path(__file__).resolve().parent
START, END = 3488, 3584
EMIT = (3488, 3536)
WRITER = HERE/"writer-grouped"


def config(book):
    bundle = verify_bundle(WRITER)
    require(bundle["kind"] == "grouped" and bundle["training_digest"] == sha(raw(book)),
            "training bank changed")
    frozen = sha((HERE/"allow-grouped.json").read_bytes())
    require(frozen == "3ef57b3fc8f02b259ae444400220ebec48ad2b6e0df1c3acb121ac935a5c339b",
            "registered source list changed")
    engine = sha(Path(__file__).read_bytes()+(search()+predecessor()).encode())
    return dict(engine=engine, book=bundle["training_digest"], technology=stamp(),
                source=frozen, writer=sha((WRITER/"writer.json").read_bytes()),
                protocol=sha((HERE/"REWIRE_PLAN.md").read_bytes()), fold="train",
                start=START, end=END, cap=3, rtl_every=48, proposal_seconds=180)


def runners(directory):
    prices = load(WRITER/"block-joint"/"int8.safetensors")[0]
    actor = load_actor(WRITER/"actor"/"int8.safetensors")[0]
    native = Conditioner(directory/"condition.so")
    solver = Rewire(directory/"rewire.so")
    return prices, actor, native, solver


def plan(row, lib, prices, actor, native, solver):
    t = cpu()
    w = row["width"]
    n = w-1
    _, cells, ids, enc = material(row, lib)
    encodings = [b.encoding for b in cells]
    data = combine([observe(anchor_record(b, w)) for b in cells])
    with torch.no_grad():
        terms = prices(data)
        prior = estimate(data)
    offers, notes = {}, {}

    def submit(tag, entries, stats):
        records = {}
        for e in entries:
            b = cells[e["cell"]]
            tree = Prefix(tuple(e["jump"]))
            g = b.graph(w, tree)
            h = sha(g.binary())
            records.setdefault(h, dict(e, graph=h, encoding=b.encoding, score=g.score()))
        require(1 <= len(records) <= 3, "submission cap")
        offers[tag] = list(records.values())
        notes[tag] = stats

    submit("standard", [proposal(ids[enc], classical(n, k)) for k in ("bk", "sk", "linear")], {})
    anchor = offers["standard"][-1]["graph"]
    submit("lines", [proposal(i, classical(n, "linear")) for i in ids], {})
    for tag, items, detail in methods(terms, prior, actor, encodings, native, solver):
        submit(tag, items, detail)
    for tag in ("new_actor", "new_mirror"):
        novel = Prefix(tuple(offers[tag][0]["jump"])) not in registered(n)
        require(len(offers[tag]) == 1 and novel != notes[tag]["fallback"],
                "off-atlas diagnostic")
    return dict(parent=row["digest"], width=w, encoding=enc, anchor=anchor,
                cells=[identity(b) for b in cells], offers=offers, seal=sha(raw(offers)),
                diagnostics=notes, cpu=cpu()-t)


def smoke(book, lib, tools, cfg):
    # Reproduce the exact baseline by invoking the complete original constructor.
    old = original_models(WRITER, cfg["book"])
    for i in (3201, 3203):
        row = book["parts"]["train"][i]
        trial = plan(row, lib, *tools)
        values, pool = reconstruct(row, lib, trial)
        t = cpu()
        count = validate(values, row["width"], pool)
        proof = cpu()-t
        other = original_plan(row, lib, *old[:-1])
        for tag, reference in (("blocked", "actor"), ("grid", "grid"), ("standard", "standard"),
                               ("lines", "linear_roots")):
            require(raw(trial["offers"][tag]) == raw(other["offers"][reference]),
                    "changed restricted arm "+tag)
        print(i, row["width"], len(pool), "graphs", count, "nodes",
              "cpu", round(trial["cpu"], 4), "proof", round(proof, 4),
              "generated", trial["diagnostics"]["generated"], flush=True)


def run(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t = cpu()
    wall = time.monotonic()
    bank = read(a.book)
    cfg = config(bank)
    lib = library()
    tools = runners(a.folder)
    startup = cpu()-t
    print("setup", sha(raw(cfg)), round(startup, 4), flush=True)
    if a.smoke:
        smoke(bank, lib, tools, cfg)
        print("smoke CPU", round(cpu()-t, 4), flush=True)
        return
    path = a.folder/"rewire-trial.sqlite"
    db = open_db(path, cfg)
    stats = Counter()
    for i in range(START+a.lane, END, a.stride):
        row = bank["parts"]["train"][i]
        parent = row["digest"]
        if db.execute("select 1 from attempts where parent=?", (parent,)).fetchone():
            continue
        record = sealed(db, i, lambda:plan(row, lib, *tools))
        require(record["cpu"]+startup < 180., "cold proposal budget")
        emit = i in EMIT
        require(emit == ((i-START) % cfg["rtl_every"] == 0), "wrong RTL panel")
        item = verify(row, lib, record, emit, ({}, {}))
        item.update(index=i, setup=startup, peak=resource.getrusage(0).ru_maxrss)
        with db:
            db.execute("insert into attempts values(?,?,?,?)",
                       (parent, "train", i, zlib.compress(raw(item), 5)))
        stats.update(parents=1, graphs=len(item["metrics"]), rtl=len(item["rtl"]),
                     errors=sum("area" not in m for mode in ("metrics", "rtl")
                                for m in item[mode].values()))
        print(i, dict(stats), *(round(x, 3) for x in (record["cpu"], item["proof"],
              item["map_cpu"], item["rtl_cpu"], cpu()-t, time.monotonic()-wall)),
              item["peak"], flush=True)
        gc.collect()
    db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--book", type=Path, default=Path("studies/microcode/banks52.json.gz"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--lane", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    options = p.parse_args()
    require(0 <= options.lane < options.stride, "worker lane")
    run(options)

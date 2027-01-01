"""Commit ranking interventions without opening the implementation table.

The database connection is read-only and its SQLite authorizer permits
reads only from the trial header and the pre-measurement 'plans' table.
"""
from cross_rules import (
    COHORTS, HERE, PROTOCOL, SOURCES, Path, check_protocol, choose, raw, require, sha, subset,
)
from block_trial import (
    Prefix, anchor_record, combine, cpu, estimate, identity, library, load, material, observe,
    read, torch,
)
from block_math import design, direct, time_metric
from portable_writer import verify
import argparse
import gzip
import json
import sqlite3
import zlib


def setup(book):
    check_protocol()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    bank = read(book)
    folder = HERE/"writer-grouped"
    manifest = verify(folder)
    digest = sha(raw(bank))
    require(manifest["training_digest"] == digest, "different bank")
    source = folder/"block-joint"/"int8.safetensors"
    model, _ = load(source)
    evidence = dict(bank=digest, model=sha(source.read_bytes()), protocol=PROTOCOL,
                    registration=sha((HERE/"allow-grouped.json").read_bytes()),
                    source=sha(Path(__file__).read_bytes()+(HERE/"cross_rules.py").read_bytes()))
    return bank["parts"]["train"], library(), model, evidence


def forecast(row, plan, study, lib, model):
    require(row["digest"] == plan["parent"] and row["width"] == plan["width"], "wrong donor")
    _, cells, _, encoding = material(row, lib)
    w = row["width"]
    require(encoding == plan["encoding"] and raw([identity(b) for b in cells]) == raw(plan["cells"]),
            "cell menu differs")
    inputs = combine([observe(anchor_record(b, w)) for b in cells])
    names = SOURCES[study]
    items = [e for name in names for e in plan["offers"][name]]
    indices = torch.tensor([e["cell"] for e in items], dtype=torch.long)
    programs = [Prefix(tuple(e["jump"])) for e in items]
    design_table = design(w-1, programs)
    prices = {k:{} for k in names}
    with torch.no_grad():
        tick = cpu()
        for mode, predictor in (("learned", model), ("hand", estimate)):
            data = predictor(inputs).cut(indices)
            area, mass = direct(data, *design_table)
            bills = time_metric(area, mass, data.beta).tolist()
            if mode == "learned":
                network_cpu = cpu()-tick
            pos = 0
            for tag in names:
                end = pos+len(plan["offers"][tag])
                prices[tag][mode] = bills[pos:end]
                pos = end
            require(pos == len(bills), "wrong number of bills")
    decision = choose(study, plan, prices)
    return dict(prices=prices, decisions=decision), network_cpu


def source(path):
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)

    def allow(action, table, column, schema, trigger):
        ok = action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_TRANSACTION)
        if action == sqlite3.SQLITE_READ:
            ok = schema == "main" and table in ("header", "plans")
        return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY

    db.set_authorizer(allow)
    db.execute("begin")
    return db


def prepare(study, database, book):
    started = cpu()
    rows, lib, model, setup_record = setup(book)
    db = source(database)
    cfg = json.loads(db.execute("select config from header").fetchone()[0])
    lo, hi, step = COHORTS[study]
    require(cfg["book"] == setup_record["bank"] and cfg["fold"] == "train" and
            (cfg["start"], cfg["end"], cfg["rtl_every"], cfg["cap"]) == (lo, hi, step, 3),
            "different source study")
    cold = cpu()-started
    records = []
    for idx in range(lo, hi):
        t = cpu()
        row = db.execute("select item from plans where idx=?", (idx,)).fetchone()
        require(row, "incomplete trial")
        original = json.loads(zlib.decompress(row[0]))
        p = subset(original, study)
        output, net = forecast(rows[idx], p, study, lib, model)
        commitment = dict(index=idx, source=p["seal"], **output)
        seal = sha(raw(commitment))
        records.append(dict(commitment=commitment, seal=seal, original_cpu=original["cpu"],
                            ranking_cpu=cpu()-t, network_cpu=net))
        if len(records) % 16 == 0:
            print(study, "ranked", len(records), "CPU", round(cpu()-started, 3), flush=True)
    db.close()
    return dict(study=study, setup=setup_record, original=cfg, cold_cpu=cold, records=records,
                seal=sha(raw([r["seal"] for r in records])))


def replay(study, payload, proposals, book):
    rows, lib, model, evidence = setup(book)
    require(payload["setup"] == evidence, "different ranking environment")
    for i, p, r in zip(range(*COHORTS[study][:2]), proposals, payload["records"], strict=True):
        output, _ = forecast(rows[i], p, study, lib, model)
        receipt = dict(index=i, source=p["seal"], **output)
        require(sha(raw(receipt)) == r["seal"], "different selectors on "+str(i))
    print(study, "replayed", len(proposals), "parents")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=COHORTS)
    p.add_argument("database", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--book", type=Path, default=Path("studies/microcode/banks52.json.gz"))
    a = p.parse_args()
    ledger = prepare(a.study, a.database, a.book)
    a.destination.mkdir(parents=True, exist_ok=True)
    with (a.destination/(a.study+".json.gz")).open("xb") as file:
        file.write(gzip.compress(raw(ledger)+b"\n", mtime=0))
    print("commitments", ledger["seal"])

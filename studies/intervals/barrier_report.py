"""Export and independently check the seven-output mapped barrier census.

With no implementation dependencies, reproduce every statistic, enumerate
the direct orders, and verify a path and a matching cut for each minimax
claim. Optionally re-render every graph and check the functions by BDD.
"""
from barrier_data import (
    PUBLIC_BOOK, RTL, STATES, Path, config, counts, eligible, json, raw, require, sha,
)
from monotone import analyze, literal
from collections import Counter
from decimal import Decimal
import argparse
import gzip
import sqlite3
import zlib


PARTIALS = [89, 38]


def capture(path):
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
    db.execute("begin")
    cfg = json.loads(db.execute("select config from header").fetchone()[0])
    rows = []
    cpu = Counter()
    for parent, fold, idx, blob in db.execute("select * from attempts order by idx"):
        item = json.loads(zlib.decompress(blob))
        geo = item["geometry"]
        require(fold == "train" and geo["index"] == idx and geo["parent"] == parent,
                "incorrect parent")
        seal = db.execute("select seal from commitments where idx=?", (idx,)).fetchone()
        require(seal == (item["seal"],), "different commitment")
        emitted = {}
        for h, label in db.execute("select graph,label from emitted where idx=?", (idx,)):
            row = json.loads(label)
            emitted[h] = {k:v for k, v in row.items() if not k.endswith("cpu")}
            cpu.update(rtl=row["cpu"])
        rows.append(dict(geometry=geo, seal=item["seal"], nodes=item["nodes"],
                         metrics=item["metrics"], rtl=emitted))
        cpu.update(prep=item["prep"], mapping=item["mapping"])
    db.close()
    return dict(config=cfg, records=rows, cpu=dict(cpu))


def thousandths(m):
    x = Decimal(str(m["area"])) * 1000
    require(x > 0 and x == int(x), "area resolution")
    return int(x)


def compute(costs, ready):
    ans = analyze(costs, ready, PARTIALS[0])
    check = literal(costs, ready)
    v = ans["direct"]
    opt = v["minima"]
    require(check == (v["feasible"], v["nonincreasing"], tuple(opt.values()) if opt else None),
            "direct dynamic program disagrees with explicit enumeration")
    return ans


def cube(row, kind):
    items = [row[kind][h] for h in row["geometry"]["graphs"]]
    if any("area" not in m for m in items):
        return None
    c = [thousandths(m) for m in items]
    ready = [m["slack"] >= 0 for m in items]
    return dict(initial=c[0], final=c[-1], **compute(c, ready))


def summary(records, kind):
    cases, batch = {}, Counter()
    totals = Counter()
    for row in records:
        labels = row[kind]
        if not labels:
            continue
        index = row["geometry"]["index"]
        a = cube(row, kind)
        cases[index] = a
        totals.update(parents=1, states=STATES, graphs=len(labels),
                      errors=sum("area" not in m for m in labels.values()),
                      late=sum(m.get("slack", 0) < 0 for m in labels.values()))
        if a is None:
            continue
        totals.update(complete=1)
        for key in ("endpoints", "useful", "quartet", "reversal", "eligible", "forced", "robust"):
            totals[key] += int(a[key])
        if not a["useful"]:
            continue
        d = a["direct"]
        direct_up = d["feasible"] > 0 and d["nonincreasing"] == 0
        totals.update(direct_feasible=int(d["feasible"] > 0), direct_forced=int(direct_up),
                      direct_nonincreasing=int(d["nonincreasing"] > 0),
                      reversible_nonincreasing=int(a["serial"]["value"] == 0),
                      timing_disconnected=int(not a["eligible"]),
                      avoided_by_reversion=int(direct_up and not a["forced"]),
                      reversal_and_forced=int(a["reversal"] and a["forced"]),
                      reversal_but_avoidable=int(a["reversal"] and a["serial"]["value"] == 0),
                      reversal_but_disconnected=int(a["reversal"] and not a["eligible"]),
                      forced_without_reversal=int(a["forced"] and a["quartet"] and not a["reversal"]),
                      forced_incomplete_quartet=int(a["forced"] and not a["quartet"]))
        if a["forced"]:
            batch[a["batch"]["value"]] += 1
    require(sum(batch.values()) == totals["forced"], "missing certificate")
    return dict(counts=dict(totals), batch_if_forced=dict(batch), cases=cases)


def overlaps(rows, path):
    source = json.loads(gzip.decompress(path.read_bytes()))
    require(source["part"] == "journeys", "expected trajectory training labels")
    data = {item["index"]:item for item in source["records"]}
    stats = Counter()
    for row in rows:
        g = row["geometry"]
        old = data[g["index"]]
        require(old["parent"] == g["parent"], "different training row")
        shared = row["metrics"].keys() & old["metrics"].keys()
        require(all(g["graphs"][i] in shared for i in (0, *PARTIALS, STATES-1)),
                "four training vertices missing")
        stats.update(parents=1)
        for h in shared:
            a, b = row["metrics"][h], old["metrics"][h]
            stats.update(checked=1, area_changes=int(a.get("area") != b.get("area")),
                         slack_changes=int(a.get("slack") != b.get("slack")),
                         net_changes=int(a.get("net") != b.get("net")))
    return dict(stats)


def verify(data, bank, labels, proof):
    cfg, rows = data["config"], data["records"]
    require(cfg == config(bank, cfg["technology"], cfg["engine"]), "experiment identity")
    selected = eligible(bank)
    require([x["geometry"]["index"] for x in rows] == list(selected), "missing parents")
    if proof:
        from collect_barriers import code, geometry, lab, library, render, stamp, torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        require(cfg["engine"] == code() and cfg["technology"] == stamp(), "changed instrument")
        lib = library()
        trees, masks = geometry()
    for row in rows:
        g = row["geometry"]
        i = g["index"]
        donor = bank["parts"]["train"][i]
        require(g["encoding"] == selected[i] and g["parent"] == donor["digest"]
                and row["seal"] == sha(raw(g)) and row["nodes"] > 0
                and g["partials"] == PARTIALS, "changed geometry")
        hashes = set(g["graphs"])
        require(len(g["graphs"]) == STATES and set(row["metrics"]) == hashes
                and set(row["rtl"]) == (hashes if i in RTL else set()), "coverage")
        for m in row["rtl"].values():
            require("area" not in m or (m.get("cec") is True and len(m["evidence"]) == 2),
                    "missing RTL equivalence")
        for m in [*row["metrics"].values(), *row["rtl"].values()]:
            require(("area" in m) != ("error" in m), "measurement status")
            if "area" in m:
                require(0 < m["area"] < 100000 and -100 < m["slack"] <= 2, "measurement range")
        if proof:
            reconstructed, pool, line, nodes = render(i, donor, selected[i], lib, trees, masks)
            require(reconstructed == g and nodes > 0, "graph replay")
            for h, m in row["rtl"].items():
                if m.get("cec"):
                    require(sha(lab.verilog(pool[h])) == m["candidate"] and
                            sha(lab.verilog(line)) == m["spec"], "source replay")
    result = dict(intervals=compute(counts(), [True]*STATES), overlap=overlaps(rows, labels))
    for kind in ("metrics", "rtl"):
        result[kind] = summary(rows, kind)
    return result


def run(a):
    out = a.directory
    bank = json.loads(gzip.decompress(a.book.read_bytes()))
    receipts = out/"receipts.json.gz"
    report = out/"results.json"
    if a.export:
        data = capture(a.export)
        buf = gzip.compress(raw(data)+b"\n", mtime=0)
    else:
        buf = receipts.read_bytes()
        data = json.loads(gzip.decompress(buf))
    result = verify(data, bank, a.labels, a.proof)
    result["receipts_sha256"] = sha(buf)
    payload = raw(result)+b"\n"
    if a.export:
        out.mkdir(parents=True, exist_ok=True)
        receipts.write_bytes(buf)
        report.write_bytes(payload)
    else:
        require(report.read_bytes() == payload, "different path results")
    print("agreement", result["overlap"])
    for k in ("metrics", "rtl"):
        print(k, result[k]["counts"], "batches", result[k]["batch_if_forced"])
    print("verified", sha(payload))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("labels", type=Path, help="returns/labels/journeys.json.gz")
    p.add_argument("--book", type=Path, default=PUBLIC_BOOK)
    p.add_argument("--export", type=Path, help="read a completed measurement database")
    p.add_argument("--proof", action="store_true", help="rerender all states and check BDDs")
    run(p.parse_args())

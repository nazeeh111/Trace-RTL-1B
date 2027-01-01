"""Choose one proposal after switching the source of area or delay prices.

The decision helper is also usable on free_writer results with selectors
enabled. It consumes only the ordered offers and predicted prices.
"""
from cross_rules import (
    COHORTS, HERE, SOURCES, Path, check_protocol, choose, gate_score, raw, require, select,
    sha, subset,
)
import argparse
import gzip
import json
import time
import zlib


PLAN = "344d79854211aa1825fef3cb774df696f4d288205fc832a6bab48a9f0b5f3ec1"
RULES = ("SS", "SN", "NS", "NN", "HH", "HN", "NH")


def identity():
    check_protocol()
    require(sha((HERE/"COMPONENTS_PLAN.md").read_bytes()) == PLAN, "changed treatment")
    return sha(Path(__file__).read_bytes()+(HERE/"cross_rules.py").read_bytes())


def selections(offers, prices):
    """Return the chosen index for each area then delay rule, including ties."""
    forecasts = dict(S=[gate_score(t) for t in offers], H=prices["hand"], N=prices["learned"])
    n = len(offers)
    require(1 <= n <= 3 and all(len(v) == n for v in forecasts.values()), "wrong shortlist")
    result = {}
    for pair in RULES:
        a, d = (forecasts[v] for v in pair)
        values = [(x[0], y[1]) for x, y in zip(a, d, strict=True)]
        result[pair] = select(values, range(n), offers)
    return result


def record(study, index, proposal, original):
    p = subset(proposal, study)
    c = original["commitment"]
    require(sha(raw(c)) == original["seal"] and c["index"] == index and p["seal"] == c["source"]
            and choose(study, p, c["prices"]) == c["decisions"], "different ranking source")
    picks = {}
    for name in SOURCES[study][:3]:
        scores = selections(p["offers"][name], c["prices"][name])
        for pair, rule in (("SS", "structure"), ("HH", "hand"), ("NN", "learned")):
            require(scores[pair] == c["decisions"]["all"][name][rule], "diagonal mismatch")
        picks[name] = {pair:choice["index"] for pair, choice in scores.items()}
    baseline = SOURCES[study][1]
    require(picks[baseline]["HH" if study == "rewire" else "SS"] == 0,
            "classical source changed first graph")
    return dict(index=index, offers=p["seal"], ranking=original["seal"], picks=picks)


def prepare(study, database, folder, source):
    start = time.process_time()
    engine = identity()
    encoded = (folder/(study+".json.gz")).read_bytes()
    decisions = json.loads(gzip.decompress(encoded))
    lo, hi, _ = COHORTS[study]
    db = source(database)
    cfg = json.loads(db.execute("select config from header").fetchone()[0])
    require(decisions["original"] == cfg and decisions["study"] == study
            and decisions["seal"] == sha(raw([r["seal"] for r in decisions["records"]])),
            "different proposals")
    setup = time.process_time()-start
    records = []
    for i, ranking in zip(range(lo, hi), decisions["records"], strict=True):
        tick = time.process_time()
        original = db.execute("select item from plans where idx=?", (i,)).fetchone()
        require(original, "missing premeasurement plan")
        note = record(study, i, json.loads(zlib.decompress(original[0])), ranking)
        digest = sha(raw(note))
        records.append(dict(decision=note, seal=digest, cpu=time.process_time()-tick))
    db.close()
    return dict(study=study, plan=PLAN, source=engine, setup=setup, rankings=sha(encoded),
                records=records, seal=sha(raw([r["seal"] for r in records])))


def check():
    offers = [dict(graph=h, score=[count, depth]) for h, count, depth in
              (("a", 100, 40), ("b", 101, 24), ("c", 102, 44))]
    prices = dict(learned=[[99., 3.], [98., 1.5], [94., 2.6]],
                  hand=[[100., 1.], [100., 1.], [99., 1.]])
    rules = selections(offers, prices)
    require([rules[p]["index"] for p in ("SS", "SN", "NS", "NN")] == [0, 1, 2, 1],
            "area and delay crossed")
    for _, cost in prices.items():
        cost[:] = [[101., 1.5]]*3
    require(selections(offers, prices)["HN"]["ties"] == 3, "price ties")
    print("component selections passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", nargs="?", choices=COHORTS)
    p.add_argument("database", nargs="?", type=Path)
    p.add_argument("folder", nargs="?", type=Path)
    a = p.parse_args()
    check()
    if a.study:
        require(a.database and a.folder, "missing inputs")
        from cross_rank import source
        ledger = prepare(a.study, a.database, a.folder, source)
        with (a.folder/(a.study+"-parts.json.gz")).open("xb") as f:
            f.write(gzip.compress(raw(ledger)+b"\n", mtime=0))
        print("decision commitment", ledger["seal"])

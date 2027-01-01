"""Replay the unrestricted API against the two public commitment lists."""
from free_writer import Constructor, HERE, Path, SOURCES, raw, require, sha
from collect_blocks import read, restore
from cross_rules import RULES
import argparse
import gzip
import json


def run(a):
    book = read(a.book)
    data = json.loads(gzip.decompress((a.records/"receipts.json.gz").read_bytes()))
    picks = json.loads(gzip.decompress(a.decisions.read_bytes()))
    require(data["config"]["book"] == sha(raw(book)) and picks["original"] == data["config"],
            "different bank or experiment")
    writer = Constructor(a.native)
    proposals = []
    ranked = []
    cold = []
    graphs = emitted = 0
    for idx, row, event in zip(range(3488, 3584), data["records"], picks["records"], strict=True):
        spec = book["parts"]["train"][idx]
        result = writer.propose(restore(spec), spec["width"], selectors=True)
        p = result.plan
        r = row["plan"]
        require(row["index"] == idx and p["parent"] == r["parent"] and p["seal"] == r["seal"]
                and raw(p["diagnostics"]) == raw(r["diagnostics"]) and result.charges["bdd"] > 0,
                "different generated order at "+str(idx))
        certificate = dict(index=idx, source=p["seal"], **p["selection"])
        require(sha(raw(certificate)) == event["seal"], "different interventions at "+str(idx))
        require(set(result.graphs) == set(row["metrics"]), "AIG coverage")
        for name in SOURCES["rewire"]:
            for rule in RULES:
                i = event["commitment"]["decisions"]["all"][name][rule]["index"]
                expected = r["offers"][name][i]["graph"]
                require(sha(result.first(name, rule).binary()) == expected, "one-ticket API")
        if row["rtl"]:
            for name, offers in r["offers"].items():
                for e, source in zip(offers, result.verilog(name), strict=True):
                    receipt = row["rtl"][e["graph"]]
                    require(sha(source) == receipt["candidate"], "emitted source mismatch")
        graphs += len(result.graphs)
        emitted += len(row["rtl"])
        proposals.append(p["seal"])
        ranked.append(event["seal"])
        cold.append(result.charges["startup"]+result.charges["proposal"])
        if len(cold) % 16 == 0:
            print("parents", len(cold), "graphs", graphs, "max cold", round(max(cold), 3),
                  flush=True)
    require(sha(raw(ranked)) == picks["seal"], "different ranking seal")
    print("BDD", graphs, "emitted", emitted, "mean cold", sum(cold)/len(cold),
          "max cold", max(cold))
    print("offers", sha(raw(proposals)), "ranked", picks["seal"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("native", type=Path)
    p.add_argument("--book", type=Path, default=Path("studies/microcode/banks52.json.gz"))
    p.add_argument("--records", type=Path, default=HERE/"rewire")
    p.add_argument("--decisions", type=Path, default=HERE/"crosses/rewire.json.gz")
    run(p.parse_args())

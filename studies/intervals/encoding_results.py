"""Refit the ripple selector and join its one-ticket decisions to sealed trials."""
from encoding_choice import (
    EVALUATE, FIT, HERE, POLICIES, Path, check, decisions, fit, gzip, identity, json,
    raw, regret, require, sha,
)
from carry_report import interval, np
from paired_controls import load
from whole_area import contrast, feasible
import argparse


COHORTS = {
    "grouped": ("release/grouped",3584,3712,15,"linear_roots",("actor","structural","analytic")),
    "rewire": ("rewire",3488,3584,48,"lines",("generated","analytic")),
    "delayed": ("returns/journeys",3712,3800,19,"lines",("delayed","structural","dynamic")),
}


def audit(directory, labels):
    fitfile = directory/"fit.json.gz"
    model = fit(fitfile,labels)
    encoded = (directory/"model.json").read_bytes()
    require(raw(model)+b"\n" == encoded, "different fitted model")
    ledger = dict(model=sha(encoded), prices=model["identity"]["network"])
    result = {}
    seen = set()
    bank = None
    for split, indices in (("fit",FIT), ("development",EVALUATE)):
        buf = (directory/(split+".json.gz")).read_bytes()
        payload = json.loads(gzip.decompress(buf))
        if bank is None:
            bank = payload["bank"]
        require(payload["split"] == split and payload["identity"] == identity()
                and payload["bank"] == bank and payload["setup"] > 0., "different features")
        seals = []
        records = payload["records"]
        for i, row in zip(indices,records,strict=True):
            p = row["panel"]
            require(i == row["index"] and sha(raw(p)) == row["seal"] and row["nodes"] > 0
                    and p["parent"] not in seen and row["proof"] > 0. and row["proposal"] > 0.,
                    "invalid panel or overlap")
            seen.add(p["parent"])
            if split == "development":
                require(payload["model"] == ledger["model"] and decisions(p,model) == row["choices"]
                        and row["decision"] == sha(raw([p,row["choices"]])), "different commitment")
                result[i] = row
                seals.append(row["decision"])
            else:
                seals.append(row["seal"])
        require(sha(raw(seals)) == payload["seal"], "different sequence")
        warm = np.asarray([r["proposal"] for r in records])
        cold = warm+payload["setup"]
        require(cold.max() < 180., "first decision budget")
        ledger[split] = dict(evidence=sha(buf), seal=payload["seal"], parents=len(records),
                             mean_warm=float(warm.mean()), setup=payload["setup"],
                             mean_cold=float(cold.mean()), max_cold=float(cold.max()),
                             proof=sum(r["proof"] for r in records))
    return result, ledger, bank


def submitted(row, method):
    entry = row["plan"]["offers"][method][0]
    return entry["graph"]


def joined(root, records, bank):
    receipts = {}
    panels = {}
    all_indices = []
    for name, (path,lo,hi,step,lines,_) in COHORTS.items():
        rows,report = load(root/path)
        cfg = report["settings"]
        require((cfg["start"], cfg["end"], cfg["rtl_every"], cfg["book"]) == (lo,hi,step,bank),
                "different development cohort")
        receipts[name] = report["audit_sha256"]
        pairs = []
        for i,r in zip(range(lo,hi),rows,strict=True):
            item = records[i]
            trial = r["plan"]
            panel = item["panel"]
            require(trial["parent"] == panel["parent"] and trial["width"] == panel["width"]
                    and trial["encoding"] == item["choices"]["assigned"], "different parent")
            available = sorted(trial["offers"][lines],key=lambda e:e["encoding"])
            for k,e in zip(range(3),available,strict=True):
                h = panel["graphs"][k]
                require(h == e["graph"] and e["encoding"] == k and e["score"] == panel["scores"][k]
                        and tuple(e["jump"]) == (1,)*(panel["width"]-1), "different circuit")
                require(h in r["metrics"] and (not r["rtl"] or h in r["rtl"]), "missing control")
            pairs.append((r,item))
            all_indices.append(i)
        panels[name] = pairs
    require(sorted(all_indices) == list(EVALUATE), "cohort coverage")
    panels["pooled"] = sum(panels.values(), [])
    return panels, receipts


def analyze(rows, instrument, sources):
    items = [(r,v) for r,v in rows if r[instrument]]
    boot = np.random.default_rng(690113).integers(0,len(items),(4096,len(items)),dtype=np.int32)
    options = {tag:[] for tag in (*POLICIES,"oracle","standard",*sources)}
    cost = {tag:[] for tag in (*POLICIES,"oracle")}
    selections = {tag:[0,0,0] for tag in cost}
    successes = failures = late = 0
    for r,v in items:
        hashes = v["panel"]["graphs"]
        measures = [r[instrument][h] for h in hashes]
        errors = regret(measures)
        allowed = [(m["area"],i) for i,m in enumerate(measures) if feasible(m)]
        successes += int(bool(allowed))
        failures += sum("area" not in m for m in measures)
        late += sum(m.get("slack",0.) < 0 for m in measures)
        choices = dict(v["choices"],oracle=min(allowed)[1] if allowed else 0)
        for tag,i in choices.items():
            cost[tag].append(100.*errors[i])
            selections[tag][i] += 1
            options[tag].append((hashes[i],measures[i],tag == "oracle" and not allowed))
        for tag in ("standard",*sources):
            h = submitted(r,tag)
            options[tag].append((h,r[instrument][h],False))
    result = dict(parents=len(items), some_available=successes, failures=failures, late=late,
                  levels={}, comparisons={})
    primary = np.asarray(cost["combined"])
    for tag,tickets in options.items():
        record = dict(on_time=sum(feasible(m) for _,m,_ in tickets),
                      failures=sum("area" not in m for _,m,_ in tickets))
        if tag in cost:
            record.update(encoding_counts=selections[tag], mean_cost_pct=interval(np.asarray(cost[tag]),boot))
        result["levels"][tag] = record
        if tag != "combined":
            comparison = contrast(list(zip(options["combined"],tickets,strict=True)), boot)[0]
            if tag in cost:
                comparison["cost_saved_pp"] = interval(np.asarray(cost[tag])-primary, boot)
            result["comparisons"][tag] = comparison
    require(result["levels"]["oracle"]["on_time"] == successes
            and max(cost["oracle"]) == 0., "oracle mismatch")
    return result


def run(root,directory):
    records,ledger,bank = audit(directory,root/"release/labels/blocks.json.gz")
    panels,receipts = joined(root,records,bank)
    result = dict(evidence=ledger, receipts=receipts)
    for name, rows in panels.items():
        controls = () if name == "pooled" else COHORTS[name][-1]
        result[name] = {key:analyze(rows,key,controls) for key in ("metrics","rtl")}
    return result


def test():
    check()
    rows = []
    for i in range(3):
        table = {"a":dict(area=80.,slack=.01), "b":dict(area=100.,slack=.1), "c":dict(error=1)}
        if i == 1:
            table["a"]["slack"] = -.1
        if i == 2:
            table["a"]["slack"] = table["b"]["slack"] = -.1
        r = dict(metrics=table, rtl=table if i == 2 else {},
                 plan=dict(offers=dict(standard=[dict(graph="b")])))
        picked = dict.fromkeys(POLICIES,1)
        picked.update(combined=0,by_width=2)
        rows.append((r,dict(panel=dict(graphs=list(table)),choices=picked)))
    stats = analyze(rows,"metrics",())
    c = stats["comparisons"]
    require(stats["failures"] == 3 and stats["late"] == 3 and stats["some_available"] == 2
            and c["classical"]["cost_saved_pp"][0] == -25.
            and c["by_width"]["control_failures"] == 3
            and analyze(rows,"rtl",())["some_available"] == 0, "score accounting")
    print("encoding outcome checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?")
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    test()
    if a.directory:
        report = run(a.root,a.directory)
        path = a.directory/"results.json"
        content = raw(report)+b"\n"
        if a.write:
            path.write_bytes(content)
        else:
            require(path.read_bytes() == content, "different selector results")
        print("first decision CPU", report["evidence"]["development"])
        for name in (*COHORTS,"pooled"):
            data = report[name]["metrics"]["comparisons"]
            print(name, "cost saved over matched fit", data["classical"]["cost_saved_pp"],
                  "over width", data["by_width"]["cost_saved_pp"])
        print("verified encoding comparison", sha(content))

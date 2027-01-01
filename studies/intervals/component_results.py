"""Verify preselected component interventions and score their first tickets."""
from components import (
    COHORTS, PLAN, RULES, SOURCES, Path, argparse, gzip, identity, json, raw, record, require, sha,
)
from cross_results import charge, costs, interval, np
from whole_area import contrast


def load(study, folder, source):
    data = (folder/(study+"-parts.json.gz")).read_bytes()
    header = json.loads(gzip.decompress(data))
    encoded = (folder/(study+".json.gz")).read_bytes()
    original = json.loads(gzip.decompress(encoded))
    require(header["source"] == identity() and header["plan"] == PLAN
            and header["study"] == original["study"] == study
            and header["rankings"] == sha(encoded)
            and header["seal"] == sha(raw([r["seal"] for r in header["records"]])),
            "different interventions")
    verified = json.loads((folder/(study+".json")).read_bytes())
    receipts = (source/"receipts.json.gz").read_bytes()
    require(verified["commitments"] == sha(encoded) and verified["source"] == sha(receipts),
            "different ranking or trial")
    saved = json.loads(gzip.decompress(receipts))
    require(saved["config"] == original["original"], "different source study")
    lo, hi, step = COHORTS[study]
    cases, ranking, extra = [], [], []
    for i, item, old, current in zip(range(lo, hi), saved["records"], original["records"],
                                      header["records"], strict=True):
        proposal = item.get("plan", item)
        expected = record(study, i, proposal, old)
        require(item["index"] == i and expected == current["decision"]
                and sha(raw(expected)) == current["seal"] and bool(item["rtl"]) == ((i-lo)%step == 0),
                "different choice or cohort")
        cases.append((proposal["offers"], expected["picks"], item))
        ranking.append(old["original_cpu"]+old["ranking_cpu"])
        extra.append(current["cpu"])
    initial = verified["proposal_seconds"]["original_max_setup"]+original["cold_cpu"]
    before = np.asarray(ranking)+initial
    require(abs(before.max()-verified["proposal_seconds"]["full_cold"]["maximum"]) < 1.e-6
            and abs(before.mean()-verified["proposal_seconds"]["full_cold"]["mean"]) < 1.e-6
            and min(extra) > 0. and header["setup"] > 0., "different CPU accounting")
    charges = header["setup"]+np.asarray(extra)
    cold = before+charges
    def summary(x):
        return dict(mean=float(x.mean()), maximum=float(x.max()))
    cpu = dict(before=summary(before), added=summary(charges), full_cold=summary(cold),
               at_least_180=int((cold >= 180).sum()))
    return cases, dict(commitments=sha(data), ranking=sha(encoded), receipts=sha(receipts),
                       proposal_cpu=cpu)


def additive(values, comparator, boot):
    base, area, delay, both = [values[p] for p in
            (comparator*2, "N"+comparator, comparator+"N", "NN")]
    a = ((area-base)+(both-delay))*.5
    d = ((delay-base)+(both-area))*.5
    require(np.allclose(a+d, both-base, rtol=0., atol=1.e-10), "invalid decomposition")
    return dict(area=interval(a, boot), delay=interval(d, boot), total=interval(both-base, boot),
                interaction=interval((both-area)-(delay-base), boot))


def report(cases, study, instrument):
    selected = [r for r in cases if r[2][instrument]]
    boot = np.random.default_rng(690113).integers(0, len(selected), (4096, len(selected)),
                                                dtype=np.int32)
    def instruments(method, pair=None):
        rows = []
        for offers, picks, item in selected:
            choice = picks[method][pair] if pair else 0
            h = offers[method][choice]["graph"]
            rows.append((h, item[instrument][h], False))
        return rows
    def observed(rows):
        return costs([r[1] for r in rows])
    reference = observed(instruments("standard"))
    control = instruments(SOURCES[study][1])
    result = dict(parents=len(selected), classical=SOURCES[study][1], sources={})
    for name in SOURCES[study][:3]:
        options = {p:instruments(name, p) for p in RULES}
        vs_classical = {p:contrast(list(zip(rows, control, strict=True)), boot)[0]
                        for p, rows in options.items()}
        values = {"on_time_pp":{}, "signed_pp":{}, "gain_pp":{}}
        for p, rows in options.items():
            x = observed(rows)
            values["on_time_pp"][p] = 100.*np.isfinite(x)
            for k, v in charge(x, reference).items():
                values[k+"_pp"][p] = v
        source = dict(vs_classical=vs_classical)
        for key, code in (("structure", "S"), ("hand", "H")):
            a, d, b = "N"+code, code+"N", code*2
            pairs = [(d,b), (a,b), ("NN",a), ("NN",d), ("NN",b)]
            effects = {}
            for x, y in pairs:
                rows = list(zip(options[x], options[y], strict=True))
                effects[x+"_"+y] = contrast(rows, boot)[0]
            source[key] = dict(effects=effects,
                               decomposition={k:additive(v, code, boot) for k, v in values.items()})
        result["sources"][name] = source
    return result


def test():
    cases = []
    for idx in range(4):
        offers = dict(standard=[dict(graph="base")])
        labels = dict(base=dict(area=100, slack=.2))
        picks = {}
        for name in SOURCES["rewire"][:3]:
            offers[name] = [dict(graph=name+str(i)) for i in range(3)]
            picks[name] = dict.fromkeys(RULES, 0)
            picks[name].update(SN=1, NS=2, NN=2)
            labels[name+"0"] = dict(area=100, slack=.2 if idx else -.1)
            labels[name+"1"] = dict(area=90, slack=.5) if idx < 3 else dict(error="failed")
            labels[name+"2"] = dict(area=105, slack=.4)
        cases.append((offers, picks, dict(metrics=labels, rtl=labels if idx == 1 else {})))
    outcome = report(cases, "rewire", "metrics")["sources"]["generated"]["structure"]
    primary = outcome["effects"]["SN_SS"]
    add = outcome["decomposition"]
    require(primary["recoveries"] == primary["new_misses"] == primary["target_failures"] == 1
            and primary["signed_area"][0] == 5. and primary["parents"] == 4
            and add["on_time_pp"]["total"][0] == 25. and add["signed_pp"]["total"][0] == -5.
            and report(cases, "rewire", "rtl")["parents"] == 1, "comparison accounting")
    print("component scores passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", nargs="?", choices=COHORTS)
    p.add_argument("folder", nargs="?", type=Path)
    p.add_argument("source", nargs="?", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    test()
    if args.study:
        require(args.folder and args.source, "missing evidence")
        cases, evidence = load(args.study, args.folder, args.source)
        result = dict(study=args.study, **evidence)
        for k in ("metrics", "rtl"):
            result[k] = report(cases, args.study, k)
            for name, data in result[k]["sources"].items():
                primary = data["structure"]["effects"]["SN_SS"]
                print(k, name, "recoveries", primary["recoveries"], "new misses",
                      primary["new_misses"], "signed", primary["signed_area"])
        path = args.folder/(args.study+"-parts.json")
        encoded = raw(result)+b"\n"
        if args.write:
            path.write_bytes(encoded)
        else:
            require(path.read_bytes() == encoded, "changed intervention outcome")
        print("first decision charges", evidence["proposal_cpu"])
        print("verified component study", sha(encoded))

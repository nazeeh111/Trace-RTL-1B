"""Direct paired comparisons and instrument changes on matched donors.

The primary protocols fix the reference used for gains with abstention.
This supplement also compares each target and control head to head,
without crediting gains because the reference happens to be expensive.
For the RTL subset, compare both instruments on the very same parents.
"""
from carry_report import (
    Path, argparse, best, gzip, interval, json, np, paired, raw, require, sha, tickets,
)


# Each row specifies the reference, competing arms and implementation caps.
PANEL = {
    "fixed": {
        "actor": ("standard", ("standard", "dynamic", "mirror", "neutral", "cold",
                  "shuffled", "separate", "absolute", "uniform", "analytic",
                  "analytic_actor", "ripple"), (1, 3)),
    },
    "grouped": {
        "actor": ("structural", ("structural", "standard", "templates", "grid", "fixed",
                  "catalogue", "prior_grid", "mirror", "neutral", "analytic", "shuffled",
                  "separate", "trace", "linear_roots"), (1, 3)),
        "portfolio_set": ("structural", ("structural", "actor", "grid", "portfolio_width",
                          "portfolio_global", "portfolio_individual", "portfolio_unary",
                          "portfolio_shuffle", "portfolio_price", "linear_roots"), (1, 3)),
    },
    "journeys": {
        "delayed": ("standard", ("myopic", "cold", "shuffle", "means", "direct", "price",
                    "structural", "standard", "dynamic", "lines", "roots"), (1, 3)),
        "fixed_delayed": ("standard", ("fixed_myopic",), (1, 3)),
        "play_delayed": ("standard", ("play_myopic", "play_shuffle", "play_cold", "play_direct"),
                         (1,)),
        "play_fixed_delayed": ("standard", ("play_fixed_myopic",), (1,)),
    },
}


def load(path):
    buf = (path/"receipts.json.gz").read_bytes()
    report = json.loads((path/"results.json").read_bytes())
    require(sha(buf) == report["audit_sha256"], "different receipts")
    payload = json.loads(gzip.decompress(buf))
    cfg = payload["config"]
    require(cfg == report["settings"] and cfg["fold"] == "train", "experiment identity")
    rows = []
    for i, item in enumerate(payload["records"], cfg["start"]):
        plan = item.get("plan", item)
        require(i == item["index"] and sha(raw(plan["offers"])) == plan["seal"]
                and bool(item["rtl"]) == ((i-cfg["start"]) % cfg["rtl_every"] == 0),
                "unmatched proposals")
        rows.append(dict(index=i, plan=plan, metrics=item["metrics"], rtl=item["rtl"]))
    require(len(rows) == cfg["end"]-cfg["start"], "partial report")
    return rows, report


def arrays(rows, kind, k, methods):
    return {a:np.array([best(r, kind, a, k) for r in rows]) for a in methods}


def vector(data, target, other, ref):
    x, y, base = (data[a] for a in (target, other, ref))
    gain = paired(x, base).clip(min=0) - paired(y, base).clip(min=0)
    # Positive if the target is smaller or uniquely meets timing.
    preference = (x < y).astype(int) - (x > y).astype(int)
    return x, y, gain, preference


def comparison(data, target, other, ref, boot):
    x, y, delta, pref = vector(data, target, other, ref)
    left, right = np.isfinite(x), np.isfinite(y)
    common = left & right
    tally = lambda mask: int(mask.sum())
    return dict(n=len(x), wins=tally(common & (x < y)), losses=tally(common & (x > y)),
                ties=tally(common & (x == y)), recoveries=tally(left & ~right),
                misses=tally(right & ~left), neither=tally(~left & ~right),
                gain_delta_pp=interval(delta, boot), signed_pct=interval(paired(x, y), boot),
                preference_pp=interval(100.*pref, boot))


def analyze(rows, study, results):
    matched = [x for x in rows if x["rtl"]]
    def draws(n):
        return np.random.default_rng(690113).integers(0, n, (4096, n), dtype=np.int32)
    full, restricted = draws(len(rows)), draws(len(matched))
    summary = {}
    for target, (ref, arms, caps) in PANEL[study].items():
        summary[target] = {}
        for k in caps:
            names = {target, ref, *arms}
            direct = arrays(rows, "metrics", k, names)
            subset = arrays(matched, "metrics", k, names)
            emitted = arrays(matched, "rtl", k, names)
            head = {}
            for other in arms:
                report = comparison(direct, target, other, ref, full)
                rtl = comparison(emitted, target, other, ref, restricted)
                reduced = comparison(subset, target, other, ref, restricted)
                _, _, a, m = vector(subset, target, other, ref)
                _, _, b, n = vector(emitted, target, other, ref)
                if target in ("actor", "delayed"):
                    for instrument, observed in (("metrics", report), ("rtl", rtl)):
                        original = results[instrument][ref][str(k)]["arms"][other]
                        require(observed["gain_delta_pp"] == original["target_minus_arm_gain_pp"],
                                "changed common-reference gain")
                head[other] = dict(
                    direct=report, direct_matched=reduced, rtl=rtl,
                    gain_shift_pp=interval(b-a, restricted),
                    opposite_preferences=int((m*n < 0).sum()),
                    same_offers=sum(tickets(r, target)[:k] == tickets(r, other)[:k] for r in rows))
            summary[target][k] = dict(reference=ref, controls=head)
    return summary


def run(folder):
    identities = {}
    summary = {}
    for study in PANEL:
        path = folder / ("returns" if study == "journeys" else "release") / study
        rows, results = load(path)
        identities[study] = [(r["index"], r["plan"]["parent"], r["plan"]["encoding"],
                              r["plan"]["anchor"]) for r in rows]
        require(len({e[1] for e in identities[study]}) == len(rows), "repeated parent")
        summary[study] = dict(receipts=results["audit_sha256"],
                              comparisons=analyze(rows, study, results))
    require(identities["fixed"] == identities["grouped"], "different fixed and grouped donors")
    parent = {k:{r[1] for r in v} for k, v in identities.items()}
    require(parent["fixed"].isdisjoint(parent["journeys"]), "overlapping trials")
    for tag, part in (("release", "cohort"), ("release", "blocks"), ("returns", "journeys")):
        data = json.loads(gzip.decompress((folder/tag/"labels"/(part+".json.gz")).read_bytes()))
        ids = [v["parent"] for v in data["records"]]
        if part == "cohort":
            train = ids
        require(len(set(ids)) == 256 and ids == train and set(ids).isdisjoint(
            parent["fixed"] | parent["journeys"]), "invalid split")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="directory containing release and returns")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", type=Path)
    mode.add_argument("--check", type=Path)
    a = p.parse_args()
    data = raw(run(a.folder))+b"\n"
    if a.write:
        a.write.write_bytes(data)
    else:
        require(data == a.check.read_bytes(), "different paired contrasts")
    print("paired contrasts", sha(data))

"""Compare complete synthetic datapaths against separate classical controls.

This exploratory analysis uses only the archived implementation receipts.
For the matched RTL subset it also freezes the direct-AIG choice and
checks exactly that submitted graph through the emitted-Verilog flow.
"""
from cross_rules import COHORTS, RULES, SOURCES, Path, choose, np, raw, require, sha, subset
from carry_report import gzip, interval, json
import argparse


BASELINES = {
    "grouped": ("structural", "templates", "linear_roots", "analytic", "prior_grid", "standard",
                "mirror", "grid", "portfolio_global", "portfolio_width", "portfolio_set"),
    "rewire": ("analytic", "lines", "standard", "blocked", "mirror", "grid"),
}


def feasible(m):
    return "area" in m and m["slack"] >= 0


def graph(row, source, rule, instrument):
    plan, item, choices = row
    options = plan["offers"][source]
    fallback = False
    if rule in RULES:
        idx = choices["all"][source][rule]["index"]
    elif rule == "first":
        idx = 0
    else:
        require(rule in ("best", "frozen"), "unknown selection rule")
        proposals = item["metrics" if rule == "frozen" else instrument]
        candidates = [proposals[e["graph"]] for e in options]
        good = [(m["area"], i) for i, m in enumerate(candidates) if feasible(m)]
        fallback = not good
        idx = min(good)[1] if good else 0
    h = options[idx]["graph"]
    return h, item[instrument][h], fallback


def contrast(pairs, boot):
    left = [a[1] for a, _ in pairs]
    right = [b[1] for _, b in pairs]
    x, y = [np.array([v.get("area", 0.) for v in costs], dtype=float) for costs in (left, right)]
    a, b = [np.array(list(map(feasible, costs))) for costs in (left, right)]
    measured = (x > 0) & (y > 0)
    common = a & b
    diff = np.zeros(len(x))
    diff[common] = 100.*(1.-x[common]/y[common])
    absolute = (y-x)*common
    prefer = (a & (~b | (x < y))).astype(int)-(b & (~a | (y < x))).astype(int)
    total_target = float(x[common].sum())
    total_control = float(y[common].sum())
    aggregate = 100.*(1.-total_target/total_control) if total_control else None
    count = lambda mask:int(mask.sum())
    row = dict(parents=len(x), wins=count(common & (x < y)), losses=count(common & (x > y)),
               ties=count(common & (x == y)), new_misses=count(~a & b), recoveries=count(a & ~b),
               neither=count(~a & ~b), target_failures=count(x <= 0), control_failures=count(y <= 0),
               target_on_time=count(a), control_on_time=count(b),
               target_no_feasible_choice=sum(t[2] for t, _ in pairs),
               control_no_feasible_choice=sum(t[2] for _, t in pairs),
               same_graph=sum(t[0] == u[0] for t, u in pairs),
               common_on_time=count(common), target_total_on_common=total_target,
               control_total_on_common=total_control, pooled_area_pct=aggregate,
               signed_area_pct=interval(diff, boot), signed_area=interval(absolute, boot),
               preference_pp=interval(100.*prefer, boot),
               timing_difference_pp=interval(100.*a-100.*b, boot),
               area_including_late=interval((y-x)*measured, boot))
    require(sum(row[z] for z in ("wins", "losses", "ties", "new_misses", "recoveries", "neither"))
            == len(pairs), "unaccounted attempt")
    return row, absolute, diff, prefer


def comparisons(study):
    target, control = SOURCES[study][:2]
    for rule in ("first", "best"):
        for other in BASELINES[study]:
            yield rule+"_"+other, (target, rule), (other, rule)
    for name, lhs, rhs in (
        ("generate_structural", (target, "structure"), (control, "structure")),
        ("generate_learned", (target, "learned"), (control, "learned")),
        ("rank_target", (target, "learned"), (target, "structure")),
        ("rank_control", (control, "learned"), (control, "structure")),
        ("both", (target, "learned"), (control, "structure"))):
        yield name, lhs, rhs


def load(study, folder, source):
    decisions = (folder/(study+".json.gz")).read_bytes()
    commits = json.loads(gzip.decompress(decisions))
    archive = (source/"receipts.json.gz").read_bytes()
    records = json.loads(gzip.decompress(archive))
    result = json.loads((folder/(study+".json")).read_bytes())
    require(result["commitments"] == sha(decisions) and result["source"] == sha(archive) and
            commits["original"] == records["config"], "different trial or intervention")
    rows = []
    start, stop, stride = COHORTS[study]
    for i, item, choice in zip(range(start, stop), records["records"], commits["records"], strict=True):
        p = item.get("plan", item)
        c = choice["commitment"]
        require(c["index"] == item["index"] == i and c["source"] == p["seal"]
                and choice["seal"] == sha(raw(c)) and bool(item["rtl"]) == ((i-start)%stride == 0),
                "different selection")
        require(choose(study, subset(p, study), c["prices"]) == c["decisions"], "decision replay")
        rows.append((p, item, c["decisions"]))
    return rows, dict(receipts=sha(archive), commitments=sha(decisions))


def run(study, folder, source):
    rows, info = load(study, folder, source)
    matched = [r for r in rows if r[1]["rtl"]]
    def draws(n):
        return np.random.default_rng(690113).integers(0, n, (4096, n), dtype=np.int32)
    all_draws, sub_draws = draws(len(rows)), draws(len(matched))
    tables = {}
    for name, target, control in comparisons(study):
        def select(panel, instrument, freeze=False):
            def pick(record, method):
                source_name, mode = method
                if freeze and mode == "best":
                    mode = "frozen"
                return graph(record, source_name, mode, instrument)
            return [(pick(r, target), pick(r, control)) for r in panel]

        full = contrast(select(rows, "metrics"), all_draws)[0]
        before = select(matched, "metrics")
        locked = select(matched, "rtl", True)
        after = select(matched, "rtl")
        for original, replay in zip(before, locked, strict=True):
            require([v[0] for v in original] == [v[0] for v in replay], "changed transfer graph")
        direct, area0, pct0, pref0 = contrast(before, sub_draws)
        emitted, area1, pct1, pref1 = contrast(locked, sub_draws)
        count = lambda i:sum(a[i][0] != b[i][0] for a, b in zip(locked, after, strict=True))
        tables[name] = dict(target=target, control=control, direct=full,
             direct_matched=direct, emitted_frozen=emitted, emitted_best=contrast(after, sub_draws)[0],
             changed_target=count(0), changed_control=count(1),
             area_shift=interval(area1-area0, sub_draws), area_shift_pp=interval(pct1-pct0, sub_draws),
             opposite_preferences=int((pref0*pref1 < 0).sum()))
    return dict(study=study, **info, comparisons=tables)


def test():
    def entry(h, cost, slack):
        return h, dict(area=cost, slack=slack), False
    bad = ("f", {"error":"failed"}, True)
    a, b, c = entry("a", 90, 1), entry("b", 100, 1), entry("c", 80, -1)
    pairs = [(a,b), (c,a), (bad,b), (b,bad), (bad,bad), (b,b)]
    score = contrast(pairs, np.array([list(range(len(pairs)))], dtype=int))[0]
    require(score["parents"] == 6 and score["new_misses"] == 2 and score["recoveries"] == 1
            and score["target_failures"] == 2 and score["control_failures"] == 2
            and score["common_on_time"] == 2 and score["target_total_on_common"] == 190.
            and score["control_total_on_common"] == 200.
            and abs(score["pooled_area_pct"]-5.) < 1.e-10
            and score["signed_area"][0] == round(10./6, 6)
            and score["area_including_late"][0] == round(20./6, 6), "failed comparison accounting")
    empty = contrast([(bad, b)], np.array([[0]], dtype=int))[0]
    require(empty["pooled_area_pct"] is None and empty["signed_area_pct"][0] == 0.,
            "no common parents")
    plan = dict(offers=dict(x=[{"graph":"a"},{"graph":"b"}]))
    item = dict(metrics=dict(a=a[1], b=b[1]), rtl=dict(a=b[1], b=a[1]))
    require(graph((plan,item,{}), "x", "best", "rtl")[0] == "b" and
            graph((plan,item,{}), "x", "frozen", "rtl")[0] == "a", "transfer rule")
    print("whole-area checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", nargs="?", choices=COHORTS)
    p.add_argument("folder", nargs="?", type=Path)
    p.add_argument("source", nargs="?", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    test()
    if args.study:
        require(args.folder and args.source, "missing archive")
        result = run(args.study, args.folder, args.source)
        data = raw(result)+b"\n"
        path = args.folder/(args.study+"-area.json")
        if args.write:
            path.write_bytes(data)
        else:
            require(data == path.read_bytes(), "changed whole-area comparisons")
        for k, row in result["comparisons"].items():
            print(k, "all", row["direct"]["signed_area"], "matched",
                  row["direct_matched"]["signed_area"], "emitted", row["emitted_frozen"]["signed_area"])
        print("whole-area report", sha(data))

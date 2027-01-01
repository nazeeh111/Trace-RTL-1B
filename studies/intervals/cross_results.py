"""Evaluate source and ranking interventions on frozen measured submissions.

Run cross_rank.py first to save decisions made from pre-mapping plans.
This script verifies their commitments and looks up each single chosen
graph. Tensor dependencies are needed only for --policy.
"""
from cross_rules import (
    COHORTS, HERE, PROTOCOL, RULES, SOURCES, Path, check_protocol, choose, gate_score, np,
    raw, require, sha, subset,
)
from carry_report import gzip, interval, json, paired
import argparse


def costs(vals):
    return np.array([v["area"] if v and "area" in v and v["slack"] >= 0 else np.inf
                     for v in vals])


def charge(x, reference):
    signed = paired(x, reference)
    return {"gain":signed.clip(min=0.), "signed":signed}


def contest(x, y, base, mask, boot):
    left, right = np.isfinite(x), np.isfinite(y)
    both = left & right & mask
    count = lambda v:int(np.count_nonzero(v))
    scores = dict(parents=len(x), supported=count(mask), wins=count(both & (x < y)),
                  losses=count(both & (x > y)), ties=count(both & (x == y)),
                  misses=count(mask & right & ~left), recoveries=count(mask & left & ~right),
                  neither=count(mask & ~left & ~right))
    require(sum(scores[k] for k in ("wins", "losses", "ties", "misses", "recoveries", "neither"))
            == count(mask), "parent accounting")
    a, b = charge(x, base), charge(y, base)
    for k in a:
        scores[k+"_delta_pp"] = interval(mask*(a[k]-b[k]), boot)
    scores["signed_head_to_head_pct"] = interval(mask*paired(x, y), boot)
    return scores


def factorial(bills, base, target, control, other, mask, boot):
    """Pairwise contrasts on exactly the same rows, plus additive attribution."""
    nn, ns, sn, ss = [bills[x, y] for x in (target, control) for y in ("learned", other)]
    entries = dict(
        generation_other=(ns, ss), generation_learned=(nn, sn),
        ranking_target=(nn, ns), ranking_control=(sn, ss), combined=(nn, ss))
    results = {k:contest(x, y, base, mask, boot) for k, (x, y) in entries.items()}
    summary = {}
    for metric in ("gain", "signed"):
        a, b, c, d = (charge(v, base)[metric] for v in (nn, ns, sn, ss))
        generate = ((a-c)+(b-d))*.5
        rank = ((a-b)+(c-d))*.5
        require(np.allclose(generate+rank, a-d, atol=1.e-10, rtol=0), "attribution mismatch")
        summary[metric+"_pp"] = dict(
            generation=interval(mask*generate, boot), ranking=interval(mask*rank, boot),
            interaction=interval(mask*((a-b)-(c-d)), boot))
    results["breakdown"] = summary
    return results


def outcomes(rows, kind, study, mode):
    full = mode == "all"
    names = SOURCES[study] if full else SOURCES[study][:2]
    target, control = names[:2]
    boot = np.random.default_rng(690113).integers(0, len(rows), (4096, len(rows)), dtype=np.int32)
    mask = np.array([full or ledger["cell"] is not None for _, ledger in rows])
    standard = [r[kind][r["offers"]["standard"][0]["graph"]] for r, _ in rows]
    base = costs(standard)
    bills, levels, selections, digest_bills = {}, {}, {}, {}
    for name in names:
        levels[name] = {}
        for rule in RULES:
            observed = []
            chosen = []
            by_graph = []
            ties = n = reordered = 0
            for (row, record), ok in zip(rows, mask, strict=True):
                if not ok:
                    observed.append(None)
                    by_graph.append(None)
                    chosen.append(None)
                    continue
                info = record[mode][name][rule]
                i = info["index"]
                ticket = row["offers"][name][i]
                require(full or ticket["cell"] == record["cell"], "different matched cell")
                chosen.append(ticket["graph"])
                observed.append(row[kind][ticket["graph"]])
                alternate = row["offers"][name][info["by_graph"]]
                by_graph.append(row[kind][alternate["graph"]])
                reordered += int(alternate["graph"] != ticket["graph"])
                ties += int(info["ties"] > 1)
                n += int(i != 0)
            selections[name, rule] = np.array(chosen, dtype=object)
            digest_bills[name, rule] = costs(by_graph)
            x = bills[name, rule] = costs(observed)
            score = charge(x, base)
            stat = contest(x, base, base, mask, boot)
            stat["gain_pct"] = interval(mask*score["gain"], boot)
            stat["signed_pct"] = interval(mask*score["signed"], boot)
            stat.update(changed_first=n, tie_sets=ties, digest_tie_changes=reordered,
                        on_time=int(np.isfinite(x).sum()),
                        failed=sum(v is not None and "area" not in v for v in observed),
                        late=sum(v is not None and v.get("slack", 0) < 0 for v in observed))
            require(stat["on_time"]+stat["failed"]+stat["late"] == int(mask.sum()),
                    "lost attempted graph")
            levels[name][rule] = stat
    for name in names:
        for rule in ("structure", "hand"):
            lhs = selections[name, "learned"]
            rhs = selections[name, rule]
            levels[name][rule]["same_as_learned"] = int((mask & (lhs == rhs)).sum())
    summary = dict(parents=len(rows), supported=int(mask.sum()), source=target, control=control,
                   baseline_failed=sum("area" not in m for m in standard),
                   baseline_late=sum(m.get("slack", 0) < 0 for m in standard),
                   levels=levels, comparisons={})
    for rule in ("structure", "hand"):
        summary[rule] = factorial(bills, base, target, control, rule, mask, boot)
    summary["digest_ties"] = {rule:contest(digest_bills[target, rule], digest_bills[control, rule],
                                            base, mask, boot) for rule in RULES}
    for name in names[2:]:
        summary["comparisons"][name] = {
            rule:contest(bills[target, rule], bills[name, rule], base, mask, boot)
            for rule in RULES}
    return summary


def charges(study, data, summary, payload):
    if study == "grouped":
        origin = summary["resources"]
        cold = origin["max_startup_cpu"]
        total = origin["sum_proposal_cpu"]
        peak = origin["max_proposal_cpu_with_startup"]
    else:
        cold = max(r["charges"]["setup"] for r in data)
        total = summary["cpu"]["proposal"]
        peak = summary["max_proposal_with_startup"]
    records = payload["records"]
    net = np.array([v["network_cpu"] for v in records])
    proposals = np.array([v["original_cpu"] for v in records])
    rank = np.array([v["ranking_cpu"] for v in records])
    require(abs(proposals.sum()-total) <= 1.e-6 and proposals.max()+cold+1.e-6 >= peak and
            np.all((rank >= net) & (net > 0)) and np.all(proposals > 0),
            "different proposal CPU accounting")
    warm = proposals+rank
    full = warm+cold+payload["cold_cpu"]
    def describe(x):
        return dict(mean=float(x.mean()), maximum=float(x.max()), total=float(x.sum()))
    return dict(original_max_setup=cold, ranking_setup=payload["cold_cpu"],
                source=describe(proposals), neural_forward_and_cost=describe(net),
                all_ranking=describe(rank), full_warm=describe(warm), full_cold=describe(full),
                cold_at_least_180=int((full >= 180).sum()))


def run(study, folder, original, policy=False, book=None):
    """Verify the selection commitments before loading any trial labels."""
    check_protocol()
    buf = (folder/(study+".json.gz")).read_bytes()
    decision = json.loads(gzip.decompress(buf))
    records = decision["records"]
    lo, hi, step = COHORTS[study]
    require(decision["study"] == study and len(records) == hi-lo and
            sha(raw([v["seal"] for v in records])) == decision["seal"], "different commitments")
    for idx, v in enumerate(records, lo):
        require(sha(raw(v["commitment"])) == v["seal"] and v["commitment"]["index"] == idx,
                "changed decision")
    info = decision["setup"]
    require(info["protocol"] == PROTOCOL and
            info["registration"] == sha((HERE/"allow-grouped.json").read_bytes()) and
            info["model"] == sha((HERE/"writer-grouped/block-joint/int8.safetensors").read_bytes())
            and info["source"] == sha((HERE/"cross_rank.py").read_bytes()+
                                      (HERE/"cross_rules.py").read_bytes()), "study identity")
    audit = (original/"receipts.json.gz").read_bytes()
    payload = json.loads(gzip.decompress(audit))
    summary = json.loads((original/"results.json").read_bytes())
    cfg = payload["config"]
    require(sha(audit) == summary["audit_sha256"] and cfg == summary["settings"]
            and cfg == decision["original"] and cfg["book"] == info["bank"]
            and (cfg["start"], cfg["end"], cfg["rtl_every"]) == (lo, hi, step)
            and cfg["cap"] == 3 and cfg["fold"] == "train", "source receipts")
    data = payload["records"]
    rows = []
    replay_inputs = []
    for i, item, v in zip(range(lo, hi), data, records, strict=True):
        plan = item.get("plan", item)
        rec = v["commitment"]
        require(item["index"] == i and plan["seal"] == rec["source"] and
                bool(item["rtl"]) == ((i-lo) % step == 0), "wrong cohort")
        inputs = subset(plan, study)
        decision_again = choose(study, inputs, rec["prices"])
        require(decision_again == rec["decisions"], "selection changed")
        replay_inputs.append(inputs)
        rows.append((dict(offers=plan["offers"],metrics=item["metrics"],rtl=item["rtl"]),
                     decision_again))
    require(len({x["parent"] for x in replay_inputs}) == hi-lo, "repeated parent")
    if policy:
        from cross_rank import replay
        replay(study, decision, replay_inputs, book)
    result = dict(study=study, source=sha(audit), commitments=sha(buf),
                  proposal_seconds=charges(study, data, summary, decision),
                  budgets={name:[len(r["offers"][name]) for r, _ in rows] for name in SOURCES[study]})
    for kind in ("metrics", "rtl"):
        selected = [(row, rec) for row, rec in rows if row[kind]]
        result[kind] = {mode:outcomes(selected, kind, study, mode) for mode in ("all", "shared")}
    return result


def test():
    """Exercise score ties, unmatched cells, late graphs and failed implementations."""
    sources = SOURCES["grouped"]
    fake = []
    for i in range(4):
        offers = {}
        prices = {}
        for name in sources:
            entry = dict(score=[100, 20], cell=0 if name != "actor" or i else 1,
                         graph=name+"0")
            entry["area"], entry["delay"] = gate_score(entry)
            offers[name] = [entry, dict(entry, graph="0"+name)]
            prices[name] = {k:[gate_score(x) for x in offers[name]] for k in ("hand", "learned")}
        selected = choose("grouped", dict(offers=offers), prices)
        require((selected["cell"] is None) == (i == 0), "shared cell")
        offers["standard"] = [dict(graph="standard")]
        m = {x["graph"]:dict(area=100., slack=.05) for items in offers.values() for x in items}
        m["actor0"] = [dict(area=75., slack=.2), dict(error="failed"),
                       dict(area=50., slack=-.1), dict(area=110., slack=.2)][i]
        fake.append((dict(offers=offers, metrics=m), selected))
    all_cases = outcomes(fake, "metrics", "grouped", "all")
    shared = outcomes(fake, "metrics", "grouped", "shared")
    levels = all_cases["levels"]["actor"]["learned"]
    require(levels["failed"] == levels["late"] == 1 and levels["misses"] == 2
            and levels["tie_sets"] == levels["digest_tie_changes"] == 4
            and all_cases["digest_ties"]["learned"]["gain_delta_pp"][0] == 0.
            and levels["gain_pct"][0] == 6.25
            and levels["signed_pct"][0] == 3.75 and shared["supported"] == 3 and
            shared["levels"]["actor"]["learned"]["signed_pct"][0] == -2.5,
            "unmatched or failed parents lost")
    print("exploratory crossover checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", nargs="?", choices=COHORTS)
    p.add_argument("folder", nargs="?", type=Path, help="commitment and output directory")
    p.add_argument("original", nargs="?", type=Path, help="source directory with receipts")
    p.add_argument("--write", action="store_true")
    p.add_argument("--book", type=Path, default=Path("studies/microcode/banks52.json.gz"))
    p.add_argument("--policy", action="store_true")
    a = p.parse_args()
    if not a.study:
        require(not (a.policy or a.write), "missing data")
        test()
    else:
        require(a.folder and a.original, "missing trial")
        report = run(a.study, a.folder, a.original, a.policy, a.book)
        path = a.folder/(a.study+".json")
        packed = raw(report)+b"\n"
        if a.write:
            path.write_bytes(packed)
        else:
            require(path.read_bytes() == packed, "different crossover scores")
        print(a.study, "cold seconds", report["proposal_seconds"]["full_cold"])
        for part in ("metrics", "rtl"):
            for mode in ("all", "shared"):
                s = report[part][mode]
                print(part, mode, s["supported"], "/", s["parents"],
                      "generation with structural ranking", s["structure"]["generation_other"])
        print("crossover report", sha(packed))

"""Recompute paired effects and topology novelty from the sealed programs."""
from carry_report import (
    Counter, Path, argparse, best, contest, gzip, interval, json, load, np, paired, raw, require, sha,
)
from attribution import label
from paired_controls import arrays, comparison
from functools import lru_cache

HERE = Path(__file__).resolve().parent
ARMS = ("generated", "mirror", "blocked", "singles", "conditioned", "analytic",
        "grid", "lines", "standard", "ripple")
NEW = ("new_actor", "new_mirror")


@lru_cache(None)
def options(m):
    ids = range(1, m+1)
    return {tuple(max(1, j-s) for j in ids) for s in range(m)} | {
        tuple(j & -j for j in ids), tuple(m if j == m else 1 for j in ids),
        tuple(2 if j % 2 == 0 else 1 for j in ids), tuple(1+(j-1) % 4 for j in ids)}


@lru_cache(None)
def classify(jumps):
    """Test membership block by block independently of the synthesis code."""
    require(len(jumps) in (11, 15, 23, 31) and
            all(1 <= z <= j for j, z in enumerate(jumps, 1)), "illegal predecessor")
    offset = 1
    outside = crossing = False
    while offset <= len(jumps):
        part = jumps[offset-1:2*offset-1]
        outside |= part not in options(len(part))
        crossing |= any(d > j for j, d in enumerate(part, 1))
        offset *= 2
    require(outside or not crossing, "inconsistent membership")
    return outside, crossing


@lru_cache(None)
def distance(jumps):
    """Fewest predecessor replacements to enter the product of grouped actions."""
    offset = 1
    changed = 0
    while offset <= len(jumps):
        local = jumps[offset-1:2*offset-1]
        changed += min(sum(a != b for a, b in zip(local, option, strict=True))
                       for option in options(len(local)))
        offset *= 2
    require(bool(changed) == classify(jumps)[0], "inconsistent topology distance")
    return changed


def diversity(rows, arm, k):
    """Count distinct wiring programs, ignoring the identity of the selected cell."""
    by_width = {}
    for width in sorted({r["plan"]["width"] for r in rows}):
        cohort = [r["plan"]["offers"][arm][:k] for r in rows if r["plan"]["width"] == width]
        hist = Counter(tuple(e["jump"]) for offers in cohort for e in offers)
        outside = {z for z in hist if classify(z)[0]}
        sizes = Counter()
        for z, count in hist.items():
            sizes[distance(z)] += count
        by_width[width] = dict(parents=len(cohort), tickets=sum(hist.values()),
                               distinct=len(hist), distinct_off_atlas=len(outside),
                               modal_tickets=max(hist.values()), distance_histogram=dict(sizes))
    return by_width


def first_choice(rows, data, boot, target, rival):
    """Descriptive decomposition using programs committed before measurement."""
    x, y, base = (data[tag] for tag in (target, rival, "standard"))
    delta = paired(x, base).clip(min=0)-paired(y, base).clip(min=0)
    signed = paired(x, y)
    strata = []
    for r in rows:
        offers = r["plan"]["offers"]
        a, b = offers[target][0], offers[rival][0]
        strata.append(label(a, b))
    require(np.all(delta[np.array(strata) == "identical"] == 0), "same graph, different score")
    summary = {}
    for name in ("identical", "encoding", "body", "topology_only"):
        where = np.array(strata) == name
        common = where & np.isfinite(x) & np.isfinite(y)
        summary[name] = dict(parents=int(where.sum()), comparable=int(common.sum()),
            wins=int((common & (x < y)).sum()), losses=int((common & (x > y)).sum()),
            gain_contribution_pp=interval(where * delta, boot),
            signed_contribution_pct=interval(where * signed, boot))
    require(sum(d["parents"] for d in summary.values()) == len(rows), "missing first ticket")
    return summary


def novelty(rows, kind, k, arm, boot):
    stats = Counter()
    gains = []
    for r in rows:
        selected = r["plan"]["offers"][arm][:k]
        flags = [classify(tuple(e["jump"])) for e in selected]
        fees = [r[kind][e["graph"]] for e in selected]
        areas = [m["area"] if m.get("slack", -1) >= 0 else float("inf") for m in fees]
        x = min(areas)
        y = best(r, kind, "blocked", k)
        outside = np.isfinite(x) and all(v[0] for a, v in zip(areas, flags) if a == x)
        victory = bool(outside and np.isfinite(y) and x < y)
        winning_cells = {e["cell"] for e, a in zip(selected, areas) if a == x}
        same_cell = any(e["cell"] in winning_cells and r[kind][e["graph"]].get("slack", -1) >= 0
                        for e in r["plan"]["offers"]["blocked"][:k])
        stats.update(parents=1, tickets=len(selected), off_atlas=sum(w[0] for w in flags),
                     crossing=sum(w[1] for w in flags), any_off=int(any(w[0] for w in flags)),
                     any_crossing=int(any(w[1] for w in flags)), winners_off=int(outside),
                     novel_win=int(victory), novel_recovery=int(outside and not np.isfinite(y)),
                     novel_win_with_feasible_same_cell=int(victory and same_cell))
        gains.append(100.*(1.-x/y) if victory else 0.)
    return dict(counts=dict(stats), novel_gain_over_blocked_pct=interval(np.array(gains), boot))


def metrics(rows, kind):
    boot = np.random.default_rng(690113).integers(0, len(rows), (4096, len(rows)), dtype=np.int32)
    bills = [m for r in rows for m in r[kind].values()]
    out = dict(parents=len(rows), graphs=len(bills), failures=sum("area" not in m for m in bills),
               late=sum(m.get("slack", 0) < 0 for m in bills))
    for k in (1, 3):
        methods = (*ARMS, *NEW) if k == 1 else ARMS
        data = arrays(rows, kind, k, methods)
        target = "generated"
        stats = contest(rows, kind, methods, "standard", target, k, boot)
        stats["paired"] = {name:comparison(data, target, name, "standard", boot)
                           for name in ARMS if name != target}
        stats["novelty"] = {name:novelty(rows, kind, k, name, boot)
                            for name in methods if name != "ripple"}
        if k == 1:
            stats["new_pair"] = comparison(data, *NEW, "standard", boot)
            stats["by_change"] = {tag:first_choice(rows, data, boot, target, tag)
                                  for tag in ("mirror", "blocked", "singles", "conditioned", "grid")}
            stats["by_change"]["new_pair"] = first_choice(rows, data, boot, *NEW)
        stats["diversity"] = {tag:diversity(rows, tag, k) for tag in methods if tag != "ripple"}
        out[str(k)] = stats
    return out


def compact(r):
    return dict(index=r["index"], plan=r["plan"], nodes=r["symbolic"], metrics=r["metrics"],
                rtl={h:{k:v for k,v in m.items() if not k.endswith("cpu")}
                     for h,m in r["rtl"].items()},
                charges={k:r[k] for k in ("setup", "proof", "map_cpu", "rtl_cpu", "peak")})


def check(r, row):
    p = r["plan"]
    require(row["digest"] == p["parent"] and row["width"] == p["width"] and r["nodes"] > 0
            and p["seal"] == sha(raw(p["offers"])) and
            p["cpu"]+r["charges"]["setup"] < 180., "receipt")
    addresses = set()
    require(set(p["offers"]) == set(ARMS[:-1]+NEW), "changed arms")
    for tag, entries in p["offers"].items():
        names = {e["graph"] for e in entries}
        require(1 <= len(entries) <= 3 and len(entries) == len(names), "budget")
        addresses.update(names)
        for e in entries:
            require(len(e["jump"]) == row["width"]-1, "wrong circuit size")
            outside, _ = classify(tuple(e["jump"]))
            if tag in ("blocked", "grid", "lines", "standard"):
                require(not outside, "invalid grouped program")
            if tag in NEW:
                require(len(entries) == 1 and outside != p["diagnostics"][tag]["fallback"],
                        "changed novelty selection")
    require(addresses == set(r["metrics"]) and
            set(r["rtl"]) == (addresses if r["index"] in (3488, 3536) else set()),
            "implementation coverage")
    for m in r["rtl"].values():
        require("error" in m or m.get("cec") is True, "mapped equivalence missing")


def analyze(payload, bank, proof, replay, native):
    rows = payload["records"]
    cfg = payload["config"]
    require(cfg["book"] == sha(raw(bank)) and cfg["fold"] == "train" and
            (cfg["start"],cfg["end"],cfg["cap"],cfg["rtl_every"]) == (3488,3584,3,48) and
            cfg["protocol"] == sha((HERE/"REWIRE_PLAN.md").read_bytes()) and
            cfg["source"] == sha((HERE/"allow-grouped.json").read_bytes()) and
            cfg["writer"] == sha((HERE/"writer-grouped/writer.json").read_bytes()),
            "trial configuration")
    require([r["index"] for r in rows] == list(range(3488, 3584)), "missing parent")
    train = bank["parts"]["train"]
    assigned = {train[i]["digest"] for i in range(3488, 3584)}
    previous = {train[i]["digest"] for i in (*range(3200, 3458), *range(3584, 3800))}
    require(len(assigned) == 96 and assigned.isdisjoint(previous), "overlapping experiment parents")
    if proof or replay:
        from rewire_trial import config, library, plan, reconstruct, runners, torch, validate
        from carry_trial import lab
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        require(config(bank) == cfg, "implementation changed")
        lib = library()
        if replay:
            tools = runners(native)
    charges = Counter()
    events = {name:Counter() for name in ("generated", "singles", "mirror", "analytic")}
    for j, r in enumerate(rows):
        row = bank["parts"]["train"][r["index"]]
        check(r, row)
        p = r["plan"]
        charges.update({k:r["charges"][k] for k in ("proof", "map_cpu", "rtl_cpu")})
        charges.update(proposal=p["cpu"])
        for tag, counter in events.items():
            counter.update(p["diagnostics"][tag])
        if j < replay:
            again = plan(row, lib, *tools)
            require(again["seal"] == p["seal"] and raw(again["diagnostics"]) == raw(p["diagnostics"]),
                    "policy replay at "+str(r["index"]))
        if proof:
            values, pool = reconstruct(row, lib, p)
            require(set(pool) == set(r["metrics"]) and validate(values, row["width"], pool) > 0,
                    "BDD verification")
            for h, m in r["rtl"].items():
                if m.get("cec"):
                    require(sha(lab.verilog(pool[h])) == m["candidate"] and
                            sha(lab.verilog(pool[p["anchor"]])) == m["spec"], "RTL digest")
    return dict(settings=cfg, cpu=dict(charges), events=events,
                max_proposal_with_startup=max(r["plan"]["cpu"]+r["charges"]["setup"] for r in rows),
                peak_process_kib=max(r["charges"]["peak"] for r in rows),
                fallback={k:sum(r["plan"]["diagnostics"][k]["fallback"] for r in rows) for k in NEW},
                metrics=metrics(rows, "metrics"), rtl=metrics([r for r in rows if r["rtl"]], "rtl"))


def run(a):
    receipts = a.folder/"receipts.json.gz"
    results = a.folder/"results.json"
    bank = json.loads(gzip.decompress(a.book.read_bytes()))
    if a.export:
        cfg, rows = load(a.export)
        payload = dict(config=cfg, records=[compact(r) for r in rows])
        buf = gzip.compress(raw(payload)+b"\n", mtime=0)
    else:
        buf = receipts.read_bytes()
        payload = json.loads(gzip.decompress(buf))
    report = analyze(payload, bank, a.proof, a.replay, a.native)
    report["audit_sha256"] = sha(buf)
    if a.export:
        a.folder.mkdir(parents=True, exist_ok=True)
        receipts.write_bytes(buf)
        results.write_bytes(raw(report)+b"\n")
    else:
        require(raw(report)+b"\n" == results.read_bytes(), "different analysis")
    for mode in ("metrics", "rtl"):
        data = report[mode]
        print(mode, data["parents"], "parents", data["graphs"], "graphs")
        for k in ("1","3"):
            for ref in ("mirror","blocked"):
                print(k, ref, data[k]["paired"][ref])
            print(k, "novel", data[k]["novelty"]["generated"])
    print("replayed", a.replay, "BDD", a.proof, "report", sha(raw(report)+b"\n"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--export", type=Path)
    p.add_argument("--book", type=Path, default=Path("studies/microcode/banks52.json.gz"))
    p.add_argument("--proof", action="store_true")
    p.add_argument("--native", type=Path)
    p.add_argument("--replay", type=int, default=0)
    args = p.parse_args()
    require(0 <= args.replay <= 96 and (args.native is not None or not args.replay), "replay")
    run(args)

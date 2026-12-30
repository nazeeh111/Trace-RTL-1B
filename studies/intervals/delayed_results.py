"""Check retained proof counts and decompose the two-step stopping comparison.

The original two-step experiment preselected active and stopped controls.
The additive breakdown below is an exploratory analysis of the same rows.
It needs NumPy and the archived receipts, with no implementation tools.
"""
from audit_results import read, verify_weights
from paired_controls import (
    Path, analyze, argparse, arrays, gzip, interval, json, load, np, paired, raw,
    require, sha,
)


def proof_counts(rows, labels):
    order = [r["index"] for r in labels]
    train = {r["parent"] for r in labels}
    trial = {r["plan"]["parent"] for r in rows}
    require(order == list(range(3200, 3456)) and len(train) == 256 and
            [r["index"] for r in rows] == list(range(3712, 3800)) and
            len(trial) == 88 and train.isdisjoint(trial), "different parents")
    require(all(r["nodes"] > 0 for r in rows) and all(r["symbolic"] > 0 for r in labels),
            "missing decision diagram counts")
    for r in rows:
        ids = {m["graph"] for entries in r["plan"]["offers"].values() for m in entries}
        require(ids == set(r["metrics"]) and
                (ids if (r["index"]-3712) % 19 == 0 else set()) == set(r["rtl"]),
                "incomplete mapping")
    rtl = [m for r in rows for m in r["rtl"].values()]
    for m in rtl:
        if "error" in m:
            continue
        require(m["cec"] is True and len(m["evidence"]) == 2 and all(
            len(h) == 64 and len(bytes.fromhex(h)) == 32
            for h in (*m["evidence"], m["spec"], m["candidate"])), "missing RTL digest")

    def census(measures):
        return dict(labels=len(measures), failed=sum("area" not in m for m in measures),
                    late=sum(m.get("slack", 0) < 0 for m in measures))

    return dict(fit_and_selection=census([m for r in labels for m in r["metrics"].values()]),
                trial=census([m for r in rows for m in r["metrics"].values()]),
                rtl=census(rtl), rtl_indices=[r["index"] for r in rows if r["rtl"]],
                pre_and_post_cec=sum(m.get("cec") is True for m in rtl),
                bdd_peak=max(r["nodes"] for r in rows))


def breakdown(rows, kind, fixed):
    """Subtract common-reference gains using the same parents on both sides."""
    names = ["delayed", "myopic"]
    if fixed:
        names = ["fixed_"+tag for tag in names]
    controls = ["play_"+tag for tag in names]
    costs = arrays(rows, kind, 1, [*names, *controls, "standard"])
    boot = np.random.default_rng(690113).integers(0, len(rows), (4096, len(rows)), dtype=np.int32)
    outcomes = {}
    for score in ("gain", "signed"):
        values = {tag:paired(bills, costs["standard"]) for tag, bills in costs.items()}
        if score == "gain":
            values = {k:v.clip(min=0) for k, v in values.items()}
        a, b, p, q = (values[t] for t in [*names, *controls])
        components = dict(forced=a-b, stopping_delayed=p-a, stopping_myopic=q-b,
                          differential_stopping=(p-a)-(q-b), stopped=p-q)
        require(np.allclose((a-b)+(p-a)-(q-b), p-q, atol=1.e-10, rtol=0),
                "decomposition mismatch")
        outcomes[score+"_pp"] = {k:interval(v, boot) for k, v in components.items()}
    return outcomes


def run(study):
    root = study/"returns"
    verify_weights(root)
    for name, item in read(study/"writer-delayed/writer.json")["files"].items():
        require((study/"writer-delayed"/name).read_bytes() == (root/"models"/name).read_bytes()
                and item["sha256"] == sha((root/"models"/name).read_bytes()), "different writer")
    source = root/"journeys"
    rows, report = load(source)
    records = json.loads(gzip.decompress((source/"receipts.json.gz").read_bytes()))["records"]
    labels = json.loads(gzip.decompress((root/"labels/journeys.json.gz").read_bytes()))["records"]
    evidence = proof_counts(records, labels)
    require(evidence["bdd_peak"] == report["resources"]["peak_bdd_nodes"], "changed BDD peak")
    effects = analyze(rows, "journeys", report)
    results = {}
    for kind in ("metrics", "rtl"):
        subset = [r for r in rows if r[kind]]
        results[kind] = {name:breakdown(subset, kind, fixed) for name, fixed in
                         (("choice", False), ("fixed", True))}
        force = report[kind]["standard"]["1"]["arms"]["myopic"]
        require(results[kind]["choice"]["gain_pp"]["forced"] == force["target_minus_arm_gain_pp"],
                "different primary comparison")
    return dict(receipts=report["audit_sha256"], evidence=evidence, comparisons=effects,
                decomposition=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path, help="directory containing returns and writer-delayed")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", type=Path)
    mode.add_argument("--check", type=Path)
    a = p.parse_args()
    report = run(a.study)
    data = raw(report)+b"\n"
    if a.write:
        a.write.write_bytes(data)
    else:
        require(data == a.check.read_bytes(), "different delayed report")
    print(report["evidence"])
    print(report["decomposition"]["metrics"])
    print("delayed report", sha(data))

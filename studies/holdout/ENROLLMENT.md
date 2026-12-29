# Which processor blocks can we check?

[Sample registration](README.md) · [Frozen experiment](PROTOCOL.md) · [Exact evaluation code](https://github.com/nazeeh111/Trace-RTL-1B/commit/f74f3fb6fab6b8bdd8725dc5fcc3474b7bcff393) · [Receipts](enrollment.json)

The frozen study starts with 27 primary datapaths and 15 additional modules. **Eight primary and nine additional blocks in 11 repositories reached the implementation screen.** All 42 entries stay in the deployment denominator. No implementation scores entered the decision.

| Step | Count |
|---|---:|
| Files specified before acquisition | 42 |
| Excluded by dependency, state or prior family review | 11 |
| Rejected by the source, tool, port or definedness checks | 11 |
| Two agreeing translations with proof and an unconditional boundary | 20 |
| Of these, rejected for matching operation profiles | 3 |
| Enrolled | 17 |

The [source manifest](sources.json) covers 105 files, including license texts, package definitions, headers and dependency evidence. The [unit manifest](units.json) records default elaborations and explicit exclusions. Follow each repository's terms, keep notices intact and keep the reconstructed RTL and detailed reports local. The Snitch IPU source carries [SHL-0.51](https://spdx.org/licenses/SHL-0.51.html) headers and credits the previously evaluated Ibex ALU. We excluded it before translation. We retained the reset port restriction, did not disable default pipeline stages and supplied no missing configuration by hand.

The [qualification ledger](eligibility.json) includes proof hashes, overlaps and errors. The [timing log for screening](screen-costs.json) covers the first screening pass only. The case identifiers match the [original sample](subjects.json). Among the 20 proved inputs, eight had a recoverable operation profile. Of the 57 earlier panel entries, seven had one. The [screen](families.py) combines these with two synthetic logic inventories, source hashes, graph fingerprints and simulation signatures. Two arithmetic projections matched `core02_1`. Another matched `core01_1` and also shared its simulation signature. The 17 retained modules range from 34 to 3,644 AND nodes. A missing match does not establish independence. We use repository as the family unit for the retained sample. The data include educational designs and this sample has limited coverage of complex production datapaths.

## Reconstruct and rerun

Use a dedicated Linux workspace. Follow the [CPU setup](../cpu/README.md) for the pinned `SV2V`, the [evaluation setup](../README.md) for the compact comparison models and the [V3 build](../liveness/README.md#try-it). Install V1, V2 and V3 for the full comparison. Use the exact CPU toolchain, one thread per worker and the stated environment. The online step fetches the pinned public inputs. The rest is offline.

```sh
set -eu
h=studies/holdout
work=$(mktemp -d)
python3 "$h/panel.py" --verify --compact "$compact"
python3 "$h/cohort.py" "$work/data" --online --sv "$SV2V"
python3 "$h/enrollment.py" "$work/data"
trace_v3_panel() {
    python3 "$h/panel.py" --compact "$compact" --nangate45-2ns \
        --input "$work/data" --out "$work/mapped" "$@"
}
trace_v3_panel --references-only
trace_v3_panel --existing --arms respond strongword smallresponse blindresponse
python3 parity/fetch_rc.py "$work/platform"
trace_v3_panel --existing --layouts "$work/routed" --platform "$work/platform" \
    --arms respond strongword smallresponse blindresponse
```

The four named arms give a subset. Remove `--arms` and its arguments from both commands for all 59. The reference screen is shared. Add `--only` with enrolled identifiers for a subset of inputs, and use distinct cases for concurrent workers. Completed steps check their request hashes on resume. For the diagnostic of late defaults add `--recovery` to the two `--existing` commands. Never use its output for deployment. The primary endpoint requires a win over the complete verified mapping portfolio and both routed references. The ordinary per-attempt ABC result cannot authorize installation.

## Check an individual delivery

The [ALU replay](results/core12_1/README.md) compares a clean optimization with an independent run and the panel's two physical implementations. For a local routed result include `--platform "$work/platform"` in both optimization and replay. The separate `native.py` diagnostic uses OpenROAD's native sizing on all sides. Its results are ineligible for the registered comparison.

To audit a run without redistributing RTL, create a compact receipt bundle and recompute the comparisons. Partial results retain missing entries. Reserve the full conclusion until every relevant entry is available.

```sh
python3 "$h/receipts.py" "$work/counts.json.gz" --build "$work/mapped" --routes "$work/routed" --name cpu
python3 "$h/effects.py" "$work/counts.json.gz" "$work/stats.json.gz"
python3 "$h/effects.py" "$work/counts.json.gz" "$work/stats.json.gz" --compare
python3 "$h/test_effects.py"
```

# Which processors can we evaluate?

The [roster](subjects.json) was fixed before the [160 configurations](frozen.json) and [implementation protocol](protocol.json). We published [the freeze](https://github.com/nazeeh111/Trace-RTL-1B/commit/2c176a85a2b2f706ce0fa9de4fdde170fb4108b4) before acquiring these targets. The [enrollment record](enrollment.json) binds the subsequent [license and file digests](sources.json), [compilation units](units.json), [decisions](eligibility.json), [overlap summary](exclusions.json) and [cases](cases.json) to that freeze.

| Population | Selected | Cleared for scoring | Retained at zero |
|---|---:|---:|---:|
| Primary processor datapaths | 34 | 13 | 21 |
| Additional processor blocks | 31 | 16 | 15 |
| Prior lineage diagnostics | 4 | 2 | 2 |
| GPU diagnostics | 2 | 2 | 0 |

Use `group` in the roster to identify the diagnostic populations. In the cases file, `group` instead denotes the original datapath or additional-block category. Diagnostic results never contribute to either processor estimate. Treat different repositories as separate families within each processor population after exclusions. This is an operational grouping. Common ancestry may go undetected.

For primary datapaths we excluded seven for state, assumptions or black boxes, four for clocked logic, three for external include paths, two for both clocking and paths, and one for environment dependence. Four more shared an operation fingerprint with an earlier circuit. This leaves 13 with 676 to 28,920 AND nodes. The maximum possible full-population mean is bounded above by 13/34 even if every eligible result approaches zero area.

Additional exclusions were four for external paths, three for clocks, one for both, three for undefined behavior, two for state, assumptions or black boxes, one proof-tool rejection and one duplicate tree fingerprint. The tool rejection on `chip30_2` occurred at the SAT module selection step. It supplies no evidence for or against equivalence. In a preliminary reconstruction `chip21_1` lacked a transitive multiplier dependency. The default implementation from the exact pinned revision was included and the block qualified twice before scoring. No macro, constant specialization, clock, constraint or assumption was added. The two excluded lineage subjects contained clocked logic.

All 38 projects had a license receipt. The 143 hashes include notices and support files. The enrollment uses 18,546 earlier labels across source, translation, structure, behavior and operation inventories. An extra check compares controllers having two to eight input bits and up to 16 output bits with earlier real and synthetic controllers. Neither of the two inputs in scope matched a whole controller. One had a matching output column. Partial overlap, common subcircuits, public pretraining exposure and the small eligible sample all limit the strength of any generalization claim.

## Reconstruction

Use the [pinned toolchain](../cpu/README.md), the [registration instructions](REGISTRATION.md) and the [earlier input reconstruction](../holdout/ENROLLMENT.md#reconstruct-and-rerun). Let `earlier` point to the directory produced by `cohort.py`. Set `SV2V` to the checked translator. Use a dedicated working directory outside the checkout. Keep the private index, upstream sources and per-design workspaces local.

```sh
set -eu
work=$(mktemp -d)
t=studies/transfer
c=studies/choicecontrol
python3 -S "$c/overlap.py" --check "$c/results/overlap.json" \
  --private "$work/index.json" > "$work/aggregate.json"
cmp "$c/results/overlap.json" "$work/aggregate.json"
trace_intake() {
    python3 "$t/intake.py" "$work/panel" --sv "$SV2V" \
        --earlier "$earlier" --index "$work/index.json" "$@"
}
trace_intake --online
trace_intake --recheck
```

The online pass fetches pinned files and checks their hashes. Rerun it on interruption. The second pass is offline. [Screening times](screen-costs.json) include both translations and the ordered check for the final set of units. The subsequent validation pass, preliminary reconstruction and network time are separate.

With `assets`, `abc` and `compact` as in the [registration](REGISTRATION.md#reconstruct-the-complete-registration), run the following from the repository root.

```sh
export TRACE_APPROX="$PWD/studies/challenger/_approx.so"
trace_registered_trial() {
    python3 "$t/arena.py" --nangate45-2ns --material "$assets" \
        --compact "$compact" --abc "$abc" --panel-weights "$assets/challenger/inference" \
        --parts "$assets/liveness/common56/policy" --prior "$assets/experts/v2/policy" \
        --critic "$assets/forest/crit85" --extensions "$assets/outcomes" \
        --input "$work/panel" --out "$work/mapped" "$@"
}
trace_registered_trial --references-only
trace_registered_trial --existing --arms assembled_posterior_routed abc_direct \
    abc_partition strongword strongsearch assembled_conventional respond \
    unchanged compact int8v2 q25 q35 editor
```

To limit a run, append `--only` and eligible identifiers to both commands. Use separate processes for memory-intensive policies. For each strict mapped winner, install the platform with `python3 parity/fetch_rc.py "$work/platform"` and run

```sh
trace_registered_trial --existing --arms "$arm" --only "$id" \
    --platform "$work/platform" --layouts "$work/routed"
python3 "$t/transfer_results.py" "$work/public.json.gz" \
    --build "$work/mapped" --routes "$work/routed" --summary "$work/table.json.gz"
python3 "$t/transfer_results.py" "$work/public.json.gz"
```

The [public checker](transfer_results.py) replays registration, ordered-specification, verification, feedback, mapping and route-receipt checks. It excludes raw designs. It cannot authenticate a dishonest experimenter. Rebuild inputs and run independent tool instances to reproduce the evidence. An absent result on a qualified input prevents that endpoint from receiving an aggregate. The paired bootstrap uses 10,000 whole-family draws with replacement, PCG64 seed 3159. See the [preregistered outcomes](REGISTRATION.md#outcomes) for the denominators and the distinction between the guarded local optimizer and native repair in this experiment.


# Prospective CPU evaluation

[The original protocol](../forge/evaluation/PROTOCOL.md) and its 34 optimization programs were frozen at [e3c507f](https://github.com/nazeeh111/Trace-RTL-1B/commit/e3c507f26bf5caa2f89cd7bee7bed9944582cf9b) before the developer opened this collection. The collector had already finished sourcing the modules, recording exclusions and proving the normalized instances. The compiler, weights and scoring rules are unchanged. The [normalized source registry](../forge/evaluation/normalized.json) identifies evaluation inputs by exact bytes and top name.

## Which designs are new?

The [primary set](cpu-cases.json) contains 25 combinational blocks from eight previously unused CPU repositories. They range from 329 to 9,566 AND nodes in an and-inverter graph. The source roles include decoding, arithmetic, shifting, memory and control. Several come from the same project. Use repositories as clusters. The per-instance family labels group related operations and were assigned by role on opening the collection. They do not guarantee that, for example, addition was absent in training.

The collector screened 40 candidates. The [reconstruction kit](cpu/README.md) records the source files, versions, licenses, semantic boundary, unoptimized SAT proofs, rejections, prior overlap checks and the limitations of normalization. The normalized designs are binary combinational projections of specific upstream configurations. Equivalence to the normalized design says nothing about unmodeled configurations, clock cycles or the correctness of a processor. We reran the full build and checked all 25 instances against their original commitments, including the raw hashes and the simulated and structural fingerprints. Membership in the panel never guarantees eligibility for the optimizer.

## Reproduction

Follow the [setup](../forge/README.md) and [training notes](../forge/TRAINING.md) for the environment, library, expert shards and local comparison models. Build all native components and verify the freeze. Run from the project root. Set `d` to a fresh absolute working directory. Use `$d/cpu` as the scratch directory for the [kit instructions](cpu/README.md) and set `KIT` to the absolute path to `studies/cpu`. Keep the rebuilt inputs outside Git. Set `compact` to the directory with the pinned model runtimes and `platform` to the verified Nangate45 routing platform.

```sh
make -C forge
python3 forge/evaluation/lock.py
python3 studies/register.py "$d/cpu"
python3 studies/bounded.py "$d/cpu" "$d/cpu/cases.json" "$d/cpu-results" \
  --nangate45-2ns --store-rtl --references-only
python3 studies/bounded.py "$d/cpu" "$d/cpu/cases.json" "$d/cpu-results" \
  --nangate45-2ns --store-rtl --existing --compact "$compact"
python3 forge/evaluation/measure.py "$d/cpu-results" "$d/cpu/cases.json" "$d/cpu-summary.json"
python3 forge/evaluation/route_panel.py "$d/cpu" "$d/cpu/cases.json" "$d/cpu-results" \
  "$platform" "$d/routes" --nangate45-2ns --arms trace int8
```

An invocation can cover a subset of cases or programs with `--only` or `--arms`. Resume with the same files and environment. Use disjoint case or case/program assignments for parallel jobs. Exact reuse of verification work is possible within a process on the same design. Separate workers may spend more CPU. Record incurred and standalone costs. No official results come from edited weights, adjusted timing constraints, cherry-picked source variants or attempts after the three slots.

### Search interruption and cost correction

Use CPython 3.11 on Linux in a separate process. Run `python3 studies/check_bounds.py` before a long evaluation. The wrapper calls the frozen evaluator with its original recipes and weights. It adds a CPU timer inside each proposal. The existing boundary check includes child CPU time and rejects late results. The timer interrupts Python code, including recursive backtracking, when it regains control. Child processes and long native calls can delay interruption. Record overshoots. Each worker must own a disjoint set of cases and programs. The [preemptible local command](safe_local.py) accepts the same arguments as [the frozen CLI](../forge/evaluation/local.py).

The optional `cells` arm on `aq_idu_id_decd` entered recursive search in `closure` and never returned to its budget check. We interrupted the process and a duplicate resume. The [cost ledger](overruns.json) records the lifetime readings, their overlap with 19 completed arms and a lower bound on unreceipted CPU use. The first interrupted worker alone accumulated over 143 CPU hours **outside** those completed receipts. Neither process emitted a candidate for this arm. A diagnostic replay of the same slot hit the internal timer at 180.84 CPU seconds. Both subsequent slots were unavailable. This arm returns the input, with zero savings. Include the separate overhead in computing the cost of the study.

## Previously screened public benchmarks

The original 40 RTL-OPT and 86 Yosys inputs have separate denominators. Obtain the RTL-OPT `benchmark` directory at `25e4bbe052f02fde7f34eb8c3e37a7656e7dce20` and Yosys `tests/simple` at the Yosys 0.33 release. Set `rtlopt` and `simple` to these paths.

```sh
python3 forge/evaluation/public_inputs.py "$rtlopt" "$simple" "$d/public"
python3 studies/bounded.py "$d/public" "$d/public/cases.json" "$d/public-results" \
  --nangate45-2ns --store-rtl --references-only
python3 studies/bounded.py "$d/public" "$d/public/cases.json" "$d/public-results" \
  --nangate45-2ns --store-rtl --existing --compact "$compact"
python3 forge/evaluation/defaults.py "$d/public" "$d/public-results" "$d/parameters"
python3 studies/parameters.py "$d/public" "$d/parameters"
python3 studies/bounded.py "$d/parameters" "$d/parameters/registered.json" \
  "$d/parameter-results" --nangate45-2ns --compact "$compact" --store-rtl
```

The raw eligibility screen admitted seven RTL-OPT inputs and one Yosys input. The [elaboration study](elaboration.json) found [11 additional configurations](parameter-cases.json) that pass the exact same elaboration twice, full defined-input SAT, EQY and simulation. This is a separate cohort. Two elaborations timed out. The replay script checks every locked default specialization and ignores any further successes. Original parameterized sources remain unchanged.

## Secondary floorplan experiment

In the primary placement protocol the default OpenC906 rounding block failed with OpenROAD GPL-0302. For the 64 µm square the tool recommended a placement density of at least 0.44. The protocol specifies 0.40. The layout included 597 port buffers. The primary failure remains recorded. For follow-up only, [buffered.py](buffered.py) applies the same sizing rule after adding the cost of one BUF_X1 per interface bit to the **default** area. All compared implementations use the resulting common die, timing constraints and routing settings. The source has 611 interface bits, so the follow-up uses an 80 µm square. No die reduction or silicon measurement can be inferred.

```sh
python3 studies/buffered.py "$d/cpu" "$d/cpu-results" "$platform" "$d/buffered" \
  --nangate45-2ns --only aq_fadd_double_round --arms trace
```

# Do new circuit proposals survive implementation?

[Population](subjects.json) · [Protocol](protocol.json) · [Frozen settings](frozen.json) · [Intake](intake.py) · [Experiment](arena.py) · [Local optimizer](deploy.py)

The primary policy, `assembled_posterior_routed`, writes a programmable result and state graph for an arithmetic datapath. It predicts which arrangements will survive remapping and physical implementation. A different head handles small controls. On other supported logic it uses the V4 sparse generator and a learned graph estimate. The specialist heads are small. A gain from this combination cannot, by itself, establish a contribution from a billion parameters.

The public roster precedes the software and model lock. Enrollment follows both. Prior processor runs, training banks and their variants are development data. This registration does not use any RTL or scores from the prospective sample.

## Outcomes

For each of the 34 primary files in roster order, let `A` denote the minimum area of a valid timing-feasible reference mapping among the eight fixed recipes. A strict mapped win requires the original ABC reference to pass timing, complete reference checks and an independently verified candidate with smaller area and nonnegative slack. Report `100 (1 − candidate / A)`, otherwise zero. Also show comparisons with ABC. Measure slot one on its own. The search endpoint includes slots one through three with no retries after errors, late results or abstentions.

The primary physical comparison uses the candidate fixed by that search. Independently recheck the full module, rebuild it and route both implementations twice. Repeat for the input with ABC and the best feasible reference recipe. Use the same square, Nangate45 library, virtual 2 ns clock, I/O constraints, placement conditions and native OpenROAD repair. Require consistent, passing equivalence, electrical, timing and routing checks and a strict area improvement against both references. Here area means routed standard-cell area. The [pair evaluator](../../forge/evaluation/route_panel.py) and [repeat policy](repeated.py) define the decision. The local delivery API uses its own guarded sizing policy and is reported separately. Neither result is a silicon measurement.

Retain all exclusions and failed cases at zero. Preserve raw slacks, late proposals, unsupported circuits and timeouts. Mark any outstanding experiments as incomplete. Report all primary rows, the eligible subset and separately the 31 additional blocks, first within repository and then by connected family. Keep the four lineage cases and two GPU blocks diagnostic. Report paired differences, wins, ties and losses. Use 10,000 paired resamples of entire processor families with replacement, NumPy PCG64 seed 3159 and empirical 2.5% and 97.5% quantiles. Show the sensitivity to removing one family.

## Evidence for learning

* Give each method three external submissions and 180 cumulative CPU seconds for construction, including descendants. Charge verification separately. Show actual CPU and GPU use and distinguish setup, first submission and search. Extra internal queries, caches and beam sizes are visible in the frozen settings.
* Compare the primary with each of the 12 named competitors. Report the strongest complete single classical control among `abc_direct`, `abc_partition`, `strongword`, `strongsearch` and `assembled_conventional`. A design-wise best over independent searches receives extra compute. Label that comparison separately. The [additional ABC comparison](competitors.py) includes deterministic partitioned rewrites on larger inputs.
* Include the prior `respond`, the unchanged baseline, the compact and quantized controls, two constrained Qwen models and the local general coding editor. These use the [earlier interface](../holdout/PROTOCOL.md). No hosted coding agent participates.
* Isolate the primary writer by substituting retrieval, imitation or the predecessor. Isolate the estimator by using mapped-only or shuffled feedback. For the sparse component use the same search with earlier weights, disabled, shuffled or shifted updates, and separate imitation, formal feedback and mapping treatments. The [junction constructors](flights.py) and [controller completions](trace_controls.py) are secondary. Never use an optional winner to redefine the primary after enrollment.
* The complete table contains 160 locked configurations. Prioritize qualification and reference synthesis, the primary method, comparable classical and coding baselines, primary ablations and their layouts. Give other interventions separate coverage counts.

## Local use

Start with the [toolchain](../../forge/README.md#run-the-optimizer), including the technology files and the LIB environment variable. Complete the [V3 setup](../liveness/README.md), then install the V4 extensions. This example gives a mapped decision. Use a fresh output directory.

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for f in stitch duplex outcomes forest challenger; do make -C "studies/$f"; done
python3 studies/outcomes/fetch_v4.py --arm full87 --source github
python3 studies/transfer/test_deploy.py
run=$(mktemp -d)
python3 studies/transfer/deploy.py studies/holdout/example.v ArithmeticExample \
  "$run/first" --nangate45-2ns --mapped-only
```

For a physical decision, run `python3 parity/fetch_rc.py "$run/platform"` and replace `--mapped-only` with `--route "$run/platform"` in a fresh run. Read `report.json`. Only the top-level `result.v` is a delivery. The verifier can retain invalid candidates in the audit directories. An accepted result already has an independent check. To repeat it, supply the original source and top in another fresh invocation with the same contract and scope, adding `--replay "$run/first"`. The Python function `deploy.optimize(source_bytes, top, output_directory, contract=deploy.CONTRACT, mapped_only=True)` returns the RTL bytes and receipt. Use one dedicated process per request.

This interface handles only the explicit binary combinational contract. Do not remove sequential boundaries or tie off a clock, reset or mode input to make an unsupported design eligible. Failure to establish an assumption-free equivalence, interface, constraint or improvement returns the original. A failed process is never authority to install its intermediate results.

## Reconstruct the complete registration

For the full comparison, also fetch V2 and all V4 extensions. Prepare the [local Qwen comparators](../../forge/TRAINING.md) in `$compact`. Build the Berkeley ABC revision in [wirebench.py](wirebench.py) from the pinned source archive. In its extracted directory run

```sh
export SOURCE_DATE_EPOCH=1798413135 LC_ALL=C
make -j2 ABC_MAKE_NO_DEPS=1 ABC_USE_NO_READLINE=1 ABC_USE_STDINT_H=1 \
  "OPTFLAGS=-O2 -ffile-prefix-map=$PWD=." abc
sha256sum abc
```

The byte identity is part of [the protocol](protocol.json). Set `abc` to that executable. From the repository root use

```sh
python3 studies/expert/fetch_v2.py --source github
python3 studies/outcomes/fetch_v4.py --arm all --source github
export TRACE_APPROX="$PWD/studies/challenger/_approx.so"
assets=$(mktemp -d)/materials
python3 studies/transfer/prepare.py "$assets"
python3 studies/transfer/protocol.py --nangate45-2ns --abc "$abc" \
  --material "$assets" --compact "$compact" \
  --panel-weights "$assets/challenger/inference" \
  --parts "$assets/liveness/common56/policy" --prior "$assets/experts/v2/policy" \
  --critic "$assets/forest/crit85" --extensions "$assets/outcomes"
```

The last command verifies existing table entries, source files, tool identities and selected checkpoints without opening a target. `--arms` can select a subset. Enrollment must be independently reconstructed before running `arena.py`.

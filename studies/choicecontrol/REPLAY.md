# Reproducing the control writer

Run the blocks in the same shell from the checkout root. Only CPython
3.12 and this checkout are needed
to [replay](portable.py) the published evidence offline. This reconstructs
the source and every submitted graph, checks all rows of each partial
program, validates the local witnesses and recomputes the fallback scores.
It verifies the weight and ledger digests. No EDA tool runs at this stage.

```sh
set -eu
r=studies/choicecontrol
released="$r/results"
export PYTHONDONTWRITEBYTECODE=1
python3 -S "$r/portable.py" "$released"
python3 -S "$r/portable.py" "$released/development"
python3 -S "$r/election.py" "$released"
python3 -S "$r/bundle.py" --check "$released/inference.json"
python3 -S "$r/results_table.py" "$released"
python3 -S "$r/diagnostics.py" "$released" \
  --controls fixed orders catalog ordinary search hand nearest wide joint static_hand
python3 -S "$r/sensitivity.py" "$released"
python3 -S "$r/branches.py" "$released" --arms learned replicate hand
python3 -S "$r/observability.py" "$released"
python3 -S "$r/teacher_audit.py" "$released/interventions.json.gz"
python3 -S "$r/query_replay.py" "$released"
```

Add `--training` to the first command to regenerate the original
whole-program fitting witnesses and check their AIG identities. The
intervention audit checks recorded masks and local choices. Full
counterfactual regeneration is separate. The sensitivity report compares
two checks. Single-output signatures can collide. The NPN groups use
exact signed-permutation classes of active inputs and output phases.
See the [data guide](DATA.md) for the JSON schema and commands to
extract every truth table. To reproduce the signed-permutation classes
for the enrolled corpus, use the [overlap checks](OVERLAP.md).

## Run the writer locally

The [repository setup](../../forge/README.md) provides the Linux x86-64
tools. Use the pinned Nangate45 Liberty through `LIB`, Yosys and its ABC,
OpenSTA and the repository Python dependencies with PyTorch CPU 2.9.1,
PySAT 1.8.dev24 and NumPy 2.5.5. Use a single CPU thread for training
and inference.
The technology library and external RTL are not redistributed here.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
scratch=$(mktemp -d)
export TMPDIR="$scratch"
make -C forge phase/cover.so
python3 "$r/test_invariants.py"
python3 "$r/test_writer.py"
python3 "$r/explain.py" "$released" learned
python3 "$r/infer.py" "$r/example.json" "$scratch/proposals"
python3 "$r/synthesize.py" "$r/example.json" "$scratch/controller"
```

The [proposal interface](INFERENCE.md) returns candidate AIGs without
verification by external tools. The separate synthesis example uses
an explicit Shannon source, checks every candidate and exports Verilog.
The example takes three requests, an enable and a priority mode as
input bits 0 through 4. It returns three grants, a contention flag and
a waiting flag. Each hexadecimal string in the input JSON is an output
truth table. Its bit at position `i` is the value on unsigned input word
`i`. The first string represents bit zero of the output bus. For this
example script, supply 3–7 inputs and 1–8 distinct nonconstant outputs
excluding literals and complementary duplicates. All rows are required.

Use a fresh destination. `result.v` contains module `top` with buses
`control` and `outputs`. The script keeps the source on an unsuccessful
attempt, writes `report.json` and compares the exported Verilog using a
separate Yosys SAT miter. Retaining a source does not certify its area
or timing. This interface has no storage, clock, undefined logic or
environment assumptions. The only timing check is setup against a
fixed virtual clock.

## Verify the released weights

The first [refit](refit.py) command trains the elected query writer from
random initialization using the public intervention ledger. It compares
every loss, learning rate and exported NPZ byte with the release.
No EDA executable is called for this refit. The second command also
checks the other seven models, all diagnostic folds and every recorded
training map. It requires the original EDA environment. Both commands
use new destinations and run only one child at a time.

```sh
python3 -S "$r/refit.py" "$scratch/selected"
python3 -S "$r/refit.py" "$scratch/full" --variants --diagnostics --map
```

To check all fits and diagnostic folds while reusing recorded area and
timing, replace `--map` with `--aggregate`. Repeated histories and
measurements omit CPU fields from equality checks. The model archives
themselves contain no CPU fields. For the paired teacher, the complete
repeat compares the action, fee, mask, feature vector, AIG and measurement
of every recorded intervention. For the older comparison, it requires
the same generator configuration, labels, measurement records and
recovered features before checking the refitted model.

The remaining fitting sections document the underlying individual
commands. They can also generate exploratory fits used during
development. Skip them after the complete check unless you need their
intermediate files.

## Refit the two intervention policies

[The compact ledger](results/interventions.json.gz) includes the paired
numerical observations, program identities and recorded costs. The
commands below also produce exploratory controls and replicas. Only the
weights named by the [sealed protocol](results/lock.json) participate in
the final transfer comparison. These commands use the original training
families, including for the disjoint-family diagnostics. Each validation
fold uses two generators and refits the input normalization on the other
eight. Fold training can resume from local checkpoints.

```sh
paired="$released/interventions.json.gz"
python3 "$r/fit_pairs.py" "$paired" "$scratch/direct-validation" --diagnostic --seed 6311 \
  --kinds measured blind shuffle proxy blind-shuffle blind-proxy
python3 "$r/fit_pairs.py" "$paired" "$scratch/models" --seed 6311 \
  --kinds measured blind shuffle proxy blind-shuffle blind-proxy
python3 "$r/fit_pairs.py" "$paired" "$scratch/models" --seed 9623 --kinds measured blind

types="measured blind shuffle proxy gated blind-gated gated-proxy gated-shuffle"
types="$types blind-gated-proxy blind-gated-shuffle"
python3 "$r/fit_opportunity.py" "$paired" "$scratch/query-validation" \
  --diagnostic --seed 6007 --kinds $types
python3 "$r/fit_opportunity.py" "$paired" "$scratch/models" --seed 6007 --kinds $types
python3 "$r/fit_opportunity.py" "$paired" "$scratch/models" --seed 9239 \
  --kinds measured gated blind-gated
python3 -S "$r/query_replay.py" "$released" --folds "$scratch/query-validation/folds" \
  > "$scratch/query-decisions.json"
cmp "$released/query-decisions.json" "$scratch/query-decisions.json"
```

Use this command to reconstruct all same-prefix branches, check every
AIG identity and recompute the observation vectors. Add `--map` to repeat
the physical measurements under the original binary digests.

```sh
python3 "$r/counter_teacher.py" "$paired" --verify
```

To regenerate these labels independently, use a new SQLite file. A
fresh ledger will have a different digest because it includes CPU times.

```sh
python3 "$r/counter_teacher.py" "$scratch/pairs.db" \
  --export "$scratch/fresh-interventions.json.gz"
```

## Rebuild the aggregate-cost comparison

Restoration generates each original training circuit, checks its exact
truth and verifies the AIG identity before attaching recorded costs.
Existing checkpoints with different generator signatures are rejected.

```sh
for j in 0 1
do
  python3 "$r/labels.py" "$released/labels.json.gz" "$scratch/fit$j.db" --restore "$j"
  python3 "$r/archive.py" "$scratch/fit$j.db" "$scratch/features$j.db"
done
python3 "$r/fit.py" "$scratch/models" "$scratch/features0.db" "$scratch/features1.db" \
  --seed 2753 --kinds blind
```

To regenerate these measurements too, use separate checkpoint names.
Each origin's raw record stores its construction CPU time and the
mapping time shared by its batch. The compact ledger totals those
charges. CPU times depend on the host.

```sh
for j in 0 1
do
  python3 "$r/supervision.py" "$scratch/fresh$j.db" --part "$j"
done
python3 "$r/labels.py" "$scratch/fresh.json.gz" "$scratch/fresh0.db" "$scratch/fresh1.db"
```

## Replay inference and measurements

`--infer` regenerates decisions, checks submitted AIGs and compares the
fixed searches' internal truth sets. `--map` repeats measurements using
the same binary digests and requires equality of area, slack, equivalence
and sorted-batch netlist identity. Append `--first-per-family` to limit
these additional passes to the first enrolled parent in each family.
Without those flags, the checker verifies configuration, aggregate
statistics and exhaustive reconstruction of all submitted graphs.

```sh
python3 "$r/verify_choice.py" "$released" "$released/recipes.json" "$released/models" \
  --infer --map
```

The [trajectory audit](trajectory_audit.py) independently reconstructs
the eight factual walks and every distinct question selected by the
primary policy, the replication seed and the impact rule. It compares
the survivors and the actual submissions, including their order, and
recomputes the [signed contributions](PLANNING.md). This uses the
existing measurements only. Add `--details "$scratch/walks.jsonl"` to
save per-parent digests, priorities, gate counts and selection records.

```sh
python3 "$r/trajectory_audit.py" "$released" --out "$scratch/trajectories.json"
```

The audit writes its own report. Before returning, it checks that the
signed contributions for each policy and budget sum to the difference
in the [released summary](results/summary.json).

## Inspect a single submitted change

This example uses a selected replication-seed intervention where the
forced action changes a hidden truth value and the final graph improves
on the submitted fixed baselines. It illustrates the mechanism. The
complete comparison includes all cases, including regressions.

```sh
python3 -S "$r/demonstrate.py" "$released" replicate buckets-6 2 "$scratch/switch"
python3 "$r/explain.py" "$released" replicate --origin buckets-6 --slot 2
```

The [exporter](demonstrate.py) writes `source.v`, `proposal.v`, the
two AIGs and a JSON record of the output table, the active masks,
the two actions and their stored measurements. The [activation
check](explain.py) independently evaluates the network on its saved
inputs. Use a fresh output path. This command never obtains a fresh
physical measurement.

## Repeat the experiment

For a new end-to-end run, freeze the recipes, partition, code, weights,
implementation environment, budget and primary contrast before starting
search. Compare the new lock with the [published one](results/lock.json).
A different library is rejected. Different tool binaries and source code
yield different locks. Keep these runs separate. Run the same loop again
to resume at the last completed parent.

```sh
mkdir "$scratch/repeat"
python3 "$r/trial.py" "$scratch/repeat/lock.json" "$released/recipes.json" "$released/models" \
  --fold test --freeze
cmp "$scratch/repeat/lock.json" "$released/lock.json"
for j in 0 1
do
  python3 -u "$r/trial.py" "$scratch/test$j.db" "$released/recipes.json" "$released/models" \
    --fold test --lock "$scratch/repeat/lock.json" --part "$j" --shards 2
done
python3 "$r/score.py" "$scratch/test0.db" "$scratch/test1.db" --export "$scratch/repeat"
ln -s "$PWD/$released/models" "$scratch/repeat/models"
python3 -S "$r/portable.py" "$scratch/repeat"
```

To reproduce development, replace `$released` with its
`development` subdirectory in the inputs to this loop and set
`--fold dev`. Use separate, new output paths. Development ran with
`--strict` to surface exceptions while testing the implementation.
The transfer code rejects that option so any proposal error stays in
the analysis. The published runs use identical code and technologies.

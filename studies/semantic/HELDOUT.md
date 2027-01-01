# A counterexample can identify the rule behind a correct edit

All three quantized models trained with failing assignments chose a legal circuit on the first attempt for every one of the 11,590 reserved requests. They also classified all 256 possible inputs to the local test correctly. The exact Boolean rule achieves the same result without training. When that rule is available it is the simplest way to solve the task.

The [method and splits](README.md) and [locally frozen evaluation plan](results/audit.json) predate the evaluation. We held out 88 parents from 33 topologies and 102 target families. We report every repairable request on this split. A request names an existing two-output cell and a target function. It admits at least one single controlled reconnection. Old behavior must survive when the new control is off. A successful edit can use any valid control setting and either valid orientation of the state.

## First choice and retries

Columns with three entries follow seeds 11939, 20393 and 34061. First choice is the primary endpoint. The next two columns pool three runs of the same questions and count a hit in the first three or eight ranked edits. The final column checks the classifier on all eight-bit local inputs, including ones absent from these circuits.

| Training condition | First correct out of 11,590 | Top 3 (%) | Top 8 (%) | Mean reciprocal rank | Local correct out of 256 |
|---|---:|---:|---:|---:|---:|
| Failing assignments | 11590 / 11590 / 11590 | 100 | 100 | 1 | 256 / 256 / 256 |
| Program alone | 9740 / 5431 / 2468 | 61.7227 | 75.2315 | 0.592072 | 228 / 227 / 203 |
| Valid witnesses | 11583 / 11590 / 11590 | 99.9971 | 99.9971 | 0.999888 | 244 / 242 / 239 |
| Hide Boolean differences | 3927 / 4111 / 3953 | 46.3704 | 67.0204 | 0.449985 | 214 / 214 / 214 |
| Hide the target | 247 / 148 / 168 | 4.0293 | 10.4142 | 0.057597 | 134 / 132 / 134 |
| Linear | 242 / 165 / 221 | 4.5988 | 10.8456 | 0.059352 | 126 / 129 / 125 |
| Shuffled auxiliary inputs | 10873 / 11063 / 11230 | 97.3569 | 99.1027 | 0.966449 | 247 / 248 / 249 |
| Reversed auxiliary labels | 228 / 102 / 240 | 3.8079 | 10.7909 | 0.059515 | 12 / 13 / 14 |

Valid witnesses alone missed only seven first choices across the three seeds. With so few differences, repeated requests within the same parents and just three seeds, we cannot establish a reliable improvement in request accuracy over witness supervision. The more informative separation is the truth table. Every witness-only model still made mistakes somewhere on the complete relation. For this finite local task the 2,833-parameter nonlinear model can recover the entire truth table from supervised program and row feedback. No reinforcement learning was used. These results give no estimate of improvements in processor area, timing or signoff rate.

## Independent reconstruction

[The interpreter](independent_edits.py) instantiates each of 28,123 edited programs on all input words with the edit enabled and disabled. Across 16,494,976 program and assignment pairs, it checks the old behavior and builds the attainable functions directly. It confirms every set of legal edits, including all 51,364 valid request and edit pairs among 3,961,462 possibilities. It checks all 1,181,094 submitted edit IDs in the [archived traces](results/heldout) up through the first correct choice or the eighth try. For each model it also recomputes the full INT8 order on every 97th request, giving 2,880 ranking checks. Beyond the first eight entries the remaining reciprocal ranks come from the original evaluator except where sampled.

The 24 evaluated models used a summed 1,304.84 CPU seconds, with maximum process peak RSS 283,172 KiB, and no GPU. This includes loading each model and ranking its queries, excluding common data preparation, training and the later independent check. Per-run CPU, elapsed time and peak memory appear in the [summary](results/heldout/summary.json).

## Replay

Use the [documented environment and builds](README.md#reproduce-from-the-repository-root). To inspect the shipped traces from the repository root, run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=studies/semantic
python3 "$d/independent_edits.py" "$d/results/heldout"
```

For a fresh full evaluation run the following commands in the same shell. The final comparison skips machine-specific time and peak memory. The original traces, regenerated edit IDs and ranks must agree.

```sh
t=$(mktemp -d)
cp "$d/results/audit.json" "$t/"
python3 "$d/edge_audit.py" "$d/results/edits.npz" "$d/results/models" "$t"
python3 "$d/independent_edits.py" "$t" --write
python3 - "$d/results/heldout" "$t" <<'PY'
import sys, gzip, json
from pathlib import Path
a, b = map(Path, sys.argv[1:])
files = sorted(a.glob('*.json.gz'))
assert len(files) == 24
for path in files:
    left, right = [json.loads(gzip.decompress((d / path.name).read_bytes())) for d in (a, b)]
    for key in ('key', 'seal', 'entries', 'statistics'):
        assert left[key] == right[key], (key, path.name)
print('All archived rankings reproduced')
PY
```

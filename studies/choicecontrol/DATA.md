# Synthetic controller data

The [generator](domain.py), generated specifications, compact ledgers and
fitted weights are released here under the [MIT license](../../LICENSE).
The specifications are deterministic bit tables from small Python
functions. No user circuits, processor RTL or third-party netlists enter
the data. The [repository setup](../../forge/README.md) supplies the
separate Liberty and implementation tools needed to repeat measurements.

## Extract the exact inputs

Run these commands from the repository root with CPython 3.12. The
[exporter](tables.py) verifies the generation and exclusion digests
against the lock. It writes one UTF-8 JSON object per controller and
reports a SHA-256 of the output bytes on standard error.

```sh
set -eu
r=studies/choicecontrol
scratch=$(mktemp -d)
for split in fit dev test
do
  python3 -S "$r/tables.py" "$split" > "$scratch/$split.jsonl"
done
python3 -S "$r/tables.py" test --name readiness-0 > "$scratch/one.json"
```

Use `inputs` for the number of pins, and `outputs` for the hexadecimal
truth columns. Bit i of a column gives that output's value at unsigned
input i. Pin zero is the least significant bit. No row is unspecified.
Each object can also serve as one input to [infer.py](infer.py).
Metadata such as family and index is ignored at inference.

| Partition | Generators | Parents per generator | Total |
|---|---:|---:|---:|
| `fit` | 10 | 96 | 960 |
| `dev` | 3 | 20 | 60 |
| `test` | 8 | 24 | 192 |

The generator first assigns whole families to partitions. For each
family and index it samples a 5–7 input specification, input permutation
and polarity, family parameters and output order. It removes constant
or literal outputs and duplicates up to inversion. A parent needs at
least three remaining outputs and must use every input. The shape rule
excluded 91 draws. A conservative signature excluded 30 more across
the three partitions. Indices can have gaps.

The `identity` hashes the canonical JSON pair of width and integer
columns in the original bit order. The `signature` is invariant to
signed pin permutations, output permutations and output inversion.
Its cofactor statistics and pairwise output distances can collide, so
the filter may discard distinct functions. Individual output functions
and subexpressions can recur across partitions. [Sensitivity](sensitivity.py)
compares both single-output signatures and exact matches after removing
unused inputs. The [overlap guard](OVERLAP.md) computes exact
signed-permutation classes before hashing, including whole tables and
reduced interfaces.

## Link cost records to the tables

The exports are ordered by draw index, then family, matching the record
order in each partition. For example, this checks the fitting joins
and prints the first rival's signed area saving from the checkout root.

```sh
python3 -S - "$scratch/fit.jsonl" "$r/results/interventions.json.gz" <<'PY'
from pathlib import Path
import gzip, json, sys
examples = [json.loads(row) for row in Path(sys.argv[1]).read_bytes().splitlines()]
records = json.loads(gzip.decompress(Path(sys.argv[2]).read_bytes()))["records"]
for e, r in zip(examples, records, strict=True):
    assert e["identity"] == r["origin"]
r = records[0]
base, rival = r["points"][0]["options"][:2]
def area(option):
    return r["labels"][option["aig"]]["metrics"]["area"]
print(examples[0]["name"], area(base) - area(rival))
PY
```

| File | Contents |
|---|---|
| [interventions.json.gz](results/interventions.json.gz) | 960 fitting records, one factual trajectory per parent, three decision points per trajectory, 5,725 forced deviations |
| [labels.json.gz](results/labels.json.gz) | Older whole-program comparison with 12,478 records, including 960 reference circuits |
| [training.json](results/training.json) | Input hashes, observed counts, measured CPU, model headers and hashes of all released fits and histories |
| [development/receipts.json.gz](results/development/receipts.json.gz) | Per-parent development decisions, submitted programs and shared measurements |
| [receipts.json.gz](results/receipts.json.gz) | Equivalent records for the frozen transfer experiment |
| [query-decisions.json](results/query-decisions.json) | One nomination per fitting parent per diagnostic model, made out of fold |

The hashes named `receipts` refer to the uncompressed JSON bytes. The
`protocol` in a summary hashes canonical JSON of the corresponding lock.
Canonical encoding uses sorted keys, no whitespace, UTF-8, no trailing
newline and finite numbers. [Bundle hashes](results/inference.json)
instead cover exact file bytes, including formatting.

## Intervention records

A record stores the factual AIG digest under `baseline`. Every decision
in `points` has a zero-based step, a demanded truth column, a bit mask
of externally observable rows and a normalization scale. Option zero
is factual. Each additional option is a distinct nominated action at
that same prefix. `action` is a four-integer vector giving operator,
two operands and a third slot used for a selector or polarity.

| Operator | Expression before output polarity |
|---|---|
| 0 | AND of u and v |
| 1 | XOR of u and v |
| 2 | u when s is low, v otherwise |
| 3 | u XOR (s AND v) |
| 4 | u OR (s AND v) |
| 5 | Link to u |

The operands encode truth words, with opposite phases sharing a
canonical demand. [responses.py](responses.py) specifies output
polarity, link semantics, exact replay and the topological checks.
These integers can exceed 64 bits. Use arbitrary-precision arithmetic.

The option's `fee` is the hand estimate. `joint` is the outcome of a
bounded omission test. [contrasts.py](contrasts.py) defines 49 numerical
features stored to seven decimal places. The first 34 describe structure
and pricing. The last 15 summarize visible rows, conflicts and possible
bypasses. The query network takes the rival's vector and its difference
from the factual vector. The masked model has 68 active input coordinates.

`labels` maps each AIG digest to structural size, analytical cover and
implementation metrics. The AIG score is the AND count and maximum AND
depth. The metrics give summed Liberty cell area, worst setup slack in
ns, ABC equivalence status and a digest of the ordered mapped cell
statements. Repeated AIGs within a parent share one implementation cost.
The aggregate ledger uses an ordered list of triples per parent, with
variant, AIG digest and implementation metrics. Variant −1 is the source.

## Development and transfer records

Each archive has the sealed settings in `cfg` and a list of parents in
`rows`. The parent card contains `identity` and `key`, corresponding to
the exported identity and signature. The `source` and each entry of
`arms[name].proposals` join the shared measurement `table` by AIG digest.
An arm stores its CPU accounting, search counts and ordered submissions.
A failed attempt stays in place. Signed-program proposals store the
instruction trace and any chosen fork. Other controls store pin orders
or serialized AIGs. [Replay](REPLAY.md) gives independent checks of the
joins, proposal proofs, model fits and physical measurements.

Read the [method](METHOD.md) and [planning](PLANNING.md) notes before
using the data as a benchmark. Fitting diagnostics helped design the
system. Development determined the primary policy. After publication,
the transfer panel is public and can no longer serve as a blind test of
a method tuned using these results.

# Proposal-only interface

Use [infer.py](infer.py) to run the policy without a mapper or access to
a benchmark. Use the [setup](REPLAY.md) with `LIB` and the prebuilt
`forge/phase/cover.so`. The library supplies prices to the analytical
cover. The writer never calls a physical verifier.

## Python

Put `studies/choicecontrol` first on the Python path in a fresh process.

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path("studies/choicecontrol").resolve()))
from infer import ControlWriter
writer = ControlWriter("learned")
candidates = writer(source_graph)
# The equivalent column interface accepts an integer per output.
same_candidates = writer(n_inputs, truth_columns)
```

The source is a [repository Graph](../../forge/agent/graph.py). For truth columns, bit i is
the answer on unsigned input word i. The least significant bit of the
word corresponds to input zero. The list contains at most three Graph
objects, in submission order. Each has been checked against the supplied
truth table on every input. `writer.candidates(...)` returns the same
graphs paired with their detailed construction records.

Reuse a writer across independent cases. The caller controls the CPU
deadline for the Python interface. For a single call
`propose(source_graph, arm="hand")` loads the corresponding fixed
control and returns its candidates.

The production entry point is `ControlWriter("learned")`. The full
directory is `studies/choicecontrol/results`. To use another location
pass it as the second positional argument. The writer checks the
selected weight bytes against the [lock](results/lock.json). It
reports the digest of the canonical JSON protocol in `writer.protocol`.
To check the original file including whitespace, use the raw file
digest recorded in the [bundle manifest](results/inference.json).
The caller must use a known, trusted copy of the lock.

| Arm | How it chooses a rival | Walks |
|---|---|---:|
| `learned` | Predicted signed improvement after the size check, masked inputs | 8 |
| `hand` | Impact rule using fee scale and price gap | 8 |
| `nearest` | Smallest price gap | 8 |
| `wide` | Same impact rule with twice as many walks | 16 |

The [planner](PLANNING.md) specifies the exact formulas. These four
arms are the default deployment bundle. The full results directory also
supports the other arms of the [frozen comparison](results/recipes.json).
The `scramble` ablation uses the same weight file as `learned` and
deterministically reassigns the priorities within each walk. Passing
`--arms learned hand scramble` to the bundle tool declares this smaller
comparison with the same set of files.
Set the arm before scoring a circuit. Comparing more arms after seeing
their results changes the search budget.

## Separate process

```sh
python3 studies/choicecontrol/infer.py input.aig fresh-output --arm learned --cpu 180
```

Use the exact `Graph.binary()` format, including the repository's numbered
I/O symbols. A [JSON specification](example.json) also works. The
destination must be new. Files are named `candidate-1.aig` and so on.
`proposal.json` records the input digest, recipe name, weight digests,
actual CPU used before recording the receipt, candidate hashes and
structural sizes. CPU accounting includes startup and charged children.
The internal timer reserves one second for shutdown. When benchmarking,
charge all preprocessing, process and subprocess time independently and
discard any overrun. Pass the remaining allowance if preprocessing has
already consumed part of the deadline.

## Boundaries

The interface accepts fully specified, combinational binary tables with
2–8 inputs, 1–16 outputs and at least one nontrivial output. Training
uses 5–7 inputs. An 8-input integration check is outside this range and
does not establish area performance at that width. Check graph dimensions
before calling the Python interface. It evaluates graphs on all input
words. For graph inputs, use the same port order on export. Literal and
constant columns can accompany a nontrivial output. A table consisting
only of constants and signed literals raises
`ValueError("no nontrivial control")`.

Proposals have no area, timing or original RTL equivalence certificate. Perform those
checks separately and retain the original on failure. See
[synthesize.py](synthesize.py) for a self-contained example with a
fixed Shannon source and an independent exported-Verilog SAT comparison.

## Isolated deployment

[bundle.py](bundle.py) enumerates the source, lock and weights used by
the learned writer and its `hand`, `nearest` and `wide` controls. The
27 files total 170,646 bytes before compilation. The only NPZ file,
[`query-blind-gated-6007/price.npz`](results/models/query-blind-gated-6007/price.npz),
occupies 13,898 bytes. Only `learned` reads it. The list
includes the repository license, Makefile and analytical cover source. Build the shared
object on the machine that will run inference. No case archive, cost
ledger, training history, mapper executable or other fitted model needs
to be copied. The original checkout is unnecessary after copying.

```sh
set -eu
r=studies/choicecontrol
scratch=$(mktemp -d)
python3 -S "$r/bundle.py" --check "$r/results/inference.json" --copy "$scratch/control"
make -C "$scratch/control/forge" phase/cover.so
python3 "$scratch/control/$r/infer.py" "$r/example.json" "$scratch/isolated"
```

Use a new destination for each copy and run. The [manifest](results/inference.json)
lists paths relative to the checkout root and the SHA-256 of every file.
To include optional single-deviation controls, generate a separate
manifest by passing `--arms learned hand wide permuted proxy scramble replicate feedback`
without `--check`. The corresponding NPZ files will be added. This
tool also accepts the nested development directory with `--results`.

The writer uses NumPy for the network. The repository analytical cover
also imports PyTorch and PySAT via shared utility modules. Use the same
Python environment as the [replay](REPLAY.md) and set BLAS and OpenMP
to one thread. A fresh process avoids collisions with other studies'
module names. The bundle reads the pinned Liberty at runtime via `LIB`.

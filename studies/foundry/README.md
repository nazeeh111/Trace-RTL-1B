# Generate both outputs of an arithmetic cell

[Run a whole ALU example](../junction/README.md) · [INT8 writer](results/foundry/fit91A/final.int8.safetensors) · [Imitation control](results/foundry/fit91B/final.int8.safetensors) · [Initial policy](results/duplex/fork74A/selected.int8.safetensors)

Given operations such as addition, subtraction and bitwise logic, the model writes a graph with two outputs. One emits a result bit. The other transfers information between positions. The graph can share expressions across both outputs. Each programming pin is bound to an opcode function after generation. A separate truth-table check covers every operand pair and legal internal state. This graph is an intermediate candidate. Deployment still requires the enclosing RTL proof and implementation checks.

## Results on internal requests

We continued the same 340,714-parameter recurrent writer in two ways. Imitation learned one low-price reference for each query. The other objective assigned probability to a set of cheap valid programs and penalized continuations that already made an instruction impossible. The diagnostic uses reference prefixes throughout. No RTL area or timing is used for this training stage.

| INT8 model | Complete matches among five references, out of 540 | Refuted top choices on 62,716 reference tokens | Ranked a cheapest supplied program first |
|---|---:|---:|---:|
| Marginal probability and prefix evidence | 480 | 273 | 385 |
| Single-reference imitation | 342 | 2,434 | **409** |

Imitation retained an advantage in ranking by the symbolic price. The change in objective and the added penalty are bundled here. Neither metric resolves whether the writer saves area on a new CPU. See the [full metrics](results/foundry/fit91A/metrics.json), [control](results/foundry/fit91B/metrics.json) and [stronger symbolic competitor](../relational/recheck.py).

The curriculum starts from the existing family split of [synthetic instruction sets](../microcode/banks.py). It deduplicates demands, drops any training demand present in the reserved partitions, and keeps a separate diagnostic family. The continuation used 2,874 fitting and 540 diagnostic masks with 34,136 reference records across the two teaching archives. It consumed 221.2 CPU seconds for training and validation across five epochs, versus 219.7 for imitation. Peak process RSS was 466 and 470 MiB, respectively. These exclude corpus preparation, inference search, mapping and physical checks. No GPU was used.

## Reproduce

Use the repository environment from its root. Keep BLAS and OpenMP single threaded. The bundled training set contains generated circuits only. Pinning the NumPy and PyTorch versions matters for exact export bytes. Repeating the same training command resumes its local checkpoint.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
make -C studies/stitch
make -C studies/duplex
python3 studies/foundry/verify_release.py
f=studies/foundry
r="$f/results"
t=$(mktemp -d)
base="$r/duplex/fork74A/selected.int8.safetensors"
python3 "$f/curriculum.py" "$base" studies/microcode/banks52.json.gz \
  "$t/requests.npz" "$r/duplex/signs75.json.gz" "$r/relational/rel89dcheck.json.gz"
cmp "$t/requests.npz" "$r/foundry/curr91.npz"
python3 "$f/fitter.py" "$base" "$t/requests.npz" "$t/fit" --mode marginal
python3 "$f/fitter.py" "$base" "$t/requests.npz" "$t/control" --mode imitation
cmp "$t/fit/final.int8.safetensors" "$r/foundry/fit91A/final.int8.safetensors"
cmp "$t/control/final.int8.safetensors" "$r/foundry/fit91B/final.int8.safetensors"
```

## A separate test of physical feedback

[These 35 orderings](results/foundry/grid100.json) fix the next 16 synthetic groups before aggregate scoring. The routing workers were already running when these orderings were recorded. This is an internal check with partial logs available. Each method orders the same eight edit combinations using features computed without access to their route measurements. Twelve groups contributed earlier mapping labels. Four were excluded from both calibration and mapping fit. We will report the first choice and the best eligible choice among the first three, giving zero credit on failure or a missing improvement.

[The evaluator](afterward.py) recomputes every ranking from recorded checkpoint hashes and graph features before opening the native results database. The [placement model](refinement.py) is a separate compact estimator. It learned from the first 16 groups, with 12 for fitting and four for diagnosis. Its 30 checkpoints cover two objectives, three seeds and five calibration modes. Size and four frozen timing predictions complete the panel. The [training log](results/log/ref96M.txt) describes earlier internal diagnostics. This comparison does not establish transfer to unseen processors.

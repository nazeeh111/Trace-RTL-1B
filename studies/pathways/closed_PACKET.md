# Complete control programs for processor words

`closed_packet.propose(data, mode)` accepts the same normalized combinational module as
`studies/challenger/adaptive_packet.py`. The caller supplies `top`, `module`, an absolute
`store` directory, the SHA-256 digest of its `manifest.json` as `weights`, and empty
`history`. Use a fresh Python process with `studies/pathways` on the Python import path,
one CPU thread and a total CPU limit of 180 seconds including descendants. Keep other
experiment directories off the import path. The ranking engine starts a separate Python
interpreter to isolate older libraries which import different versions of the same
module names. Run with the repository toolchain and CPU PyTorch. A C++17 compiler,
Yosys, ABC and the libraries used by the reconstruction tools must be installed.

The return value is a list of at most three `{rtl, trace}` records. The RTL field is
base64 or null. A null offer, exception, timeout, or failed proof counts as an abstention.
An offer is a search candidate only. Independently check the source-to-RTL miter,
ports and constraints and measure the original and candidate with matched downstream
flows. Keep the original if any condition fails, timing is unknown or violated, or the
confirmed improvement is nonpositive. Do not apply the adapter directly to a sequential,
multi-clock, black-box or constrained circuit. It makes no assumptions about opcodes or
operand values. It cannot change an enclosing sequential shell.

## Release and reproduction

The two supervised models were initialized independently from scratch. The signed
graph mapper has 15,585 trainable parameters and saw 1,024 fitting roots. The gate
editor has 153,276 trainable parameters and saw 4,963 edit contexts from those
roots. Each trained for 12 epochs at seed 10861 on CPU. They are small research
models. They do not contain a billion-parameter language model, a tokenizer,
pretrained language weights, or an online reinforcement policy.

The deployment manifest binds the exact signed template library and four states.

| File | Contents |
| --- | --- |
| `initial.safetensors`, `editor_init.safetensors` | Corresponding random FP32 starts |
| `mapper.fp32.safetensors`, `editor.fp32.safetensors` | Trained floating-point parameters |
| `mapper.safetensors`, `editor.safetensors` | Trained models with int8 linear layers |
| `mapper.training.json`, `editor.training.json` | Fit configuration, training trace and saved digests |
| `manifest.json`, `library.json` | Deployment metadata and complete program bank |
| `release.json` | File inventory, source hashes and independent checkpoint checks |

Use a clean working tree with the repository-pinned Python and EDA tools. Set
`LIB` to the absolute path of the specified Nangate45 Liberty file. Obtain the
public synthetic roster `sealed257.json` with SHA-256
`2837cb28d6cb8b8630873b3cd64b209ca6f180b32ae7201a3afa37271772a792`.
The training command reconstructs paired costs on the fitting fold and checks the
initialization and recovered checkpoint for each final state. Rerunning in the
same scratch directory resumes compatible archives and training checkpoints.
The reproduction script writes a machine-readable SAT receipt in
`SCRATCH/closed/log/closed_train_test.json`. It deliberately changes addition only
on the all-zero input and requires a SAT counterexample for that negative control.
The isolated development fold enters the roster audit and supplies no fit cost.
The output directory must be empty or an identical prior release.

```sh
bash closed_train.sh "$ROSTER" "$SCRATCH" "$STORE"
python3 closed_release.py "$STORE" --check "$RELEASE_SHA256"
```

The second command verifies the published release digest and all eleven files
without loading a local optimizer checkpoint. The adapter's `weights` field uses
the SHA-256 of `manifest.json`, specifically
`b5ea199366b9e1e3fd665e0b4a284113886d9a26585a6574f50fb5bcb0fb5789`.
The broader `closed_recipe.sh` covers supervised ablations and cost comparisons
and needs additional prior models and a routing platform.

## Processor invocation

A normalized Yosys JSON object with exactly the requested top name under
`top` and the module under `module` is accepted on standard input. Supply the
deployment manifest digest explicitly. The first mode in `closed_train.sh` uses
this command line. The remaining modes exercise the Python entry point.

```sh
python3 closed_offer.py --store "$STORE" --weights "$MANIFEST_SHA256" --mode mapper < request.json > offers.json
```

## Build and exercise

From this directory with `RUN` set to the completed study folder, choose an empty
directory outside it for `STORE`. Keep the printed digest with the frozen evaluation plan.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
make -j1 -C ../forest _cost.so _cutmap.so
make -j1 _exchange.so
python3 closed_packet.py "$RUN" "$STORE" --seed 10861
python3 closed_packet_test.py "$STORE" --modes mapper cut editor global --sat
```

The test constructs its own 16-bit add, subtract, XOR and AND word. It checks the
receipt and digest, independently proves each distinct emitted RTL against that source
with Yosys SAT, and injects a storage element and a wrong model digest to check rejection.
The `--cases motion` option adds shifts, OR and unsigned less-than. The `--cases aliases`
option exercises expansion of 32 opcodes. Use a separate store and `--energy` at build
time for completed column model runs. The manifest lists which modes that store supports.

## Search bound and evidence

The release contains canonical signed-logic templates from the 1,024 fitting roots,
three algebraic templates and the named model files. At most 1,024 unique templates
are retained. A template has at most six internal control pins, two external data
pins, ten gates and two rails. Up to six fixed carry and readout laws are tried. At
most 18 compatible programs are retargeted and four receive local edit trees.
The scalar checker compares both rails for every local data and opcode assignment.
All original physical input phases, initial carry states and terminal operations must
still satisfy the recovered processor relation. For more than 16 external opcodes,
only templates with at most 16 distinct internal words are eligible. The surrogate
then collapses equal words and pads with a copy of its first word. The final constructor
expands to the exact original opcode domain and preserves all original orientations.

For the common tree the root has at most four joint gate edits. Each edited program
has at most two more edits. Every treatment constructs at most 52 full processor graphs
and commits up to three distinct offers before receiving any feedback. The seed ordering
uses equal structural costs for all local policies. The preferred paths are tried first
and unedited seeds fill empty slots. The whole-word comparator orders the common pool
directly. Each chosen program is rebuilt and its graph digest and whole-module proof
are checked before emitting RTL. The receipt records the actual selected path, template,
law, model digest and ordered pool digest. A second independent source check is essential.

| Mode | Decision |
| --- | --- |
| `mapper`, `initial` | Quantized decoder-aware graph estimator or its random initialization |
| `editor`, `editor_init` | Quantized learned first move and its children or its random initialization |
| `cut`, `greedy` | Local cut cost with two-level lookahead or strict descending steps |
| `flow`, `size` | Decoder-inclusive four-lane area flow or AIG size |
| `global` | Full processor AIG size with a depth penalty |
| `baseline` | Unedited retargeted programs |
| `nearest`, `phase` | Joint control recoding by minimum bit change or analytical column cost |
| `energy`, `energy_init`, `energy_blind`, `energy_shuffled` | Learned column costs and corresponding controls |

The column modes use a **different candidate pool**. They replace a control program,
solve the allowed internal assignments jointly and reuse the same frozen graph estimator
to order successful solutions. Per packet the search evaluates at most 16,384 candidate
columns, 12 tasks per seed and 512 branch states per task. Unresolved searches contribute
no proposal. Compare their learned generation to the other column modes, and compare
tree policies only within their common pool. No surrogate score measures processor area,
slack or routed performance. Treat source coverage and abstentions as part of the result.


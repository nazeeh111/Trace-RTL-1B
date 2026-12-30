# A frozen test of 31 arithmetic writers

[Registered policies and populations](locked.json) · [Verifier](verify_arms.py) · [Matched search](auction.py) · [Training sets and checkpoints](results/foundry/)

We ask whether a cell writer can make a smaller timing-feasible arithmetic unit on a different family. The primary comparison uses 256 synthetic transfer parents, including failures. The selection panel is separate. Both lists and all weight hashes were locked before this evaluation. These are tests of generated word circuits. The processor cohort and the physical prediction experiment have separate registrations.

The designated policy is `posterior_routed`. Here `routed` describes its ranking model's training labels. The test itself measures mapped area and static timing, with no route credit. Compare with `classical_routed` for library retrieval, `posterior_mapped` for price supervision, `imitation_routed` for ordinary teacher forcing and `predecessor_routed` for the initial writer. Timing and search limits apply to all policies. Every policy gets one unsearched slot and two search slots. For library retrieval, the unsearched slot is the first lookup. The three reference structures are `flat1`, `flat2` and `static`. Credit area reduction relative to the smallest timing-feasible reference and give zero credit for an unavailable reference. Record first and best-of-three separately.

The scheduler reuses identical decode requests and identical batches of features for the same parent. It charges each policy for a private computation, including hits. For each parent the nominees are finalized before the first call to the mapper. A policy cannot read another policy's measurements. The ledger stores actual shared CPU time separately. It checkpoints complete parents in SQLite.

## What we knew at registration

On 39 training-bank diagnostic masks, 147 programs were scored with their prefixes supplied. Only two masks had a mix of late and timing-feasible options. Even a perfect choice here says little about timing generalization. The symbolic cost control was unusually competitive. This motivates the independent test of free generation.

| Continuation target | Chose a tied or unique best feasible program | Correct orders out of 196 pairs |
|---|---:|---:|
| Initial model | 17 | 113 |
| Imitate the best measured program | 22 | 125 |
| Joint area and lateness objective | 18 | 118 |
| Change relative to initial likelihood | 18 | 115 |
| Area alone | 17 | 116 |
| Hide intermediate proof state | 18 | 117 |
| Shuffled measurement labels | 13 | 87 |
| Unmapped gates | 12 | 107 |
| Imitate the lowest symbolic fee | **25** | **137** |

The no-evidence variant masks information during its baseline measurement as well, giving 115 correct orders before training. All eight implementation variants start from the same compact INT8 parent and use the same 208 fitting groups containing 1,022 program records. The measurements are from generated training circuits. Five demands shared with reserved splits and four repeats were excluded. [Program selection](choices.py) and [loss functions](lessons.py) define the labels and ablations.

There is also a separate six-way comparison on the earlier teaching archive. The letters A through F in the lock refer to marginal, imitation, permuted price labels, marginal without explicit witness loss, earlier teacher and pointwise supervision, respectively. They share the same seed and are different interventions. The larger teacher archive in [the primary experiment](README.md) yielded the separate posterior and imitation models.

## Reproduction

Build the CPU libraries as in the [writer instructions](README.md), including the differentiable timing kernel in `studies/arrival`. Use the same Yosys, ABC, OpenSTA and Nangate45 setup recorded in the lock. The verification command reconstructs the registration and repeats the diagnostic scores. The optional training commands create new, independently resumable directories. The archive includes the compact generated training examples so no processor sources are needed.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
f=studies/foundry
make -C studies/tiles
make -C studies/weave
make -C studies/arrival
r="$f/results"
book=studies/microcode/banks52.json.gz
base="$r/duplex/fork74A/selected.int8.safetensors"
t=$(mktemp -d)
python3 "$f/verify_arms.py" --metrics
python3 "$f/curriculum.py" "$base" "$book" "$t/earlier.npz" \
  "$r/duplex/signs75.json.gz" "$r/duplex/bif78A.json.gz" "$r/duplex/bif78C.json.gz"
cmp "$t/earlier.npz" "$r/foundry/curr88.npz"
for mode in marginal imitation permuted no_witness previous point
do
  python3 "$f/fitter.py" "$base" "$t/earlier.npz" "$t/$mode" --mode "$mode"
done
python3 "$f/lessons.py" "$r/foundry/choices91.npz" "$base" "$t/feedback" \
  --modes direct best shuffled raw delta prices_only no_evidence symbolic
```

To run the primary transfer comparison, retain the ledger to resume after interruption. Changing the policy subset requires a separate ledger. These commands select all 31 policies in the order used in the experiment.

```bash
python3 "$f/auction.py" "$book" "$r" --register
python3 "$f/auction.py" "$book" "$r" --db "$t/transfer.sqlite" --split transfer \
  --arms posterior_routed classical_routed posterior_mapped posterior_shuffle imitation_routed predecessor_routed direct_routed best_routed posterior_scale classical_scale posterior_timing blind_routed imitation_scale predecessor_scale train88A_scale train88B_scale train88C_scale train88D_scale train88E_scale train88F_scale blind_scale uniform_scale flip_scale direct_scale delta_scale prices_only_scale shuffled_scale best_scale raw_scale no_evidence_scale symbolic_scale
```

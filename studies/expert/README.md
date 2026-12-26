# Learning support and implementation cost in local gate synthesis

[Install and audit Trace-RTL-1B V2](SPARSE2.md) for support-conditioned sparse inference and its full training recipe.


This experiment continues the [released sparse operand Transformer](../../forge/SPARSE.md). The development protocols here are separate from the [frozen CPU evaluation](../../forge/evaluation/PROTOCOL.md). Never substitute a new checkpoint into that evaluation. The conditional model has 1,000,503,121 neural parameters, with 1,287,121 active for a decision. The support decoder is a separate compact network. A fit on an expert slice, a training prefix, or a subset of circuit parents is a pilot.

See [complete-program synthesis](DEPTH.md) for the seven-gate solver, cofactor policy, controlled trials and trained weights.

[Counterexample trials](FEEDBACK.md) compare seven objectives across three seeds and include independent replay on 3,072 generated problems.
See [last-use prediction](RETENTION.md) for paired ablations, independent program replay and limits on transfer across processor blocks.


## Problem

Two observably coupled circuit signals have one allowed set of two-bit outputs per input row. An instruction combines two live signals with a signed AND or XOR. The system may then reuse the result. The generated program is a proposal. Only independent whole-design verification and implementation can authorize a replacement.

* [Training trajectories](curriculum.py) include all nonterminal witness prefixes, prefixes that keep otherwise unused signals and states visited by a frozen compact policy. Training uses synthetic fit parents only. A development set takes precedence in duplicate removal. The key identifies exposed column permutations and complements and exchanged or inverted outputs. It does not detect every Boolean isomorphism. Fit and development parent identities must be disjoint. Neither generator touches the mixed test split for training.
* [Exact suffix supervision](charge.cpp) finds the shortest binary continuations of length two, or up to three when there are at most six live signals. It enumerates every feasible first instruction at that distance. For each such instruction it minimizes realized phase cost over the remaining program. Each two-input instruction uses one X1 cell. Inverted wires are paid once, including inputs, and constant ties are free. Prices use the pinned library in units of 0.266 µm². The optimum applies only inside the shortest-program, binary-cell grammar. It ignores outside sharing, larger cells, buffering, delay and physical implementation. Unknown horizons do not supply negative examples of global impossibility.
* [Conditional training](continual.py) changes all feed-forward projections of the selected paths, retaining the router, shared attention, input embeddings, normalization and output head. Compare the original witness, all shortest actions, minimum XOR count and minimum cell cost. The coverage term distributes probability over the admissible set. The marginal term rewards its total probability. The cell arm can mix in the broader shortest set. The trainer quantizes residuals against the original shared trunk and checks development scores after decompression.
* [Support spectra](fibers.cpp) add information about signals beyond each gate's two inputs. For a subset of live columns, group rows with identical restricted inputs. A joint function exists precisely when each group has a common permitted code. Intersect the entire group. For example the permitted sets {0,1}, {0,2} and {1,2} intersect pairwise but have no common code. For every gate, count how many previously inadequate subsets of each size now suffice when given that gate as an extra column. Measure joint, low-bit, high-bit and parity supports separately. The raw minimum number of old columns can fall by at most two because substituting both operands for the extra gate recovers a support. This is a support bound, never a cell-area estimate.
* [The compact decoder](spectrum.py) aggregates this information at unordered pairs and signed literals. Conditional probabilities of a two- or three-gate termination mix instruction distributions for different remaining lengths. Only the first termination probability receives distance supervision when the oracle stops at two gates. Input features are computed without any completion, witness or training identifier. A deployment can interpolate log probabilities with an independently specified frozen proposal model.

## Reconstruct the examples

Follow the [toolchain instructions](../../forge/README.md#run-the-optimizer). Use the pinned `LIB`. Install the [released sparse shards](../../forge/SPARSE.md#local-inference) for the conditional trainer. Use a fresh scratch root outside the repository. The extension reconstruction is the longest step.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
make -C studies check-expert
work=$(mktemp -d)
bash forge/extension.sh "$work" generate
d="$work/train"
r=studies/expert
python3 forge/relation/visit.py "$d/relation1200.sqlite" forge/weights/c-coverage-222.safetensors "$d/visit.sqlite"
python3 "$r/curriculum.py" "$d/relation1200.sqlite" "$d/visit.sqlite" "$d/targets.sqlite"
python3 "$r/augment.py" "$d/relation1200.sqlite" "$d/visit.sqlite" "$d/support.sqlite" --verify "$d/targets.sqlite"
```

For a small reconstruction test use `--fit 96 --dev 96` on both cache commands, and `--until 1` on a first invocation without verification. Repeat without `--until` to resume. Each cache transaction binds the source batch, deduplication keys and compressed records to hashes. The independent pass replaces the depth oracle with the one-step terminal check, then validates route, prefix position, feature bytes and area-label alignment on read.

## Experiments

The equal-prefix comparison below trains the same deterministic sample of eight paths per 32-path shard with the same batch schedule, setting the optional cost and root weights to unity. It does not export a model. The original checkpoint supplies the before scores.

```sh
for label in witness short xor cells
do
  python3 "$r/continual.py" "$d/targets.sqlite" "$work/$label" --trial --take 8 \
    --limit 3840 --label "$label" --exact 1 --root 1 --soft 0
done
python3 "$r/spectrum_fit.py" "$d/targets.sqlite" "$d/support.sqlite" "$work/full" --limit 11520 --cap 6144 --epochs 5
python3 "$r/spectrum_fit.py" "$d/targets.sqlite" "$d/support.sqlite" "$work/plain" --limit 11520 --cap 6144 --epochs 5 --mode plain
```

Use `--until 6` on an initial conditional trial to checkpoint after six completed experts. For a full conditional continuation omit `--trial`, `--limit` and `--take` and choose a new output directory. Rerunning the same command resumes it. With parallel training set `--lanes N --lane j` for each disjoint zero-based lane. Use the same directory, then invoke the original single-lane command with `--merge`. The merge checks every shard, expert index and training count before publishing a policy index. The compact trainer writes a trusted local optimizer checkpoint at stripe boundaries and exports initial, final, development-selected and INT8 safetensors. A partial run is explicitly flagged in its metadata.

The development set used here has 3,072 problems from 118 parent seeds and 26,889 states after filtering. There are 10,873 exactly labeled short states. Minimizing cell cost changes the minimum-XOR action set in 3,485 of them and gives a disjoint set in only one. These measurements describe target ambiguity. They do not establish that a model makes better decisions, or that a shorter local program produces a smaller chip.

## Matched continuation trial

We trained 304 sampled paths for two epochs. The paths received 7,699 distinct states from the first 3,840 training problems and processed 226,924 literal tokens per treatment. Weights started at the same released checkpoint. The learning rate, update schedule, training rows and dev states match. Each arm used 172–176 CPU seconds inside stripe processing and zero GPU time. This slice is for comparison only. The [summary](trial/summary.json) and [per-stripe measurements](trial/stripes.json.gz) can be checked by `python3 studies/expert/trial_report.py`.

| Target | Witness hit / 5990 | Shortest hit / 2964 | Minimum charge / 2964 | Minimum charge in top four | Mean charge-set NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 4526 | 2595 | 2246 | 2701 | 0.95441 |
| Witness | 4624 | 2666 | 2297 | 2758 | 0.84367 |
| All shortest | 4608 | 2666 | 2294 | 2757 | 0.83917 |
| Fewest XORs | 4624 | 2669 | 2296 | 2756 | 0.83831 |
| Cheapest cells | 4606 | 2665 | 2297 | 2754 | 0.83847 |

All 7,363 development states on these routes are included, with overlapping target-specific denominators. Multiple states from the same circuit are correlated. Only 35 starting states have a bounded exact completion. Their cheapest-action hit count falls from 25 to 24 in every continuation. On 478 exact off-policy states the counts are 343, 345, 347, 347 and 347 respectively. Most of the aggregate gain comes from intermediate decisions. These data give no convincing evidence of a cell-price advantage over supervised examples and do not motivate reinforcement learning.

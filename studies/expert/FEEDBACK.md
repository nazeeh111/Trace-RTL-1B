# Do formal counterexamples improve a circuit writer?

The [recurrent writer](DEPTH.md) learned more from the prices of complete, verified implementations than from the severity of errors in a fixed continuation. Three seeds and seven objectives used the same 13,328 generated training states and starting parameters within each seed. The price objective completed 2,669.7 of 3,072 development problems on average in one pass, compared with 2,542.3 for imitation. Adding counterexample pressure to the cost objective reduced first-pass completions in every seed.

These experiments concern generated local two-output functions. All counts include incomplete attempts. We selected checkpoints on these development parents. Prices refer to a restricted signed two-input library with shared inversions. They omit global remapping and physical implementation.

## What the solver teaches

The compiler partitions the parent designs before extracting related examples. For each intermediate state, [projection](project.py) intersects allowed output codes over every row indistinguishable on the available wires. It checks a concrete conflicting set of rows before declaring a projection infeasible. We exclude non-training parents and matching structural invariants of non-training examples and suppress duplicate relations.

For a ready instruction slot, force its value to zero and then one. Let $F_0$ and $F_1$ be the sets of inputs on which those settings violate the required output relation. For a replacement signal with truth set $T$, the exact failure set for this slot is

$$
F(T)=(F_0\cap \overline T)\cup(F_1\cap T).
$$

We use the minimum failure count across ready slots. A zero count certifies a working substitution in at least one such continuation. A positive count leaves other continuations open. In 1,142 training states none of the known minimum-price first moves could be inserted into the current continuation without error. A negative example that ignores the continuation could penalize an optimal move.

[The generator](trails.py) starts from 11,520 training roots. The source-path subset has 605 parents, 917,765 tested first moves, 30,610 labeled moves from the witnesses and 60,963 valid substitutions. This includes 30,353 additional valid moves. With joint price labels we exclude all known shortest moves from the negative loss. A within-state shuffle permutes only positive error counts, preserving the exact zero set and the multiset of negative weights.

The contrastive term weights each invalid move by the reciprocal of its positive failure count. It puts the most pressure on near misses. The price objective supervises minimum-charge first moves at the shortest verified length and also credits other shortest moves. A search that reaches its bound without a solution supplies no optimality target. [Training code](refute.py) specifies all fallbacks and loss weights. No reinforcement learning was used.

## Results

The order within a triple is seed 663, 1189 and 2731. Each column uses the same 3,072 problems from 118 generated parents. The percentages are mean nominal savings after reverting costlier or missing answers. Each attempt is limited to seven gates. Backtracking tries up to six compatible choices at a time. The timed run applies an additional 500 µs native thread CPU limit to each problem and discards late results.

| Objective | Direct completions | Direct savings | With backtracking | Retry savings | With CPU cap | Capped savings |
|---|---|---:|---|---:|---|---:|
| Witness | 2501 / 2626 / 2500 | 8.422% | 2923 / 2921 / 2923 | 8.805% | 2738 / 2785 / 2722 | 8.509% |
| Valid substitution | 2518 / 2471 / 2527 | 8.228% | 2923 / 2921 / 2920 | 8.678% | 2759 / 2713 / 2744 | 8.352% |
| Substitution with errors | 2560 / 2583 / 2444 | 8.432% | 2925 / 2927 / 2923 | 8.868% | 2784 / 2775 / 2701 | 8.550% |
| Substitution with shuffle | 2574 / 2477 / 2517 | 8.438% | 2926 / 2927 / 2926 | 8.853% | 2778 / 2688 / 2741 | 8.580% |
| Price | 2693 / 2680 / 2636 | 9.082% | 2931 / 2930 / 2930 | 9.413% | 2795 / 2794 / 2806 | 9.123% |
| Price with errors | 2687 / 2664 / 2571 | 9.016% | 2931 / 2929 / 2925 | 9.406% | 2806 / 2793 / 2779 | 9.118% |
| Price with shuffle | 2708 / 2679 / 2558 | 9.068% | 2928 / 2931 / 2924 | 9.421% | 2759 / 2806 / 2779 | 9.120% |

The 21 fits used 888.34 CPU seconds in total. The largest per-process training peak was 328.2 MiB. All 63 evaluations together spent 128.64 native CPU seconds decoding, excluding Python setup and independent verification. No GPU ran these jobs. The [seed directories](results/substitutions) contain process times, peak memory, training histories, four named-tensor exports per run, programs, failure indicators and per-problem times.

The [paired analysis](results/substitutions/paired.json) resamples parents jointly across all seeds and methods. It retains repeated measurements within each parent. Its intervals describe conditional variation across these 118 parents, without correction for model selection or multiple comparisons. Price increased the mean first-pass completion rate over imitation by 4.15 percentage points (paired 95% interval 3.14 to 5.25 points). With retries that difference was 0.26 points (0.08 to 0.46). Adding error weighting to the price objective changed the direct rate by −0.94 points (−1.35 to −0.57). Error weighting has no consistent benefit over its shuffle. The findings do not establish how other counterexample strategies would perform.

## Verify from the bundled synthetic input

Use the [project environment](../../forge/README.md). This replay requires no network, private RTL, training cache or third-party weights. It checks the input commitment, paired initialization and all 84 exports. The full replay independently runs every returned program as an AND-inverter graph on all its input rows, checks its two outputs jointly, replays the selected phase assignment and recomputes the statistics. The timing cutoff uses the stored observations. Fresh timing can vary.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
make -C studies all
python3 studies/expert/project.py
python3 studies/expert/splices.py
python3 studies/expert/paired.py
```

## Retrain from scratch

Run from the repository root. The first call reconstructs the earlier synthetic corpus. The teacher and training programs resume from their own trusted local checkpoints. The released archives contain no optimizer state. To regenerate the larger ledger, omit the optional early stop on `exhaust.py`.

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
r=studies/expert
make -C studies all
work=$(mktemp -d)
bash forge/extension.sh "$work" generate
d="$work/train"
src="$d/relation1200.sqlite"
python3 "$r/exhaust.py" "$src" "$d/lifetime.sqlite" --until 76
python3 "$r/trails.py" "$src" "$d/lifetime.sqlite" "$d/trails.sqlite" --limit 11520
for seed in 663 1189 2731
do
  set --
  for recipe in witness splice errors permuted cells cells-errors cells-permuted
  do
    name=$(printf '%s' "$recipe" | tr -d '-')
    dir="$work/$seed/$name"
    python3 "$r/refute.py" "$src" "$d/lifetime.sqlite" "$d/trails.sqlite" "$dir" \
      --label "$recipe" --seed "$seed"
    set -- "$@" "$name=recurrent@$dir/best.safetensors"
  done
  python3 "$r/write_eval.py" "$src" "$work/$seed/trace" "$@" \
    --count 3072 --steps direct retry time500
  python3 "$r/write_audit.py" "$src" "$work/$seed/trace" "$work/$seed/audit.json"
done
python3 "$r/paired.py" --source "$src"
```

The last command compares the regenerated development inputs to the public archive and rechecks the released runs. Each new fit has its own separate `report.json`. For an exact replay of the recorded per-example results, use the bundled traces.

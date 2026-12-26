# Learning to write a complete two-output circuit

A 5,737-parameter network trained from random weights writes a gate at a time. It receives a joint relation over up to eight inputs. Each row specifies a nonempty set of allowed two-bit codes. The policy sees neither a source circuit nor a solution length. These experiments use generated development circuits only. They leave the released sparse model and the preregistered CPU study unchanged.

## Where the labels come from

With `m` live signals, `r` binary instructions still to write and two roots, there are `2r + 2` operand and root slots. Every live signal and every new instruction needs at least one use in a reduced program. Thus at most `r + 2 − m` uses may keep their operand alive. The [teacher](lifetime.cpp) enumerates actual initial supports, instructions and last uses under this bound. A gate may be a signed AND or XOR. Every contraction intersects the allowed code sets of all rows which become indistinguishable. Empty intersections reject the transition. A surviving intersection may still be impossible to realize within the remaining gate count.

At the first feasible length the teacher computes a minimum [phase assignment](phase.cpp) for each completion. It tracks every first action attaining the least charge. The prices use a restricted two-input library and share inversions. They omit outside fanout, global optimization, interconnect and timing. Neither the prices nor the number of gates establish physical area.

* At a four-gate horizon, the independent earlier implementation and the new teacher agree on 972 solutions and 1,275 misses in their common domain, including 121,495 action entries. The new teacher solves 448 of the other 825 instances.
* With a seven-gate horizon and a three-million-transition ceiling, 2,531 of 3,072 development cases finish with a solution, including three requiring no instruction. The other 541 supply no optimality labels. Generating this split took 73.22 CPU seconds in ledger chunks. [Audit](results/cofactor/label-audit.json)
* For every candidate instruction the [feature extractor](cofactor.cpp) computes 72 features from the four cofactors of the two operands. The [network](racer.py) pools over candidate gates and predicts an instruction score and an auxiliary length distribution. The [writer](author.cpp) begins on a smallest irreducible support, breaking ties by bit mask. Within an operand retention count it chooses the highest-ranked compatible instruction. It prefers consuming both operands, then one, then neither. The policy runs again on the new relation. Greedy decoding never rolls back an instruction. Limiting the support and choosing a single path make this procedure incomplete.

## Matched supervision

All nine runs use 1,920 fit windows from 525 parents, 8 epochs and the same 3,072 development windows from 118 different parents. Each seed starts with identical tensors in all three arms. The witness arm learns every source instruction with two primary operands and the source length clipped at seven. The shortest arm learns every shortest first move. The priced arm places 88% of the move loss on the cheapest of those and 12% on the full shortest set. Both use known optimal lengths, with source fallback on unknowns. Zero-length cases have no optimal first move and use the source move. The checkpoint criterion prioritizes priced first-action accuracy, then shortest-action accuracy, then priced log likelihood.

| Seed | Initial | Witness | Shortest | Priced | Priced INT8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 663 | 155 | 2182 | 2089 | 2321 | 2318 |
| 1189 | 322 | 2172 | 2091 | 2313 | 2301 |
| 2731 | 105 | 2177 | 2107 | 2330 | 2331 |

Entries are first choices in the minimum-charge set out of 2,528 positive-length solved cases. The final-epoch priced scores equal the selected scores in all three runs. Development selection favors this metric. Each run used 16.95–22.54 process CPU seconds, under 320 MiB peak RSS and zero GPU seconds. The [nine training logs and 36 exports](results/cofactor) include all epochs, initial, final, selected and row-quantized selected weights.

## Whole-program check

On the first 512 development problems, the six arms share the same grammar, compatibility checker, seven-gate horizon and limit of 32,768 transitions. The learned arms use seed 663. A solved problem requires a complete valid program. Savings retain the less expensive of the source and the proposal after independent verification. Failures, ties and higher costs contribute zero. The denominator is 10,035 source price units over all 512 problems.

| Ordering | Greedy solves | Greedy cheaper | Greedy units saved | Retry solves | Iterative solves | Retry at 500 µs | Iterative at 500 µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed order | 285 | 95 | 437 | 460 | 457 | 435 | 419 |
| Cofactor formula | 206 | 72 | 368 | 418 | 412 | 357 | 320 |
| Initial | 300 | 118 | 562 | 447 | 445 | 359 | 240 |
| Priced first move only | 306 | 121 | 551 | 485 | 479 | 464 | 417 |
| Witness at every move | 385 | 160 | 769 | 491 | 482 | 470 | 283 |
| Priced at every move | 420 | 203 | 910 | 489 | 482 | 471 | 282 |

Against imitation, the priced greedy policy gains 6.84 percentage points in completions and 1.41 points in retained price savings. The paired percentile intervals are [3.39, 10.06] and [0.78, 2.08] points respectively (10,000 resamples of 97 parent groups). These intervals cover parent variation conditional on one training seed. They exclude model selection and runtime variation.

Backtracking tries up to six compatible moves at each node. Iterative search also varies the gate limit. The time budgets charge native thread CPU including inference, discard late answers and exclude Python setup and independent replay. The greedy priced writer spent 70.23 ms total, against 4.8 ms for fixed order. The priced policy loses two completions to imitation with retries and trails fixed order at 500 µs with iterative search. There is no uniform speed advantage. See the [complete traces](results/cofactor/trace) and [independent audit](results/cofactor/writer-audit.json). These numbers do not measure RTL area, routed timing or generalization to CPU designs.

## Reproduce

Use the pinned [environment](../../forge/README.md) at the repository root. The example assumes a fresh directory for both ledgers. Each `--until` on a ledger limits the number of new chunks. Omit that flag to resume through the remaining fit data. On an x86 host with AVX2 and POPCNT the measured build used `RAPID_ARCH="-mpopcnt -mavx2"`. Omit that option on other hosts.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
r=studies/expert
model="$r/results/cofactor"
make -C studies check-expert RAPID_ARCH="-mpopcnt -mavx2"
work=$(mktemp -d)
bash forge/extension.sh "$work" generate
d="$work/train"
src="$d/relation1200.sqlite"
python3 "$r/root_data.py" "$src" "$d/roots.sqlite" --until 16
python3 "$r/exhaust.py" "$src" "$d/lifetime.sqlite" --until 26
python3 "$r/audit_depth.py" "$src" "$d/roots.sqlite" "$d/lifetime.sqlite" \
  "$model/label-audit.json" --compare
python3 "$r/write_audit.py" "$src" "$model/trace" "$model/writer-audit.json" --check
for seed in 663 1189 2731
do
  for label in cells short witness
  do
    python3 "$r/colearn.py" "$src" "$d/lifetime.sqlite" "$work/$label-$seed" \
      --limit 1920 --epochs 8 --seed "$seed" --label "$label"
  done
done
python3 "$r/depth_trial.py" --root "$work"
python3 "$r/write_eval.py" "$src" "$work/writer" ordered=order rule=rule \
  init=recurrent@"$model/cells-663/initial.safetensors" \
  exact=recurrent@"$model/cells-663/best.safetensors" \
  static=first@"$model/cells-663/best.safetensors" \
  witness=recurrent@"$model/witness-663/best.safetensors"
python3 "$r/write_audit.py" "$src" "$work/writer" "$work/audit.json"
```

The released `cells-663` training run stopped after epoch one with `--until 1`, then resumed by rerunning without that flag. The trainer checks the ledger, code and recipe before restoring optimizer state from a trusted local checkpoint. Only safetensors are distributed. The trial audit recomputes the selected epoch, starting tensor equality within each seed, export hashes and INT8 conversion. The independent program audit replays the saved instructions against the original development relations and reprices all answers. Fresh measurements can differ on timed arms.

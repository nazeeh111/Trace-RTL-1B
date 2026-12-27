# Learning from forced gate and lifetime decisions

The [previous joint policy](../expert/RETENTION.md) predicts a likely first operation and which wires to keep. The cheapest bounded witness for a state can be a bad teacher if a greedy decoder cannot finish the rest of that witness. This experiment changes supervision to the **consequences of taking a particular action with a particular continuation policy**.

1. Use the [larger joint network](results/largercost29) trained on cost-first bounded solutions. Cache its scores and the shared and conditional scores from the frozen [second sparse policy](../expert/SPARSE2.md). Grouping queries by expert changes the order of floating point products. On 5,322 checked states it changed five prior maxima across channels. The maximum absolute score difference was $3.82\times10^{-6}$ or less. The grouped bank defines the fit.
2. Form a set of up to eight legal actions per state before seeing labels. The first is the joint policy choice. [The intervention generator](rebranch.py) adds alternatives from shared and specialist predictions, retention perturbations and expert score changes. Commit the gate and zero, one or two last uses. Finish with the same greedy joint decoder under a ten-gate limit including that first action. Verify the relation, prune unused gates, replay it and price the surviving program after phase assignment. An unfinished path is a censored observation.
3. [Encode](afterstate.py) the proposed action, parent scores, live inputs and predicted statistics after the decision. A [56,324-parameter set network](counterpolicy.py) compares these states. Two rounds mix per-item, pooled and relative features. The loss includes negative log probability of the set of least-charge completions, capped expected regret, success classification and Huber loss for observed regret. We do not treat a censored completion as an infeasibility certificate.
4. At deployment the [advisor](value_trial.py) re-evaluates each beam frontier and keeps legal backup actions. The behavior depends on earlier predictions. A one-step counterfactual gain need not survive this distribution change. The [independent panel](../independent/PROTOCOL.md) fixes whole-design methods before collection.

## What the labels support

There are 37,584 distinct relation states and 300,666 forced actions. A different action could lower charge in 8,009 states where the greedy choice finished, or recover a solution in another 175. These counts measure opportunity under the fixed continuation policy. Prices use nominal cell charge, without synthesis, routing, timing or buffer insertion.

Train the set model on 33,826 states and select a checkpoint using 3,758 states from separate parent groups. This is a calibration split. The frozen sparse policy had access to the wider synthetic training pool. Each full treatment below uses the same seed 757, menus, initialization, 14 passes and checkpoint selection rule. Rank checkpoints by total regret plus 18 per missed state that had a completion, then optimal count and teacher agreement. The imitation control therefore also benefits from outcome-based checkpoint selection. Quantize the selected linear weights and score them again. The full training log and all exports are [included](results).

| Action rule, INT8 reranker where used | Minimum charge choices | Cheaper | Costlier | Rescued | Broken | Penalized regret |
|---|---:|---:|---:|---:|---:|---:|
| First joint action | 2,889 | 0 | 0 | 0 | 0 | 2,309 |
| Supervised first action | 2,941 | 135 | 82 | 3 | 3 | 2,119 |
| Shuffled training costs | 2,543 | 232 | 642 | 3 | 8 | 4,100 |
| Consequences | 3,098 | 402 | 195 | 7 | 7 | 1,700 |
| Consequences and imitation | 3,106 | 386 | 163 | 7 | 5 | 1,700 |

Cheaper and costlier compare to the joint choice on rows where both actions finish. Rescued and broken count changes in completion. Minimum charge counts ties. None of these metrics is an RTL area measurement. Under this score the mixed treatment and pure consequence model tie. We commit to the pure consequence model for the new primary test to isolate the intervention.

## Reproduction

From the project root follow the [setup](../../forge/README.md), [second sparse release](../expert/SPARSE2.md) and [retention data recipe](../expert/RETENTION.md#training) through `master.sqlite`. The [training script](retrain.sh) accepts that retention directory and a new private work directory. It compares the trained weights against the published bytes. Work locally with your own resumable checkpoints.

```sh
make -C studies
make -C studies/schedule check
bash studies/continuation/retrain.sh "$work/retention" "$work/decisions"
python3 studies/independent/methods.py --verify
```

The extra `--audit` pass rebuilds branch outcomes. [Branch checking](../audits/branch_check.py) validates submitted programs with a separate evaluator and recomputes prices from the surviving gates. Epoch checkpoints include the optimizer and current champion. Rerun with the same paths to resume. The `compact33`, `teacher33` and `false33` directories cover an earlier eight-epoch experiment on only the first 14 blocks. They have different denominators.

To optimize a supported combinational module, explicitly confirm that the [fixed contract](../../forge/evaluation/PROTOCOL.md) is appropriate. Use a fresh output directory each time.

```sh
python3 studies/independent/trace_local.py forge/examples/word_ops.v word_ops "$work/attempt" \
  --nangate45-2ns --policy plan8 --attempts 1
python3 studies/independent/trace_local.py forge/examples/word_ops.v word_ops "$work/replay" \
  --nangate45-2ns --replay "$work/attempt"
```

The API is `trace_local.optimize(source_bytes, top, directory, contract=CONTRACT)` with `studies/independent` on the Python import path. Use a dedicated process in its main thread. The output is Verilog bytes plus a report dictionary. The directory contains `result.v`, `report.json` and the verification evidence. Passing `--route` with the verified Nangate45 platform on both invocations adds the physical comparison. No such option means mapped area and static timing only. `plan8` uses INT8 sparse and reranking stages with floating point auxiliary models. Replay independently remaps and verifies an accepted result. Failure returns the input.

## Check the recorded actions

```sh
d=studies/continuation/results
python3 studies/audits/branch_check.py "$d/branches.json.gz" "$d/branches.json" --test
```

The [ledger](results/branches.json.gz) includes 298,534 completed programs and 2,132 censored continuations. The checker reads the pre-pruning operations, enforces last uses, recomputes the reachable program, evaluates all required outputs and charges each surviving circuit again. The negative tests change the decision, price, output or completion status, or attempt to reuse a retired operand. Training and calibration use disjoint sets of 557 and 61 parents. The ledger records synthetic relation values, masks and proposed programs. No external processor sources enter the ledger.

* In 1,210 states every cheapest observed program **added** a live wire on the first instruction. This can happen only by retaining both operands. In 432 states every minimum-charge continuation used more surviving instructions than the shortest available program.
* The best intervention in a menu was absent from the supervised action set in 2,666 states, counting a tie as present if any winning action was supervised. The shortest-path teaching signal and realizable policy behavior can differ.
* Generating the bank took 316.75 process CPU seconds and creating the action records took 608.19. The extra regeneration pass used 217.45 CPU seconds. The [summary](results/branches.json) lists original per-partition counts. The online policy receives no teacher labels, witnesses or stored costs.

On the bundled `word_ops` development example, the [first quantized planning attempt](results/first.json) maps to 223.706 µm² and +1.048957 ns slack, versus 370.538 µm² for default ABC and 356.972 µm² for the strongest eligible map. The [independent replay](results/replay.json) repeats the exact result. This is 37.33% below the stronger comparison. The [previous quantized policy](../expert/SPARSE2.md) got a smaller 218.918 µm² on this example. Evidence here covers mapping and setup timing. It cannot establish a routing gain or identify the contribution of any individual network.

# What can a Boolean construction model learn from a failed rewrite?

[Checkpoints](results/archives.json) · [Training data recipe](retrain.sh) · [Loss](experts.py) · [Whole-circuit controls](../forest/pair_tests.py) · [V3 parent](../liveness/README.md)

V4 continues the sparse V3 gate generator. A single action emits a gate with signed inputs and determines what stays live. The new training signal asks what would have happened had the model chosen a different gate at the same point in the program. Each complete proposal must still pass the independent verifier.

## Weights

This is a specialized circuit model with 1,000,525,006 parameters, 1,216 feed-forward experts and 1,309,006 parameters active at a decision. It uses a fixed routing tree. The action vocabulary and input encoding are defined in [the V3 data transform](../liveness/routing_data.py). It does not tokenize general Verilog or natural language. The model inherits the entire V3 checkpoint. In this continuation we trained 484 visited experts on 90,209 fitting records and copied 732 unchanged. A change in one expert affects only decisions that visit it.

Each treatment optimizes dense expert weights for three epochs on the same CPU data. After training, a rank-12 decomposition and signed INT8 factors encode matrix differences from V3. [The reader](continued.py) reconstructs each expert on demand. The factors are storage for the new parameter values. They are excluded from the parameter count. The main update changes 398,038,901 stored parameter positions. Each treatment ships 38 inference shards totaling 49,892,712 bytes before ZIP headers. All five require V3.

## What changed in training

1. Run frozen V3 and conventional searches on the same joint output relations. Replay their answers. Repeatedly construct an isolated circuit and a four-copy circuit with shared programming wires. Record mapped area, slack and a proof of each proposal. See [collection](proposals.py) and [additional search](peer.py).
2. For each state, hold the consumer suffix fixed and try substituting ready gates. Enumerate the complete joint truth relation and count the fraction of rows each substitution violates. A failing substitution can still work with a different suffix, so [the trainer](teaching.py) uses a penalty instead of deleting it from the vocabulary.
3. Give all arms the same set-valued behavioral loss. On decisions with distinct feasible prices, add cross entropy against a soft distribution favoring the cheaper completions. The counterexample term is the mean square root of the violated fraction under the model's gate probabilities. The shuffle arm keeps the counterexample term but permutes prices within a state. No reinforcement learning was applied.
4. Keep original source groups together, discard repeated or related states, and exclude the reserved signatures before taking updates. The [cohort digest](results/full87/job.json) binds the data. These are internal synthetic comparisons on an existing partition. The [processor cohort](../transfer/README.md) is separate.

## Does supervision help?

On 10,831 internal validation states, 2,778 have choices with different prices. The table counts decisions that rank a cheapest witnessed choice first after restricting the ranking to witnessed actions. It also reports how often the unconstrained top action is among those witnessed. These are diagnostic metrics on given prefixes. A hit alone does not imply an area reduction.

| Continuation | Cheapest before compression | Cheapest in export | Witnessed top action in export | CPU seconds |
|---|---:|---:|---:|---:|
| Frozen V3 | 2,036 | 2,036 | 9,236 | — |
| [Behavior only](results/sft87/coverage.json) | 2,042 | 2,038 | 9,257 | 1,016 |
| [Counterexamples](results/cex87/coverage.json) | 2,037 | 2,037 | 9,249 | 1,030 |
| [Mapped cost](results/imp87/coverage.json) | **2,057** | 2,056 | 9,201 | 1,010 |
| [Counterexamples and shuffled cost](results/scr87/coverage.json) | 2,039 | 2,041 | 9,220 | 1,020 |
| [Counterexamples and mapped cost](results/full87/coverage.json) | 2,054 | **2,059** | 9,221 | 1,018 |

The joint export gains 23 cheapest choices over V3 but loses 15 witnessed actions. The cost-only export trails it by three cheapest choices. This is weak evidence for adding counterexamples to cost supervision. Training times sum the individual shard CPU charges and exclude data generation. The largest process peak among these runs was about 544 MiB. No GPU time was used.

## Can a learned cost model beat more classical search?

A separate [graph predictor](../forest/critic.py) scores complete Boolean programs. It looks at shared and replicated logic before mapping. Its comparison uses three seeds and includes linear, bag-of-features, pointwise, shuffled-label and analytical cut controls. The [per-program measurements](../forest/results/all88.json.gz) include an oracle that sees measured prices, useful only as a bound. Against four-input cut mapping on the same pool, the three joint seeds reduce the sum of mapped areas by 1.28%, 0.71% and 1.34% on the first proposal, and 1.09%, 1.03% and 1.17% with search. The ensemble achieves 1.47% and 1.11%. A pointwise control also performs well.

In a [second comparison](../forest/results/pair93.json.gz) give the cut heuristic an additional search under a transformed input order. Each side may submit the same number of circuits per query. Both sides solve 379 of the same 384 local requests. The remaining five are failures on every arm. For seed 5131 against the 24-additional control, 92 best submissions are smaller, 64 larger and 223 tied. The aggregate reduction over the 379 common solutions is 0.94% with a 95% cluster bootstrap interval of 0.08% to 1.85%. Search plus mapping took 84.94 CPU seconds for the learned policy and 87.29 for that control. The larger 64-additional control consumed 94.89 seconds and lost by 1.17%. First-proposal reductions were 1.15% and 1.38%. The first pair used similar CPU time. These small circuits have ample timing margin. Neither result is evidence about post-route processor area, hardware or the marginal value of the billion-parameter model.

## Reproduce

Start with the tool versions and native builds in the [V3 instructions](../liveness/README.md). The commands below assume the repo root. Use a private work directory. Only install one treatment if desired, e.g. `--arm full87`. Hugging Face supplies the same individual files via `--source hf`.

```bash
set -e
make -C studies/outcomes
make -C studies/forest
python3 studies/liveness/fetch_v3.py --source github
python3 studies/outcomes/fetch_v4.py --source github --arm all
python3 studies/outcomes/fetch_v4.py --check --arm all
work=$(mktemp -d)
bash studies/outcomes/retrain.sh "$work" all
```

Run stages separately in order using `restore`, `labels`, `updates`, `estimate`, `compare`, `beam` and `wider`. The script can resume interrupted collection and expert adaptation. It reconstructs [the licensed training archive](../liveness/lessons.jsonl.gz) into an isolated directory. The third argument can select an existing verified V3 policy directory. Full replay includes synthesis and can take substantially longer than fitting. Inspect [training logs](results/log/) and the per-treatment `stripes.json` for CPU time, peak memory and checkpoint membership. Numerical decompositions and runtime measurements can vary across CPU builds.

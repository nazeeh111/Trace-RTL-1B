# Which learned decisions survive implementation?

The [new experiments](results/stage4) test whether a model can construct useful gates from a circuit specification, learn which expressions should share logic and improve after receiving a failed proof or a measured implementation. The available processor results in this section are **development** measurements. They influenced the design of the algorithm. The synthetic evaluation folds have been used repeatedly. Only a separately frozen evaluation can support a claim about new processors.

## Learning where to share

A [factoring network](factor/incidence.py) takes a set of demands, each requiring a product of signals. For every potential pair it encodes which other signals compete for the same demands. It exchanges messages between proposed gates sharing an endpoint, predicts the regret of extracting each gate, creates a gate and updates all affected demands. The network receives no input names or family IDs. For associative XOR the same decisions apply after cancellation.

A [dynamic program](factor/divide.py) provides targets for every first move. If signals occur in sets of demands $A$ and $B$, a move extracts their product everywhere in $A\cap B$. The reward is $|A\cap B|-1$ gates. The remaining occurrences form the three columns $A\cap B$, $A\setminus B$ and $B\setminus A$. A column needed once cannot yield additional sharing. We optimize over this grammar of maximal extractions. Arbitrary Boolean restructuring and partial reuse are outside the optimality guarantee.

We assigned generator families before sampling. A permutation-invariant incidence signature suppresses duplicates, including ambiguous collisions. We discarded cases with fewer than two moves and problems exceeding the teacher's 4,000-state limit. This selects tractable problems. The [retained counts](results/stage4/data/factors.json) are 10,440 training examples, 5,384 validation examples and 7,349 transfer examples from three different families.

| Strategy | Complete trajectories reaching the grammar optimum | Gates lost relative to optimum |
|---|---:|---:|
| Greedy | 6,254 | 1,178 |
| Prefer equal columns | 6,438 | 959 |
| One-step lookahead | 6,383 | 1,030 |
| Shared network, seed 71 | 7,166 | 184 |
| Shared network, seed 508 | 7,161 | 188 |
| Shared network, seed 871 | 7,175 | 175 |
| Dynamic int8, seed 71 | 7,157 | 192 |
| Random initialization, seed 71 | 2,239 | 9,984 |

[Trajectory measurements](results/stage4/transfer/factor.json) include other seeds and controls. The equal-column rule saved 47,091 gates. The network with seed 71 saved 47,866, a further 775 gates across all tasks. It cost 8.01 CPU seconds against 0.49. A large increase in exact solutions can correspond to a modest decrease in gate count. Neither the teacher nor this score accounts for Liberty cells, buffers or timing.

## How counterexamples change program recovery

For the [joint operand Transformer](JOINT.md), a terminal program must satisfy the exhaustive two-output relation. The [transfer panel](relation/panel.py) starts with a 35% sample and permits up to three rounds with up to six additional observations per refinement. One policy receives a failed input assignment, another receives a random hidden row with the same per-step count rule. Histories and actual numbers of queries diverge after the first different decision. These are counterexamples from exact enumeration. The whole-design optimizer uses an independent SAT query.

| Frozen policy on 512 tasks | All rows available | Refine with failures | Refine randomly |
|---|---:|---:|---:|
| Analytic contraction | 106 | 59 | 48 |
| Original gate policy | 231 | 132 | 101 |
| Operand Transformer, epoch 2 | 406 | 270 | 166 |
| Operand Transformer, epoch 12 | 384 | 228 | 148 |

[Common controls](results/stage4/transfer/refinements.json) and [longer training](results/stage4/transfer/scale.json) use beam four and a seven-gate cap. Program recovery alone allows equal-cost or larger solutions. For example, with all rows given and regressions reverted, epoch 12 saved 0.652% of total local mapped area, compared with 0.534% at epoch two. Without reverting regressions, epoch two **increased** area by 0.173%. These [remaps](results/stage4/transfer/remap-refutation.json) measure isolated problems. They cannot certify RTL changes.

A second test varies what the policy sees **during training**. We collected [8,192 training problems](results/stage4/transfer/witnesses.json) and continued the identical early checkpoint with the same three seeds in each condition. [Results](results/stage4/transfer/refutation.json) for seeds 101, 404 and 607 follow.

| Training signal | Solved with complete input | Solved with failed-row refinement |
|---|---|---|
| Complete input | 415, 413, 413 | 268, 269, 272 |
| Random refinement | 435, 434, 434 | 301, 298, 303 |
| Failed-row refinement | 426, 430, 427 | 285, 286, 285 |

Failed rows help a frozen search. Training on them lost to random refinement on both measures. For the [implementation experiment](results/stage4/transfer/training-cost.json) we mapped 32,931 distinct circuits. Of 7,258 usable training problems, only 1,174 had competing alternatives and 785 admitted an improvement. Full-table transfer recovery was 406, 406, 404 with imitation, 418, 418, 420 with nominal gate supervision and 411, 413, 418 with measured supervision. [All conditions](results/stage4/transfer/cost.json) use the same beam. The dispersion and sparse signal do not justify a reinforcement-learning stage.

The [first mapping measurements](results/stage4/transfer/remap-cost.json) combined disjoint observations into one ABC network to amortize startup. Although a connectivity check excludes shared cells and inputs, ABC decisions depend on the batch. The source total changed from 3,388.574 to 3,383.786 µm² between the two panels on exactly the same inputs. Comparisons are paired within each panel. The [isolated replay](relation/isolated.py) instead reads each graph into a fresh network and checks its equivalence before combining the mapped modules for Yosys area accounting and endpoint timing. It resamples parent seeds together across methods to estimate uncertainty.

## Scale and controls

The [expanded data](results/stage4/data/relation1200.json) comprise 61,976 fit problems, 12,627 development problems and 17,859 mixed-family problems from the original synthetic generator. No third-party RTL enters pretraining. See [split and duplicate limitations](JOINT.md). On [1,536 mixed problems](results/stage4/transfer/expanded.json) drawn from later seeds, the compact epoch-two decoder completed 1,237, its int8 version 1,235 and its masked control 292. The epoch-12 decoder completed 1,108 and the four-layer model 1,157. The original gate policy completed 689 under the same four-wide beam. A bigger network and longer imitation training both failed to raise recovery here.

| Training run | Literal tokens | Throughput in literal tokens/s | Peak process KiB |
|---|---:|---:|---:|
| [Three layers, width 96](results/stage4/training/operand-scratch-327.json) | 3,489,240 | 1,817 | 920,360 |
| [Four layers, width 160](results/stage4/training/wide-scratch-327.json) | 2,326,160 | 477 | 995,664 |
| [16-expert pilot](results/stage4/training/switch-smoke16.json) | 55,062 | 343 | 381,428 |

Elapsed throughput includes contention on a shared CPU host. No GPU was used. Signs of live circuit signals form the literal tokens. The [router](relation/switch_router.py) learns a partition from fit-set representations and prediction residuals. The [conditional model](relation/switch_model.py) shares attention and the action head, then selects the feed-forward layers for one route through all four blocks. Those layers start from the project's own randomly pretrained four-layer checkpoint. Each specialization is trained separately. Matrix differences are compressed with signed int8 values and scales after optimization. Optional int8 inference also quantizes linear operations. This is a circuit program generator. It cannot complete text.

The **pilot** has 13,623,121 parameters and activates 1,287,121 per state. We stopped it after update nine, resumed and compared the index and both shards with [uninterrupted training](results/stage4/training/switch-replay.json). All bytes matched. It recovered the recorded next action on [430 of 508 states](results/stage4/transfer/smoke-accuracy.json) against 438 for bypass and 436 for shuffled routing. Each condition solved [18 of 24 programs](results/stage4/transfer/smoke-program.json). That is negative evidence for the benefit of specialization. The [int8 decoder replay](results/stage4/development/cli-switchdry.json) used eight routes and reduced area from 94.164 to 88.046 µm² with +1.492688 ns setup slack. Verification and independent replay took 8.334 and 6.062 CPU seconds. The full invocation took 21.006 CPU seconds. This is a known development circuit.

## Layout changes the result

We repeated the [earlier RISC-V ALU experiment](results/stage2/riscv-alu.json) at a common 72 µm square floorplan. The guarded sizing mode checks predicted driver load against 87% of the library limit before detailed routing. It applies the same repair rule to both circuits. This mode was developed after [adverse physical results](RESULTS.md).

| Implementation | Routed cell area in µm² | Extracted setup slack in ns |
|---|---:|---:|
| Standard synthesis | 1,305.528 | +0.244120 |
| Independent coding-agent compiler | 909.454 | +0.410641 |
| Gate learning disabled | 970.900 | +0.693520 |
| Gate policy `paired-f17` | 890.834 | +0.484104 |

[OpenROAD receipts](results/stage4/physical/guarded.json) include the failed initial reference verification and the successful repeat. Clean runs agree on routed Verilog, DEF and the SPEF content after excluding its generation date. The trained gate policy saved 31.76% against standard synthesis and 2.05% against the independent compiler on this one block. The disabled control had more timing margin. These numbers concern a compact model on development data. No hardware was measured.

## Reconstruction

Follow the [tool and library setup](README.md). The [executable recipe](extension.sh) uses a scratch directory `$d`. Use a fresh directory for independent training. The `generate` stage builds the original 600-parent databases before extending copies to a target of 1,200. This preserves the original split and training trajectories. The artifact records count actual usable roots. Set `LIB` to the pinned Liberty file and use the deployment host's available memory and disk when selecting stages.

```sh
bash forge/extension.sh "$d" generate
bash forge/extension.sh "$d" standalone
bash forge/extension.sh "$d" scale
bash forge/extension.sh "$d" feedback
bash forge/extension.sh "$d" labels
bash forge/extension.sh "$d" cost
bash forge/extension.sh "$d" value
bash forge/extension.sh "$d" factor
bash forge/extension.sh "$d" map-factor
bash forge/extension.sh "$d" order
bash forge/extension.sh "$d" map-order
bash forge/extension.sh "$d" sparse-pilot
```

`factor` and `order` generate independent original synthetic datasets and need no RTL corpus. `order` learns a variable ordering for many outputs at once with an exact subset dynamic program as teacher. Its [spectral duplicate filter](order/problems.py) may exclude distinct tasks. The `phase` stage trains on signed gate prices. To run `placed` afterwards, prepare the pinned RC platform in `$d/routing` with `parity/fetch_rc.py`. The optional `context`, `adapt` and `set` stages compare learned conditioning. The latter two use the [separately obtained TinyLlama backbone](TRAINING.md) at `$d/tiny`. Place the [reconstructed decoder](../blocks/README.md) in `$d/dev/riscv_decoder.v` to repeat the pilot CLI measurement. With that input absent the recipe uses the bundled synthetic example. The larger conditional run has separate `sparse` and `sparse-test` stages. Check the capacity calculation and local resource limits first. Release checksums identify published snapshots. Timing, RSS, floating-point reductions and wall-dependent timeouts can change between hosts.

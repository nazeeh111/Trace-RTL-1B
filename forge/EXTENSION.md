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

For the [first 1,024 problems in identifier order](results/stage4/transfer/factor-mapping.json), we evaluated each proposed graph exhaustively, mapped it in a separate ABC network, checked equivalence and independently totaled library areas in Yosys. OpenSTA checked every endpoint. All met the setup constraint. Caching reduced the panel to 8,608 mapping requests across batches. This took 642.42 CPU seconds including 542.03 for mapping and checks.

| Plan | Smaller / larger before fallback | Saving after fallback | Without fallback |
|---|---:|---:|---:|
| Greedy | 198 / 170 | 1.250% | −0.005% |
| Equal columns | 199 / 161 | 1.263% | 0.130% |
| One-step lookahead | 200 / 166 | 1.277% | 0.062% |
| Random initialization | 159 / 231 | 1.042% | −0.864% |
| Shared network, seed 71 | 211 / 139 | 1.374% | 0.491% |
| Shared network, seed 508 | 207 / 137 | 1.363% | 0.481% |
| Shared network, seed 871 | 200 / 136 | 1.371% | 0.483% |

The denominator is the 9,853.172 µm² sum for balanced products. Seed 71 saved 9.576 µm² beyond one-step lookahead, with 76 wins, 61 losses and 887 ties after fallback. The improvement is much smaller than the advantage in exact trajectories. The synthetic problems share construction patterns. This measurement gives no estimate for unseen processor blocks.

## How counterexamples change program recovery

For the [joint operand Transformer](JOINT.md), a terminal program must satisfy the exhaustive two-output relation. The [transfer panel](relation/panel.py) starts with a 35% sample and permits up to three rounds with up to six additional observations per refinement. One policy receives a failed input assignment, another receives a random hidden row with the same per-step count rule. Histories and actual numbers of queries diverge after the first different decision. These are counterexamples from exact enumeration. The whole-design optimizer uses an independent SAT query.

| Frozen policy on 512 tasks | All rows available | Refine with failures | Refine randomly |
|---|---:|---:|---:|
| Analytic contraction | 106 | 59 | 48 |
| Original gate policy | 231 | 132 | 101 |
| Operand Transformer, epoch 2 | 406 | 270 | 166 |
| Operand Transformer, epoch 12 | 384 | 228 | 148 |

[Common controls](results/stage4/transfer/refinements.json) and [longer training](results/stage4/transfer/scale.json) use beam four and a seven-gate cap. Program recovery alone allows equal-cost or larger solutions. Our first [batched remaps](results/stage4/transfer/remap-refutation.json) appeared to favor epoch 12 by 0.652% to 0.534% with regressions reverted. **Mapping every circuit separately reversed that ordering.** The isolated replay below supersedes that area comparison.

A second test varies what the policy sees **during training**. We collected [8,192 training problems](results/stage4/transfer/witnesses.json) and continued the identical early checkpoint with the same three seeds in each condition. [Results](results/stage4/transfer/refutation.json) for seeds 101, 404 and 607 follow.

| Training signal | Solved with complete input | Solved with failed-row refinement |
|---|---|---|
| Complete input | 415, 413, 413 | 268, 269, 272 |
| Random refinement | 435, 434, 434 | 301, 298, 303 |
| Failed-row refinement | 426, 430, 427 | 285, 286, 285 |

Failed rows help a frozen search. Training on them lost to random refinement on both measures. For the [implementation experiment](results/stage4/transfer/training-cost.json) we mapped 32,931 distinct circuits. Of 7,258 usable training problems, only 1,174 had competing alternatives and 785 admitted an improvement. Full-table transfer recovery was 406, 406, 404 with imitation, 418, 418, 420 with nominal gate supervision and 411, 413, 418 with measured supervision. [All conditions](results/stage4/transfer/cost.json) use the same beam. The dispersion and sparse signal do not justify a reinforcement-learning stage.

The [first mapping measurements](results/stage4/transfer/remap-cost.json) combined disjoint observations into one ABC network to amortize startup. Although a connectivity check excludes shared cells and inputs, ABC decisions depend on the batch. The source total changed from 3,388.574 to 3,383.786 µm² between the two panels on exactly the same inputs. Comparisons are paired within each panel. The [isolated replay](relation/isolated.py) instead reads each graph into a fresh network and checks its equivalence before combining the mapped modules for Yosys area accounting and endpoint timing. It resamples parent seeds together across methods to estimate uncertainty.

### Independent mapping replay

[The isolated comparison](results/stage4/transfer/isolated-panel.json) processed 3,242 distinct circuits in 103.32 CPU seconds, of which 76.78 went to mapping and checking. All 512 tasks remain in each denominator. The 38 parent seeds are the units of resampling. Differences are expressed in percentage points of the same 3,510.402 µm² reference sum. A positive difference favors the first policy in the comparison.

| Policy | Area saved after fallback | Raw saving without fallback |
|---|---:|---:|
| Epoch two | 0.758% | 0.152% |
| Epoch twelve | 0.538% | 0.091% |
| Original decoder | 0.727% | 0.083% |
| Original decoder with triple beam | 0.712% | 0.068% |
| Epoch two with failed-row refinement | 0.455% | 0.008% |
| Epoch two with random refinement | 0.303% | −0.023% |

Epoch two beat triple beam by 0.045 points. Its paired 95% bootstrap interval of [−0.280, +0.306] includes zero. Extending training to epoch twelve cost 0.220 points [0.081, 0.356]. Receiving failed rows in place of random rows added 0.152 points [0.015, 0.348]. This last improvement came from only four parent seeds. These intervals describe a repeatedly used synthetic panel with no correction for testing multiple hypotheses. They estimate local subcircuit costs and do not certify whole-design improvements. Measured continuation lost to plain imitation on all three seeds with wide, overlapping intervals.

## Scale and controls

The [expanded data](results/stage4/data/relation1200.json) comprise 61,976 fit problems, 12,627 development problems and 17,859 mixed-family problems from the original synthetic generator. No third-party RTL enters pretraining. See [split and duplicate limitations](JOINT.md). On [1,536 mixed problems](results/stage4/transfer/expanded.json) drawn from later seeds, the compact epoch-two decoder completed 1,237, its int8 version 1,235 and its masked control 292. The epoch-12 decoder completed 1,108 and the four-layer model 1,157. The original gate policy completed 689 under the same four-wide beam. A bigger network and longer imitation training both failed to raise recovery here.

| Training run | Literal tokens | Throughput in literal tokens/s | Peak process KiB |
|---|---:|---:|---:|
| [Three layers, width 96](results/stage4/training/operand-scratch-327.json) | 3,489,240 | 1,817 | 920,360 |
| [Four layers, width 160](results/stage4/training/wide-scratch-327.json) | 2,326,160 | 477 | 995,664 |
| [16-expert pilot](results/stage4/training/switch-smoke16.json) | 55,062 | 343 | 381,428 |

Elapsed throughput includes contention on a shared CPU host. No GPU was used. Signs of live circuit signals form the literal tokens. The [router](relation/switch_router.py) learns a partition from fit-set representations and prediction residuals. The [conditional model](relation/switch_model.py) shares attention and the action head, then selects the feed-forward layers for one route through all four blocks. Those layers start from the project's own randomly pretrained four-layer checkpoint. Each specialization is trained separately. Matrix differences are compressed with signed int8 values and scales after optimization. Optional int8 inference also quantizes linear operations. This is a circuit program generator. It cannot complete text.

The **pilot** has 13,623,121 parameters and activates 1,287,121 per state. We stopped it after update nine, resumed and compared the index and both shards with [uninterrupted training](results/stage4/training/switch-replay.json). All bytes matched. It recovered the recorded next action on [430 of 508 states](results/stage4/transfer/smoke-accuracy.json) against 438 for bypass and 436 for shuffled routing. Each condition solved [18 of 24 programs](results/stage4/transfer/smoke-program.json). That is negative evidence for the benefit of specialization. The [int8 decoder replay](results/stage4/development/cli-switchdry.json) used eight routes and reduced area from 94.164 to 88.046 µm² with +1.492688 ns setup slack. Verification and independent replay took 8.334 and 6.062 CPU seconds. The full invocation took 21.006 CPU seconds. This is a known development circuit.

The [1,216-expert model](SPARSE.md) completed all 13,347 optimizer steps. Its active size is unchanged from the pilot. It has 1,000,503,121 neural parameters across all paths. [Resource measurements](../CAPACITY.md) include contention during fitting. Expert count and fitting set accuracy alone cannot establish that this specialization is useful.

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
bash forge/extension.sh "$d" isolated
bash forge/extension.sh "$d" factor
bash forge/extension.sh "$d" map-factor
bash forge/extension.sh "$d" order
bash forge/extension.sh "$d" map-order
bash forge/extension.sh "$d" sparse-pilot
```

`factor` and `order` generate independent original synthetic datasets and need no RTL corpus. `order` learns a variable ordering for many outputs at once with an exact subset dynamic program as teacher. Its [spectral duplicate filter](order/problems.py) may exclude distinct tasks. The `phase` stage trains on signed gate prices. To run `placed` afterwards, prepare the pinned RC platform in `$d/routing` with `parity/fetch_rc.py`. The optional `context`, `adapt` and `set` stages compare learned conditioning. The latter two use the [separately obtained TinyLlama backbone](TRAINING.md) at `$d/tiny`. Place the [reconstructed decoder](../blocks/README.md) in `$d/dev/riscv_decoder.v` to repeat the pilot CLI measurement. With that input absent the recipe uses the bundled synthetic example. The larger conditional run has separate `sparse` and `sparse-test` stages. Check the capacity calculation and local resource limits first. Release checksums identify published snapshots. Timing, RSS, floating-point reductions and wall-dependent timeouts can change between hosts.

## When many experts lose to one

A [controlled scale test](results/stage4/transfer/sparse-transfer.json) holds the base checkpoint, examples, legal actions and active parameter count fixed. We vary how many sets of four feed-forward blocks are trained. The fitting data are divided among specialists. Consequently the number of updates **per expert** falls sharply at high capacity. The single-path model updates the same projection matrices on all examples. It is distinct from the unchanged base.

| Model | Recorded next action recovered / 16,353 | [Programs recovered](results/stage4/transfer/sparse-program.json) / 1,536 |
|---|---:|---:|
| Unchanged wide base | 13,081 | [1,157](results/stage4/transfer/expanded.json) |
| One expert | 13,275 | 1,180 |
| 32 experts | 13,181 | 1,211 |
| 1,216 experts | 13,089 | 1,138 |
| 1,216 experts with shuffled routing | 13,064 | 1,143 |

The next-action test evaluates logged states. The program test follows decisions in a width-four beam, for up to seven gates. It can find admissible solutions that differ from every recorded one. Neither metric measures final area. The billion-parameter model has a lower mean negative log likelihood than its frozen base (0.602 versus 0.676 nats). Specialization reduced program recovery, and the shuffled control raises doubts about the learned routing rule.

Changing the loss on the **compact** model had a larger effect on program recovery. With [seed 222](results/stage4/transfer/coverage.json), [453](results/stage4/transfer/cov453.json) and [832](results/stage4/transfer/cov832.json), the coverage objective recovered 1,282, 1,297 and 1,292 programs. A loss on the marginal probability of any recorded move recovered 1,184, 1,240 and 1,210, respectively. These are the same 1,536 cases by manifest. The additional term discourages assigning virtually all the probability to a single interchangeable choice. This suggests a reason for the gap between imitation and search. The architecture and data differ from those of the expert study.

The [cached runtime](relation/cached_switch.py) reuses the shared layers and a bounded number of expert projections. On [195 development states](results/stage4/development/cache-speed.json) covering 5,425 action scores the cached and direct implementations produced identical logits within each precision. Four passes measured speedups of 1.38× for reconstructed float and 2.30× for dynamic int8. See the [separate clean-checkout replay](results/stage4/development/clean-sparse.json) for the entire verification chain.

## Teaching all shortest completions

A recorded solution can omit useful moves. The [short-horizon teacher](relation/suffix.cpp) enumerates legal signed ANDs and XORs to finish a relation in two gates, or in three when there are at most six live operands. It retains every first instruction that can achieve the minimum length. The second target breaks ties by minimizing XOR count. Both targets are independent of implementation measurements. The [fit fold](results/stage4/data/suffix.json) contained 48,835 states from 24,576 tasks. Of 18,055 states with a two- or three-instruction completion, 8,913 had at least one equally good move omitted by the recorded trace. In 583 cases the two target sets were disjoint. A search that exceeds the bound yields an unknown label.

The [correction network](relation/triangle.py) sends messages between candidate instructions that meet at a third operand. Messages distinguish the two signs of that operand. The wide Transformer remains frozen. Each condition uses the same input relations, beam width of four and limit of seven instructions. Rows below show the three seeds in fixed order (137, 542, 920).

| Training target | [Programs recovered](results/stage4/transfer/triangle-trial.json) / 512 | [Mapped saving](results/stage4/transfer/triangle-mapped.json) with fallback |
|---|---|---|
| Wide base | 389 | 1.185% |
| Recorded solution | 396, 389, 385 | 1.193%, 1.148%, 1.230% |
| All shortest completions | 426, 420, 427 | 1.450%, 1.458%, 1.436% |
| Shortest, then fewest XORs | 429, 423, 426 | 1.421%, 1.472%, 1.450% |
| Same XOR target, local features only | 410, 407, 412 | 1.369%, 1.333%, 1.325% |

The 512 synthetic inputs belong to 108 parent seeds. Total original area was 3,613.078 µm². We mapped 1,925 distinct designs, spending 48.01 CPU seconds on mapping and checks. All 512 cases stay in the denominator. Relative to the frozen base, the three paired 95% percentile bootstrap intervals for the XOR target are [0.037, 0.500], [0.067, 0.550] and [0.053, 0.534] percentage points. Each resample draws whole parents together. These are exploratory contrasts on reused families without a multiple-comparison adjustment. They give evidence for richer labels. They do not separate the two exact supervision targets or establish a processor-level advantage.

## Reproducing the additional studies

After the prerequisites above, the following targets in [extension.sh](extension.sh) use the named directory as their checkpoint root. For inference with the published experts, first follow [the shard installation instructions](SPARSE.md). The setup for `share` additionally requires `highspy==1.11.0`. The primary comparisons retain the same circuit families, seeds, reference library and timing limits throughout.

| Study | Stages in order |
|---|---|
| Specialist counts and throughput | `sparse`, `sparse-test`, `switch-profile` |
| Coverage and independent remapping | `coverage-repeats`, `isolated-scale` |
| Alternative first moves | `exact-suffix` |
| Bounded search on live beam states | `gather-live`, `repair`, `map-repair`, `endgame` |
| Corrections across model sizes | `experts-cache`, `arbitrate`, `map-arbitrate` following `gather-live` |
| Shared subgraph prices | `share-data`, `share` |
| Carry generation and prediction | `carry-data`, `carry`, `map-carry` |
| Reversible coordinates | `basis-data`, `basis`, `map-basis` following `order` |

The stages can be long. A released checkpoint with `preview` in its name used a smaller training subset. The development diagnostics cannot authorize a rewrite. The exact certificates from the sharing study cover the specified acyclic price problem only. They give no lower bound on Liberty cell area.

## Does a successful decode need the experts?

The [cross-scale policy](relation/arbitrate.py) learns from problems encountered along a width-four search. The training inputs include the action distributions of a compact Transformer, the wider scratch Transformer and the conditional model, along with distances from a partial Boolean decoder to the required truth table. The target is the set of legal first steps leading to a shortest low-XOR-cost completion within the teacher's horizon. For a state with no such witness at depth two, the likelihood credits both a three-step completion and a longer one. This avoids assigning a false negative label to unresolved actions.

We [collected states](results/stage4/data/visit.json) from the frozen compact policy. We kept 41,072 training states after subsampling unresolved cases and upweighted the latter in the distance loss. A [correction network](results/stage4/training/arbiter-full-191.json) conditioned on the three distributions improves the chance of finishing a program. The causal control replaces the specialist distribution with the unchanged wide model's distribution while keeping the trained correction fixed.

Here is the [paired area experiment](results/stage4/transfer/isolated-early.json) on 512 synthetic windows from 108 parent seeds. The denominator is 3,613.078 µm² of isolated mapped logic. The score credits only a strict reduction for a fully checked solution with timing met on both implementations. All other windows retain their original area. The time column measures the program search on CPU before mapping. These are exploratory, repeatedly consulted transfer problems. They cannot establish generalization to new CPUs.

| Controller | Solved | Smaller and on time | Saved area | Search CPU seconds |
|---|---:|---:|---:|---:|
| Symbolic contraction | 114 | 16 | 0.493% | 2.06 |
| Unchanged wide | 389 | 35 | 1.185% | 26.65 |
| Conditional 1B | 385 | 35 | 1.156% | 70.09 |
| Compact | 422 | 41 | 1.200% | 15.56 |
| Compact with two-step search | 446 | 45 | 1.340% | 25.91 |
| Conditional 1B with up to three-step search | 424 | 38 | 1.325% | 94.00 |
| Learned combination, seed 191 | 450 | 42 | 1.414% | 101.08 |
| Same head with experts disabled | 453 | 44 | 1.524% | 52.11 |

The learned combination gained 0.074 percentage points over [compact two-step search](results/stage4/transfer/endgame-play.json), with a paired 95% parent bootstrap interval of −0.147 to +0.326 points. Disabling expert computation gained 0.110 points over the learned combination, with an interval of +0.007 to +0.237 points. The experts helped on two parents and hurt on six. We used 10,000 resamples with seed 416. Intervals are descriptive and unadjusted for multiple comparisons. The [2,093 distinct graphs](results/stage4/logs/mixed7.txt) took 51.07 CPU seconds to map and check, 94.99 CPU seconds including reconstruction and analysis. This comparison does not justify reinforcement learning or larger independent experts.

### Reconstruct the paired comparison

Start with the expanded 1,200-parent reconstruction described in this document. Set `d` to its `train` subdirectory (containing `relation1200.sqlite` and `charge1200.sqlite`) and `LIB` to the pinned technology file. Use a fresh output directory and retain the same database filenames. The following commands work from the project root with the sparse shards installed.

```sh
r=forge/relation
w=forge/weights
python3 "$r/visit.py" "$d/relation1200.sqlite" "$w/c-coverage-222.safetensors" "$d/visit.sqlite"
python3 "$r/visit_cache.py" "$d/visit.sqlite" "$w/wide-scratch-327.safetensors" "$d/repair.sqlite"
python3 "$r/ensemble_cache.py" "$d/repair.sqlite" "$d/ensemble.sqlite"
python3 "$r/train_arbiter.py" "$d/repair.sqlite" "$d/ensemble.sqlite" "$d/heads" --seeds 191 --methods full
python3 "$r/arbiter_play.py" "$d/relation1200.sqlite" "$d/heads" "$d/coupled" --seeds 191 --methods full
python3 "$r/endgame_play.py" "$d/relation1200.sqlite" "$d/heads" "$d/look" \
  --arm pure contract unchanged standard 10 --arm exact-three contract unchanged standard 13 \
  --arm compact-two c-coverage-222 unchanged standard 12 --arm compact-three c-coverage-222 unchanged standard 13 \
  --arm large switch-1b unchanged standard 10 --arm large-three switch-1b unchanged standard 13
python3 "$r/isolated.py" "$d/relation1200.sqlite" "$d/charge1200.sqlite" "$d/measured" \
  "$d/coupled" "$d/look" --compare compact sparse compact-two full-191-off
```

The commands include extra interventions on the same examples. The early report includes the first five completed policies from the combination study and six lookahead controls. Identical graphs are mapped once. Additional policies can change batch boundaries and total elapsed time.

## Does a search benefit from predicting the distance to a solution?

When many instructions can complete a circuit, two labels give different information. One indicates which instruction to choose. The other estimates the length of a solution from the present state. The [repair head](relation/repair.py) trains with partially observed lengths. If we exhaust a two-instruction search, the remaining solution could need three instructions or more. The likelihood then includes all unexcluded lengths. It never converts a censored observation into an exact target.

The [beam experiment](relation/forecast.py) uses the same predictions to compare incomplete programs. A state with estimated length distribution $p$ receives a score bonus of $1.2\log\sum_{j=0}^2 p_j\exp(-j)$ at the next beam selection. The three bins represent two, three and more instructions. The decoder carries forward the path log probability alone, so it never counts the same predicted future twice. Setting the multiplier to zero reproduced the original search, including each expansion count. Every method has the same beam width of four and the same ceiling of seven instructions.

| Training seed | Ordinary search | With length forecast | With budget penalty |
|---|---:|---:|---:|
| 337 | 435 / 146 | 442 / 150 | 445 / 151 |
| 531 | 429 / 150 | 435 / 151 | 436 / 151 |
| 760 | 416 / 143 | 426 / 151 | 425 / 149 |

Each entry is the count recovered and the count with a cheaper instruction sequence among the **same 512** [mixed-family tasks](results/stage4/transfer/forecast-mixed.json). Solving more tasks need not save more area. In seed 531, nominal cost savings actually fell from 6.081% to 6.068%. The [development controls](results/stage4/development/forecast-dev.json) include reversed priorities, action confidence and arity. We did not promote any of these variants to the primary program on the basis of these trials.

## Learning a change of coordinates

The [coordinate model](order/pivot.py) represents invertible changes to the input variables of a decision diagram. The [512-case transfer](results/stage4/transfer/pivot-play.json) evaluates the resulting circuit after restoring the original inputs. With the multi-step search, the learned models saved 2.054%, 2.146% and 2.125% of the total area relative to the ordered representation, compared with 2.014% for the strongest fixed strategy by this measure. Without fallback they saved 0.551%, 0.621% and 0.716%, behind the same fixed strategy at 0.961%. A different fixed strategy reached 1.122% without fallback. These small differences do not establish superiority. The experiment took 612.04 CPU seconds, including 213.16 seconds for measuring 2,239 distinct circuits.

## Rechecking a routed decoder

On a RISC-V **development** decoder, the [INT8 program](results/stage4/development/qdev7.json) emitted a 65.436 µm² mapped design with +1.477033 ns slack. Default ABC used 94.164 µm². The best of eight synthesis recipes by mapped area used 84.056 µm². A fixed program that replaces the learned decisions achieved 65.968 µm². The main floating-point program used 68.894 µm². This is a system result on one heavily studied example.

We sized one die from default synthesis and replayed placement, detailed routing, parasitic extraction, equivalence and timing. The new implementation used 99.750 µm² of routed cells at +1.386990 ns, saving 22.36% versus the [default](results/stage4/physical/decoder-int8-routed.json) at 128.478 µm² and 15.73% versus the [alternative reference](results/stage4/physical/decoder-int8-stronger.json) at 118.370 µm². All had zero reported routing violations. These estimates use the same 64 µm square die. No die shrink or silicon measurement is implied.

## Additional training stages

Use the same scratch directory as the original [extension recipe](extension.sh). The synthetic first-stage databases, published component weights and optional expert shards must be available. Run each stage separately to resume from a completed dependency. The `share` control with linear programming also needs the version of HiGHS listed in the choice experiments.

```sh
for stage in gather-live repair map-repair forecast-dev map-forecast \
  experts-cache arbitrate map-arbitrate movement-cache movement map-movement
do
  bash forge/extension.sh "$d" "$stage" || exit 1
done
for stage in basis-data basis map-basis broadcast-data broadcast map-broadcast \
  carry-data carry map-carry
do
  bash forge/extension.sh "$d" "$stage" || exit 1
done
bash forge/extension.sh "$d" exclusion-index
```

The [hidden-state experiment](relation/relay.py) records the change in each signed signal's representation when the conditional feed-forward path is enabled. The [cache](relation/latent_cache.py) stores the reference and its change with separate INT8 scales. An additional network propagates action evidence between both polarities and their neighbors. With the [same teacher](relation/train_relay.py), we compare a run retrained on shared features, removal of the compact predictions, removal of hidden changes and removal of the mismatch descriptors. Each remains subject to the final proof and implementation gate.

## Does recovering the relation improve the implementation?

We mapped 3,317 distinct graphs for the [repair comparison](results/stage4/transfer/repair-mapped.json) on 512 tasks with 108 parents. With fallback, the compact policy saved 1.200% of total reference area. With the completion head and compact policy it saved 1.487%. The paired 95% interval on the difference spans −0.023 to +0.622 percentage points. The three runs with expert features and the completion head saved 1.281%, 1.318% and 1.119%. Adding scale did not reliably help. The evaluation used 130.03 CPU seconds, including 82.19 for mapping.

The [length forecast](results/stage4/transfer/forecast-mapped.json) study took 85.62 CPU seconds including 38.68 for measuring 1,537 distinct graphs. Its three gains over ordinary search were +0.007, +0.007 and +0.103 percentage points of reference area. All three paired intervals include zero. These trials reuse the same tasks. The many secondary comparisons are exploratory.

We then extracted [128 joint relations](results/stage4/development/fragmentdev.json) from two development designs. Of 422 inspected, the synthetic signature filter excluded 251 and five more were duplicates. The sampler retained 64 per design. At width four the forecast model found a program in 123 cases versus 25 for the fixed decoder. Only two of the forecast model's solutions actually reduced mapped area. Pooling across the tested programs, 109 windows had alternative implementations with identical mapped gate records throughout. Even choosing the cheapest verified result separately in each window saved just 3.724 of 804.916 µm². Windows may overlap.

[Requiring functional changes](results/stage4/development/forceddev.json) in flexible windows covered 116 of 128 cases. With a joint dependency test and width four, the forecast model recovered 24 solutions including twelve on the constrained subset. Two saved area for a combined 0.099% reduction, compared with 0.198% for ordinary decoding. A practical bottleneck is finding a *different* network that survives remapping within the instruction budget. More successful program recovery alone gives weak evidence of progress on that problem.

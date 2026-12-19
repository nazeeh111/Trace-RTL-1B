# Learning to construct small Boolean networks

This is a standalone research candidate generator. It constructs an AND-inverter graph (AIG) directly from the function of a single combinational cut. Every construction is checked by exhaustive bit-parallel simulation. No design is automatically accepted. Do not replace project RTL using a local truth-table check alone.

## Model and experiment

Each step chooses a variable and an exact expansion. Available operations are Shannon multiplexing, positive and negative Davio decomposition, and cheaper forms when a cofactor is constant or the two cofactors are complements. Nodes are shared by structural hashing. Candidate scoring is learned from scratch. The original tree scorer estimates the logarithm of recursively optimal additive cost within this grammar. It ignores sharing. The second scorer predicts the relative AIG size of trying one gate and completing both children under a fixed total-influence heuristic. This target accounts for common subgraphs that a tree label charges twice.

The second scorer has 82 features, including paired cofactor statistics, shared support and common derivatives, centered over all sibling actions. Two hidden tanh layers have widths 48 and 24. The target is the logarithm of the candidate's structurally hashed AIG size divided by its siblings' mean size. All actions are available at inference. The network predicts the relative costs, then expands only the lowest-scoring option. A candidate construction can diverge from the label rollout because it uses learned decisions recursively. Cases with equal estimated cost use the grammar's stable order. There is no Monte Carlo search or post-hoc choice of seed.

The synthetic training roots are original, deterministic, random Boolean networks. The tree training cache contains six-input roots and smaller subproblems. The AIG rollout set uses 450 distinct roots at each width from five to eight. Width is measured after dropping any unused inputs. Training labels are generated locally. Fresh evaluation functions include clipping, distance, scaling, remainder, run length, voting and range logic. The original development set motivated the change in objective. It cannot serve as a second independent test. Functions with identical sorted absolute Walsh spectra are conservatively excluded across train and evaluation at equal full support. This filter can reject genuinely distinct functions. Sharing of small subfunctions across larger networks is expected and not filtered.

## Reproduction

Run from this directory with Python 3.12 and NumPy 2.5.5. All shipped weights are small research checkpoints.

```sh
export OPENBLAS_NUM_THREADS=1
python3 cuts.py 1600
python3 synthesis.py --train
python3 dag.py 450
python3 evaluate.py --train
# flow.py from this project's root must be on PYTHONPATH
PYTHONPATH=.. python3 mapped.py
python3 stats.py
python3 emit.py 3 0xe8 --method dag
```

The emit command prints a Verilog candidate for three-input majority. Truth-table bit i is the output for x=i. The caller owns whole-design proof, timing, interface and implementation checks. The mapped experiment also requires the pinned LIB path, LEF files, Yosys/ABC and OpenROAD from the project README. It checks each entire synthetic bank against its truth-table reference using a Yosys SAT miter before identical standard cell mapping. It reports pre-layout implementation estimates with a fixed 2 ns budget. Bank measurements are evidence about the grammar and target mismatch. They are not acceptance evidence for any third-party design.

Use external.py with a directory of normalized ASCII AIGER files from the separate real-circuit benchmark preparation. The script descends from each AND root, expanding the highest-index internal node until the cut has seven or eight leaves. It keeps full-support truth tables, removes training-spectrum matches and duplicate spectra globally, then caps each design and width at 25 unique samples. It reports the number of skipped items. Candidate verification treats all leaf assignments as independent. Original cut area includes every local AND, even one that might have fanout outside the cone. These counts cannot be added up to estimate a whole-chip area change.

The three fixed policies rank a residual by support alone, support weighted by total influence, or a structural heuristic using non-canalizing variables. A net and a heuristic get one greedy decomposition per residual and the same available actions. They can expand different numbers of states, which are reported. This is not a matched wall-clock benchmark. AIG counts, additive tree costs and remapped area are different objectives. Improvements over the weakest of these baselines would not establish a practical optimization advantage.

## Results and failure analysis

The first iteration used 1,600 six-input training roots and 14,573 exact dynamic-program labels. The 34 development roots gave an objective mismatch. Best fixed tree cost was 1,602 and the learned policy reached 1,452–1,465, close to the grammar's additive optimum of 1,405. Yet the best deterministic graph had 874 total AND nodes and the learned versions had 875–917. Optimizing a tree does not reward reusable subgraphs.

The follow-up used 33,384 rollout labels from 1,800 roots. We retrained the tree control after further spectrum filtering. On 70 new synthetic roots the strongest fixed rule (influence) used 2,601 AND nodes and the learned rollout scorer used 2,481, 2,435 and 2,437 in seeds 11, 23 and 37. These are reductions of 4.6–6.4% in summed local counts. The learned runs examined 12,004–12,324 candidate actions versus 12,407 for influence. The strongest tree policy used 2,628 nodes. A ridge control trained on the same paired features used 2,532 nodes. Shuffling target labels before ridge training resulted in 4,767–5,021. Reproduce these additional controls with python3 control.py. Architecture, training support distribution and target changed between iterations, so this is not a clean attribution to the target alone.

Summed mapped cell areas of the three multi-output banks were 957.866 square microns for direct truth-table synthesis, 932.862 for the strongest aggregate fixed rule, and 908.656, 900.144 and 911.050 for the three learned rollout policies. All 30 mappings passed SAT and the prescribed pre-layout setup check. The learned method lost at six inputs. Aggregates over three synthetic banks provide weak evidence. Each bank combines all test functions of one width and shares internal terms. These comparisons are not post-route results. To rerun independent EQY and exhaustive Icarus checks of the strongest aggregate fixed strategy and the rollout scorers, use PYTHONPATH=.. python3 recheck.py. There is no automatic acceptance.

The strongest limitation appeared on 178 local cuts from seven external RTL blocks. The influence policy used 2,210 nodes in aggregate, and the learned rollout method reduced this to 1,990–2,030. However, leaving the original cut graphs alone costs only 1,760 nodes. When each method can retain the original at zero penalty, fixed influence costs 1,656 nodes and the learned alternatives cost 1,654–1,656. This is at most a two-node advantage in an optimistic local comparison with no timing, interface or fanout accounting. The experiment establishes no practical reduction on real implementations. Future labels should value replacing the existing, fanout-aware cone and sharing with surviving nodes, rather than assuming every node in the cut can be removed.

## Files and resource scope

scores.json contains the first development experiment. fresh.json has the second per-function comparison. comparison.json summarizes results relative to influence. Its accepted_mean_gain field is a hypothetical positive-part proxy, not accepted RTL. control.json contains the linear fits. mapped.json records every measured bank and child CPU use. external.json contains source digests, cut indices, skip counts and per-cut results. External source files are excluded. Training data are reconstructed by the commands above. The seven ASCII AIGER inputs must match the SHA-256 values in external.json to reproduce the exact cut order. Training and evaluation used CPU only. No external model, pretrained weights or GPU job was used.

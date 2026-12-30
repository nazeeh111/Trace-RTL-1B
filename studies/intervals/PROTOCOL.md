# Shared carry intervals

We study whether a neural writer can change several carry outputs at once and exploit sharing that a sequence of cheap individual edits could miss. The inputs are programmable combinational datapaths. Every control valuation and every output bit is checked.

This is a synthetic development study. The price networks and the writer are small CPU models with separate weights from the billion-parameter model. Neither mapped instrument measures routed silicon.

## Data and budget

The [public synthetic generator](../microcode/banks.py) supplies the train rows of [banks52](../microcode/banks52.json.gz). Rows 3200 through 3455 supply observations. Every fifth parent from 3200 is reserved for internal model selection. This gives 204 fitting parents and 52 for model selection. All descendants of a parent stay together. The two comparisons use the same 128 fresh train parents, 3584 through 3711. Their results are paired, so they cannot be counted as 256 independent observations.

| Experiment | What can change | Primary comparison | Emitted RTL subset |
|---|---|---|---|
| Fixed cell | Anchored predecessor at each carry output, suffix split rule | Writer against Brent–Kung, Sklansky and ripple. Also compare the structural dynamic program and the same prices with mirror descent | Every eighth parent from 3584 |
| Grouped edits | Carry encoding, cell implementation and entire blocks of predecessors | Writer against a structural search with the same block vocabulary | Every fifteenth parent from 3584 |
| Complementary proposals | Which three programs to submit from the same cell and topology shortlist | Joint set model against independent scoring, the unary model, shuffled labels and the learned price rule | Same as grouped edits |
| Delayed credit | A committed first edit and a conditional continuation | [Separate 88-parent protocol](TRAJECTORIES.md) | Every nineteenth parent from 3712 |
| Mechanism | Two disjoint sets of changes to a Sklansky circuit | Complete shift against its own root and both partial switches | Same as grouped edits |

Each method seals an ordered list of at most three complete graphs before measurements begin. The seal is a SHA-256 digest of the canonical JSON record. An SQLite transaction persists the whole proposal before verification. Repeated graphs share a measurement only when their exact AIG digest matches. The grouped run can reuse results from the first run after checking the experiment identity, parent and anchor. RTL reuse also requires matching source and candidate bytes and a successful mapped equivalence proof.

The 180 CPU-second budget covers proposal generation including child processes. The code checks the stronger bound on all methods combined, including the measured startup and model loading after imports. Proof and implementation CPU are recorded separately. The cost of a shared calculation is charged to each dependent method when reporting its stand-alone proposal time.

## Measurement and scoring

1. Rebuild all submitted graphs from their programs. Compare every output to a common decision-diagram reference over all input bits.
2. Feed each distinct pre-mapping AIG through the [isolated mapping instrument](../../forge/order/map_cost.py). ABC checks equivalence, Yosys cross-checks total library area and OpenSTA reports the worst endpoint slack.
3. For the predetermined RTL subset, emit Verilog, check ABC equivalence against a verified ripple circuit, run the [Yosys and ABC implementation flow](../../forge/audit.py), measure setup slack and check the mapped design against the same reference. This instrument includes the full front end and is reported separately.

For a method and a cap of one or three, take the minimum area among that many verified proposals with nonnegative slack at 2 ns. The one-ticket result is the precommitted first choice. The three-ticket result additionally benefits from verification of the submitted set.

With reference area B and candidate area A, the gain with abstention is 100 max(0, 1 − A/B). Signed gain is 100 (1 − A/B). Both contribute zero if either side lacks a verified feasible implementation. All parents remain in the denominator. Recoveries, new misses, ties, wins and losses are separate. The area-delay product diagnostic minimizes area times (2 ns minus slack) over successful mappings, including those missing timing.

Arrays headed by a percentage or percentage-point field give the mean followed by two endpoints of a 95% paired bootstrap interval. The resampling unit is a parent, with 4,096 resamples and a fixed seed. Intervals are descriptive and unadjusted for multiple comparisons. A difference between the writer and a control uses their per-parent gains over the same reference. A positive differential favors the writer.

## Fixed-cell method

A carry state at position j chooses a predecessor i less than j. It composes that state with the transfer function of bits i+1 through j. All unanchored suffixes use a common split rule. Identical intervals can serve many outputs.

For independent choices at different outputs, let q(r,j) be the total probability that output j demands resource r. The probability of paying for r is exactly 1 − ∏ⱼ(1 − q(r,j)). Charging each consumer separately is an ablation.

The delay surface propagates exponential path mass at inverse temperature 19 per ns. The timing term is the logarithm of the expected path mass divided by 19. Together with area, this gives a scalar objective for every nonnegative timing price. Both area and the path mass are affine in any single decision distribution with the others fixed. Taking a logarithm makes the scalar objective concave in that distribution. Replacing it by a vertex minimizing its tangent cannot increase the objective.

The neural writer receives local costs, exact first derivatives and messages between predecessor choices for five refinement steps. It first trains in synthetic price environments and then continues on the learned cost surface of the fitting donors. No sampled rewards or teacher action labels are needed. [The training program](practice.py) saves the best internal surrogate objective. The signed writer, its signed random initialization, mirror descent, a neutral proposal and several price controls then receive the same rounding rule. Each method can issue two active topologies plus ripple. The classical reference orders Brent–Kung first, Sklansky second and ripple third.

The [native implementation](condition.cpp) uses a forward and reverse triangular sweep for timing and leave-one-output-out products for the union. Prefix and suffix products avoid division by zero on definite demands. It checks every step and cross-checks both endpoints against the tensor implementation. [The test](condition.py) also compares the intervening scores and final vertices, including exact one-hot demands.

## Grouped method

The second grammar admits three equivalent two-wire encodings of carry behavior. The cell compiler tries zero or one predecessor gate in the inverse program and retains up to two different ripple realizations per encoding. All methods use this same cell menu. The learned prices see the ripple taps, pre-mapping cuts grouped by fanout, polarity and pin skew, and candidate interval geometry. They receive no parent name, opcode identity, measured mapping, choice order or technology report at inference.

Group the output indices into [1,2), [2,4), [4,8) and subsequent powers of two, clipping the last group. An action assigns **all** predecessors in a block. The vocabulary includes every shift of the common Sklansky starting point, local reductions and sparse skips. Ripple, Sklansky and Brent–Kung are recovered as complete programs. A block has a single incoming carry and a disjoint unanchored resource inventory.

Let z be the exponential mass of the incoming carry. For each cell and block action, compute five numbers.

| Quantity | Meaning |
|---|---|
| q | Area for this action, with each shared interval paid for once |
| a, b | The outgoing carry has mass a z + b |
| c, d | The block contributes c z + d to the sum over observable outputs |

Independent block choices allow the five coefficients to be averaged before composition. This holds even when all decisions inside a block are correlated. [The implementation](block_math.py) compares this factorization with direct circuit evaluation and explicit sums over complete programs.

For each block action, sum the writer's log probabilities of its edges, divide by the square root of the block size and normalize over the legal actions. Condition a whole block at a time. Prefix and suffix sweeps evaluate every conditional vertex exactly. As with one-edge rounding, the best vertex cannot increase the modeled objective. A full scan of every legal program records the remaining optimization gap at each timing price. This checks optimization of the surrogate. Only the mapping panels can show an area gain on hardware.

The structural control renders single-block changes to the real ripple AIG. It uses their gate and depth changes to shortlist from the same product of choices, includes all conventional templates and rerenders the shortlist before ranking it. The exact learned scan, the same scan with a fixed cell, the templates-only scan and the no-learning prices separate the effects of search, grammar and learning.

## Complementary proposals

Each cell contributes ripple, Sklansky and one shifted program during set training. At inference the third option is an active rounded writer program, falling back to Brent–Kung if the writer returns only the two fixed choices. All set controls receive the same shortlist. This changes the distribution of the third option between training and inference.

With m programs, there are m(m−1)(m−2)/2 ways to choose a first program and two unordered companions. For 18 programs the total is 2,448. [The policy](portfolio.py) evaluates the exact expectation over those possibilities. Its training objective weights first-choice cost by 0.4 and best-of-three cost by 0.6, with entropy regularization and an auxiliary first-choice term. A late or failed program receives a training cost equal to the largest mapped area in the set plus one quarter of its median. The hardware reports use only the fixed timing criterion. The deployed policy fixes its most likely first program and then chooses the most likely pair conditioned on that first program.

Two additional [empirical controls](portfolio_mean.py) optimize the same first and best-three mixture exhaustively over fixed choice positions using only the fitting parents. One order is shared by all widths. The other is fixed separately for each width. They measure how much a policy can gain simply by learning a good default.

## Interpreting the non-monotone experiment

A shift changes the common starting point of several suffixes. Partition the edited outputs into two sets to maximize the smaller structural inventory after either partial change. Compute this partition without mapper feedback. The complete shift releases the old intervals. It can be cheaper even when each partial switch is costly.

The [subset dynamic program](switch_barrier.py) asks a stronger structural question. Fix both endpoints and let each affected output move directly from its original predecessor to its final one exactly once. For each subset S of outputs already changed, compute its distinct interval count f(S). The minimum number of uphill steps to reach S is the minimum over j in S of the preceding optimum at S without j, plus one when f(S) exceeds that predecessor's cost. Analogous recurrences give minimum cumulative uphill cost and minimum maximum step. The first two minima add across blocks because the resource sets are disjoint. Interleaving changes in other blocks cannot alter the cost difference of a single-output change.

For widths of at least 16, the synchronized proposals require at least one unavoidable structural increase in this path family. A 12-bit example can have a monotone order. The certificate does not cover paths through unrelated third predecessors or guarantee a mapped-area increase. A measured reversal separately requires all four circuits to meet 2 ns and the strict area inequalities final < root < both individual partials. The robust diagnostic requires a margin greater than 1% in each comparison.

The assigned encoding is chosen by the same deterministic rule as in the first contest. The three encodings are also summarized separately. There is no comparison that pools their nine tickets. Gains relative to a Sklansky root can overstate the practical value when another conventional circuit is better. The report therefore also counts reversals beating the best feasible conventional implementation on the assigned cell.

## Reproduction

Use the [pinned environment](../../forge/README.md) with the Nangate45 Liberty file in `LIB`, companion technology and macro LEFs, Yosys, ABC, OpenSTA, OpenROAD, Python, NumPy, CPU PyTorch and SafeTensors. Start at the repository root in a clean checkout. Use a trusted persistent work directory.

```bash
bash studies/intervals/reproduce.sh /path/to/work
```

To run stages separately, pass one of the following as a second argument, in order.

```text
build
checks
fixed-data
fixed-fit
fixed-trial
block-data
block-fit
block-trial
journey-data
journey-fit
journey-trial
reports
journey-reports
```

All stages use one CPU thread. Independent stages may be run in parallel. The collection and trial stages checkpoint by parent. Fitting resumes at the most recent complete epoch. A rerun in the same directory checks source and data identities. The fixed training archive uses the existing synthetic bank, whose contents can be regenerated by running `studies/invent/workloads.py` followed by `studies/microcode/banks.py`.

Reports are written under `carry69/report` in the work directory. Each compressed receipt contains the sealed offers, graph digests and measured outcomes. Timing and CPU measurements may vary between runs. Exact proposal receipts are the primary reproducibility check.

The compact bundle is written to `carry69/release`. It includes CPU inference tensors, the random writer initialization needed by the control, the paired score tables and the compressed receipts. Run the integrity and score check with NumPy alone, or add `--proof` in the pinned environment to rebuild the graphs, verify the BDD outputs and reproduce the emitted Verilog digests.

```bash
python3 studies/intervals/audit_results.py /path/to/work/carry69/release
python3 studies/intervals/audit_results.py /path/to/work/carry69/release --proof
```

Pass `--replay 128 --native /path/to/work/carry69/condition.so` to replay every neural and classical proposal from the inference weights. The compact audit does not invoke synthesis or timing analysis. Repeating either trial in a new output directory regenerates those measurements.


To refit from the portable labels without paying for implementation again, reconstruct each training input from the public bank and check the panel digest recorded by the trained model. The optional proof flag also repeats the full BDD checks.

```bash
python3 studies/intervals/training_labels.py /path/to/work/carry69/release /path/to/new --proof
bash studies/intervals/reproduce.sh /path/to/new fixed-fit
bash studies/intervals/reproduce.sh /path/to/new block-fit
```

The [two-decision study](TRAJECTORIES.md) has its own compact bundle and audit program.

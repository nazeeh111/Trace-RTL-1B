# Learning where to rebuild a control circuit

A small neural network chooses one gate to change in a partially built
controller. A fixed synthesis procedure rebuilds the rest, checks every
visible output and keeps the alternative only if it uses fewer AND
nodes. Can a learned choice make better use of that one extra attempt
than a hand rule with the same budget?

## Main result

On **192 controllers from eight held-out synthetic generators**, the
selected writer saved **25.679%** of mapped area versus **25.131%** for
the matched impact rule. Each could submit up to three proposals and
keep the original circuit if every proposal was worse. The paired
advantage was **0.548 percentage points**. The learned writer produced
a smaller selected circuit on 48 controllers, a larger one on 21 and
the same area on 123.

Seven of eight families favored the learned rule. The descriptive 95%
family bootstrap interval was **+0.205 to +0.914 points**. The prespecified
two-sided sign-flip test gave **p = 0.0234** under family-level symmetry.
Eight families give a limited picture of generalization. A second
training seed gained 0.456 points over the same rule. With a single
submission the primary difference was +0.355 points, with an interval
spanning zero.

The result concerns where to spend eight speculative branches.
A 24-walk search without speculation saved 25.688%, about even with the
selected model. Training on analytical costs gave 25.800%. This
experiment gives no clear evidence of an advantage over wider search or
a need for measured-area labels.

**A limit on transfer.** No complete test table matches any fitting or
development parent under signed pin and output relabeling. Individual
outputs often recur. The [exact overlap audit](results/sensitivity.json)
found a fitting match for 459 of 1,179 test outputs. Among 157 parents
with at least one such match, the three-slot difference was +0.688
points. On the other 35 it was −0.077 points. Excluding overlaps with
development as well left 33 cases and a difference of −0.082 points.
The subsets have different generator mixes and the smaller groups
cannot isolate the effect of reuse. The result gives no evidence of an
advantage when every individual output is new.

The initial circuit for each controller is a fixed-order Shannon lookup.
We call each such controller a parent. Improving on
that source measures the entire search procedure. Only the matched
comparison isolates the value of the learned nomination rule.
[All 20 methods and family-level comparisons](COMPARISONS.md) include
the alternatives that worked better on particular measures.

## Try it

Use the [repository setup](../../forge/README.md) with the Nangate45
library in `LIB` and run from the checkout root.

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
r=studies/choicecontrol
scratch=$(mktemp -d)
make -C forge phase/cover.so
python3 "$r/synthesize.py" "$r/example.json" "$scratch/control"
cat "$scratch/control/result.v"
```

The [example](example.json) is a five-input arbiter with a direction
control, an enable and three request bits. The script chooses between a
fixed source and at most three candidates using equivalence, mapped area
and setup slack. It checks the exported Verilog with a Yosys SAT miter.

On this example, slot two reduced mapped area from 13.034 to 11.438
Liberty units with +1.684 ns setup slack. The exported Verilog passed
the miter. The impact control proposed the same three graphs in the
same order, so this example demonstrates the interface and verifier.
Use the paired study above to judge the contribution of learning.

* [Proposal interface](INFERENCE.md) for an in-memory graph, truth columns or AIGER
* [Data guide](DATA.md) for deterministic inputs, schemas, licenses and labels
* [Reproduction](REPLAY.md) for offline checks, training and full EDA replay
* [Method](METHOD.md) for the correctness argument and its assumptions

## Where the learned model acts

1. Start eight ordinary synthesis walks with fixed pricing styles and
   randomness. At each decision retain the cheapest nearby alternatives.
2. The network ranks deviations across a walk before any rival suffix
   exists. A deviation can change the gate, its operands and the internal
   functions required by subsequent consumers.
3. Preserve the original prefix, force one selected action and resume
   the same hand rule. Keep the changed graph only if its AND count
   decreases. Deduplicate survivors by their serialized AIGs.
4. A common analytical cut cover ranks the remaining graphs. Offer up
   to three in that order before any measured cost is available.

An unresolved wire temporarily supplies its intended truth table.
Forcing it low and high identifies all externally visible error rows.
A replacement can differ from its provisional truth only on other rows.
The writer recomputes observability after every change. The
[three-input counterexample](METHOD.md) shows two individually safe
deletions that together break exactly one input row.

The [selected model](results/models/query-blind-gated-6007/price.npz)
uses 2,728 stored parameters in two ReLU hidden layers and a four-output
head. It predicts both the probability and the magnitude of improvement
and regression after the size check. Its scaler masks 30 of 98 feature
coordinates, retaining 68 structural and price inputs. Exact error masks
still constrain the legal choices. The weights are independent of the
larger language-model experiments in this repository.

## How the primary policy was selected

The [synthetic corpus](domain.py) has 960 fitting parents from ten
generators, 60 development parents from three more and 192 transfer
parents from eight further generators. All generators were assigned
before drawing variants. The duplicate filter removes repeated complete
specifications up to signed pin and output permutations. Simpler
functions can recur. The 192 transfer parents range from five to seven
inputs and three to nine outputs, for 14,592 input rows in total.

An initial model learned from aggregate cost assigned to whole programs.
An apparent development improvement on the first 12 cases disappeared
on the full 60. We retained that approach as `aggregate`. The next
experiment measured one changed decision followed by a common
continuation rule. The [paired ledger](results/interventions.json.gz)
has 2,880 states, 5,725 deviations and 6,030 distinct mapped AIGs.
All passed ABC equivalence and setup.

In [fitting-family diagnostics](VALIDATION.md) the direct neural model
got 55.16% of nonzero area directions right versus 55.96% for the hand
fee. A different model nominated which branch to try. With one question
from a restricted menu, the ungated version saved 0.415 area units per
parent against 0.328 for the impact rule and 0.266 with shuffled labels.
The eventual masked, gated winner of development saved only 0.294 in
that same diagnostic. These tests informed design and used overlapping
training sets across folds.

The [development election](election.py) ranked five candidates by
equal-parent mean percentage saved with up to three submissions,
breaking ties by first-submission saving and then reverse label order.
It included the first 12 cases used in pilots. All five variants ran
eight walks with one speculative branch per walk.

| Development arm | Model or rule | First | Up to three |
|---|---|---:|---:|
| `blind_gate` | Gated query, masked error inputs | 25.777% | 28.665% |
| `paired` | Direct paired difference | 26.095% | 28.455% |
| `gated` | Gated query, all inputs | 25.350% | 28.450% |
| `mixed` | Direct difference, mixed admission cost | 26.095% | 28.322% |
| `learned` | Ungated query, all inputs | 25.830% | 28.217% |
| `hand` | Fixed impact reference | 25.784% | 27.920% |
| `wide` | Fixed impact with 16 walks | 26.277% | 28.235% |

The [development archive](results/development/summary.json) covers nine
arms, 1,620 submissions and 540 distinct maps with no failures. The
winning `blind_gate` became `learned` in the sealed comparison. The
original development arm called `learned` became `policy`. The
[transfer lock](results/lock.json) fixes the elected weights, controls,
code, corpus, technology digests, budget and primary comparison.

## Controls in the transfer study

| Label | Difference from the primary writer |
|---|---|
| `hand` | Fixed nomination by the scale of the task minus one tenth of the hand fee gap |
| `nearest`, `joint` | Nominate by closest hand fee or by a joint bypass discount |
| `wide` | Impact rule with 16 walks |
| `replicate` | Same training rule with seed 9239 in place of 6007 |
| `permuted`, `proxy` | Refit on locally shuffled area or analytical cover labels |
| `scramble` | Shuffle the learned priorities within each walk |
| `feedback` | Restore the masked error inputs during fitting and inference |
| `static`, `static_hand` | Disable restricted corrections and links for the learned or impact rule |
| `policy`, `paired` | Ungated query model or direct paired price adjustment |
| `ordinary`, `search` | Hand synthesis without speculative branches, 8 or 24 walks |
| `fixed` | Ordinary eight walks with restricted repairs disabled |
| `orders`, `catalog` | K-best pin orders or the earlier shared choice graph |
| `aggregate` | Price each gate and its continuation from whole-program training |

[Interventions](INTERVENTIONS.md) specifies the paired teacher and
[planning](PLANNING.md) specifies the priorities, admission rule and
neural objective. The 20 arms share the cap of 180 CPU seconds per parent
and three ordered submissions. They can use different fractions of the
cap. We charge full startup and child CPU separately to every arm.
Independent verification is accounted for separately.

## What the measurements establish

The [transfer receipts](results/receipts.json.gz) contain **11,452
submissions** across the 20 arms. Identical AIGs for the same parent
share a verification record. Including the sources there were **4,392
implementation measurements**, with no logged proposal failures, proof
errors, timing misses or mapping failures. The minimum setup slack
was +1.342 ns.

The selected writer submitted 572 distinct within-parent candidates and
improved on 182 of 192 sources. Its actual search took 106.0 CPU seconds
in total versus 95.3 for `hand`, 139.4 for `search` and 183.4 for
`wide`. With repeated setup charges, the selected writer averaged 4.48
seconds per parent and reached 9.52 seconds at most. All arms together
used 2,180.4 CPU seconds measured inside the parent experiments,
including 30.5 seconds for proposal proof and 289.3 for mapping. This
total excludes startup and does not include exploratory runs.

At one or three slots, select the smallest verified area including the
source. A bad or missing proposal occupies its place. An unusable source
contributes zero. Signed scores retain area regressions before fallback.
A first-slot score evaluates ranking after a full search.

Every proposal is checked on all inputs. [ABC maps each AIG and checks
equivalence](../../forge/order/map_cost.py), Yosys cross-checks summed
cell area and OpenSTA verifies every output against a 2 ns virtual
clock. These are pre-layout estimates under one cell library. They
provide no evidence about routed timing, hold, power or processors.

At three submissions, scrambling the same network's priorities reduced
savings by 0.482 points. Shuffling the training labels within each
decision reduced them by 0.346 points. The full feature set improved
first-slot performance by 0.080 points and gave up 0.135 points at three
slots compared with the masked fit. Doubling the impact search to 16
walks narrowed the difference to +0.117 points, with a 95% family
interval of −0.213 to +0.486. All secondary comparisons are exploratory.
No correction for multiple testing was applied.

## Which switches mattered?

The [activation check](results/learned-activations.json) recomputed the
model’s selected priority on 571 of the 572 submitted walks. One offered no
alternative. The learned and hand rules disagreed on 418 nominations.
Of those, 136 passed the common check for fewer AND nodes. The
[walk audit](trajectory_audit.py) can also reconstruct discarded branches
and trace a winning circuit back to an initial walk or changed suffix.

An [exploratory two-by-two comparison](results/observability.json) switched
off all restricted repairs and links for both methods. The three-slot
learned difference fell from +0.548 to +0.079 points. The estimated
interaction was +0.469 points and stayed positive after omitting any one
family. At one slot the interaction was −0.103 points. Altering the menu
of legal choices can affect every subsequent search step.

Of the 572 submitted primary graphs, 204 used an admitted change. In
[111 instances](results/branches.json) a second submission also exposed
the matching factual prefix and both branches had measurements. The
changed graph saved area in 64, lost in 33 and tied in 14. Both branches
had to survive nomination and ranking for this comparison. These counts
cannot estimate the effect on all potential interventions.

The [wire audit](results/diagnostics.json) compares hidden AND outputs
as truth tables up to complement. It considers the source, the ten
fixed methods’ submissions and recorded internal attempts where available.
Of 182 selected improvements, 22 contained a function absent from
those controls. Thirteen beat their smallest submitted area. Seven did
both. These are comparisons against a finite search. Only two submitted
primary switches directly changed an intermediate truth to a value
different from both the factual and provisional values. Other new
internal functions can arise later in the rebuilt suffix.

For a [worked change](REPLAY.md), the replication model's second
submission on `buckets-6` had area 38.836 versus 44.688 for the
source and 40.166 for the best submission across the ten fixed methods.
It contained eight additional internal truth functions by that audit.
We selected this case to illustrate the mechanism after inspecting the
outcomes. It was the only replication example with this combination of
a direct hidden change, a new internal function and an improvement over
the fixed union. The primary model had none satisfying all three.

## Reproducibility

The [offline checker](portable.py) replayed all 11,452 transfer and
1,620 development submissions. The [test suites](REPLAY.md) include
18 synthesis invariants, 12 writer and audit checks and eight
[signed-permutation checks](OVERLAP.md). Refit the selected model with
`refit.py` to compare the exported bytes and training losses with the
release. The fitting ledger, diagnostic folds, model histories and
individual measurements are all available for independent replay.

The selected model uses seed 6007. Its weight digest is
`cf93389b616fade9bfc7219a516fc29a3e6713d63e16587e23c1dfa74bd248ae`.
The [training record](results/training.json) includes 511.1 CPU seconds
for constructing the paired dataset, 378.1 for its implementation
measurements and 3.16 for fitting the selected model. This excludes
model selection, preliminary experiments and family diagnostics.

Use `python3 -S studies/choicecontrol/portable.py studies/choicecontrol/results`
for the assignment checks and result aggregation without third-party
packages. The [full procedure](REPLAY.md) separates those checks from
refitting, model inference and independent physical measurements.

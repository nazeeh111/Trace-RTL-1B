# Fixed and grouped carry results

The grouped actor and mirror descent submitted **the same ordered
graphs for all 128 synthetic development parents**. Removing the
learned updates while keeping the prices and rounding rule preserved
the full measured outcome. Changes to pricing and cell selection
had more influence over the submitted circuits in this experiment.

The [fixed](release/fixed/results.json) and
[grouped](release/grouped/results.json) trials use the same parents.
Their results are paired. Models were trained and selected on a
separate 256 synthetic parents. The [protocol](PROTOCOL.md) defines
the proposal limits, Boolean checks, mapping instruments, 2 ns
timing target and scores. These are separate CPU models. The reported
measurements cover complete combinational datapaths.

## What the writer changed

The table gives means and descriptive 95% paired bootstrap intervals
in percent. Feasible gain permits abstaining on area regressions.
Signed change keeps those losses. An area comparison contributes zero
if either arm lacks an on-time graph. The denominators always include
all 128 parents. Timing success is counted separately.

| Comparison | Cap | Feasible gain | Signed change | On time, writer / reference |
|---|---:|---:|---:|---:|
| Fixed cell versus conventional | 1 | 2.365 [1.669, 3.074] | +0.249 [−0.805, 1.321] | 117 / 122 |
| Fixed cell versus conventional | 3 | 0.747 [0.385, 1.145] | +0.624 [0.232, 1.048] | 118 / 124 |
| Grouped edits versus structural | 1 | 0.914 [0.584, 1.306] | −0.243 [−0.853, 0.381] | 107 / 101 |
| Grouped edits versus structural | 3 | 0.866 [0.573, 1.214] | −0.143 [−0.669, 0.391] | 122 / 117 |

The first choice is precommitted. At cap three, each arm takes its
smallest on-time submission. The conventional reference uses Brent–Kung
first, followed by Sklansky and ripple in the same assigned cell. The
structural reference considers the same block vocabulary and cells as
the grouped actor. It scores a shortlist using actual pre-mapping AIG
sizes and depths. Each method may submit at most three graphs,
regardless of how many it prices internally.

### Fixed cell

At cap three the fixed actor had 24 direct wins, seven losses and
85 ties against the conventional reference. It added eight timing
misses and recovered two. The area-delay product comparison, including
late graphs, favored the conventional method by 5.724%
[2.764, 8.926]. The fixed actor's area savings therefore came with
a timing tradeoff.

The best-three feasible gain differences in percentage points were
+0.115 [−0.005, 0.277] against mirror descent with the same prices,
−0.066 [−0.249, 0.129] against the actor's random initialization,
and +0.234 [−0.053, 0.578] against the structural dynamic program.
Against shuffled price training the difference was +0.399 [0.118,
0.727]. The cold and mirror controls leave the value of training the
actor itself unresolved.

### Grouped edits

Depending on width, the exhaustive price scan covered 588 to 20,160
cell and predecessor combinations. The grouped actor reached the
surrogate optimum within 1e−7 on 8,284 of 8,448 trials over cells and
timing prices. Mirror descent did so on 8,253. Neither recorded an
increase above 1e−7 during rounding. These internal differences
disappeared at submission. All ordered actor and mirror lists matched.
Even the neutral proposal matched all 128 first choices and 127 of
the 128 ordered lists.

The actor's first choice had 34 wins, 35 losses, 26 ties, six new
misses and twelve recoveries against the structural reference. At cap
three those counts were 41, 39, 34, three and eight. Relative to that
same reference, restricting the learned search to conventional templates
gave 1.178% feasible gain at cap three. The actor's gain difference was
−0.312 points [−0.591, −0.068]. Pricing repeated consumer demands
separately gave 1.149%, for a difference of −0.283 [−0.574, −0.023].
No advantage for the larger grammar or the joint-price rule follows
from the actor's gains against the structural reference.

The [first-choice decomposition](attribution.py) compares the actor
and structural reference. Their first graphs were identical on 30
parents. Only the predecessor topology changed on 22, the cell body
changed within one encoding on 13 and the encoding changed on 63.
The last group accounted for 0.843 of the 0.914 points of positive
gain, but its signed contribution was −0.079 points. The grouping
depends on the choices themselves. The [fixed ripple study](ENCODING.md)
uses a separate intervention to isolate encoding selection.

## Synchronized changes

The assigned-cell intervention compares a Sklansky root with two
complementary partial changes and their union. A strict reversal
requires the full move to save area and both partials to increase area,
with all four graphs on time. The robust count requires margins over 1%.

| Method | Strict reversals | Robust reversals | Strict and beats all assigned conventional graphs | Mean gain over its Sklansky root |
|---|---:|---:|---:|---:|
| Learned prices | 49 | 40 | 8 | 2.421% |
| Canonical shift | 61 | 52 | 10 | 1.982% |
| Structural choice | 49 | 41 | 9 | 2.425% |

The complete switch chosen by learned prices had 122 fully on-time
quartets. Its mean gain exceeded the canonical switch by 0.439 points
[0.201, 0.684] and differed from the structural choice by −0.004
[−0.009, 0.000]. The learned choice yielded an average signed saving
of 2.119% over its own root. A large reduction from that particular
root can leave other conventional circuits ahead.

The interval-count certificate requires an increase along every
one-change-per-output ordering on 115 parents, including 47 of the
49 strict reversals. It concerns structural cost. Measuring just two
partial choices cannot show that every order would increase mapped
area. The [fitting-only census plan](BARRIER_PLAN.md) covers every
intermediate state on a specific seven-output example family.
On the nine-parent RTL subset the learned switch showed zero strict
reversals. The two measurement flows can disagree.

## Measurement and replay

All 2,771 direct fixed-cell and 5,136 direct grouped graph checks
completed. They recorded 221 and 551 timing misses. The independent
emitted-Verilog subsets comprised 350 graphs on 16 fixed parents
and 337 graphs on nine grouped parents, with 49 and 34 timing misses.
There were zero implementation failures. The grouped run reused 429
direct and six emitted measurements with identical graph digests.
These counts describe checked graphs per study and include that
overlap. Maximum cold proposal time for all methods together after
imports was 13.236 CPU seconds for fixed and 20.289 for grouped,
against the 180 second budget. Proof and implementation are separate.

The [paired comparisons](paired.json) include changes between
instruments on exactly the same parents. The nine grouped RTL parents
gave +1.756% signed change [0.163, 4.155] at cap three relative to
structural search. The actor met timing eight times and structural
search nine times. This small subset gives little precision about
transfer to other datapaths. All intervals are unadjusted for
multiple comparisons.

Use the [protocol](PROTOCOL.md) for data collection, full inference
replay and refitting. The following checks run from the repository
root with Python and NumPy.

```bash
d=studies/intervals
python3 "$d/verify_bundles.py"
python3 "$d/audit_results.py" "$d/release"
python3 "$d/paired_controls.py" "$d" --check "$d/paired.json"
python3 "$d/cross_results.py" grouped "$d/crosses" "$d/release/grouped"
python3 "$d/whole_area.py" grouped "$d/crosses" "$d/release/grouped"
```

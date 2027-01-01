# Generating predecessors across carry blocks

The [grouped constructor](PROTOCOL.md) searches products of short lists of legal predecessor vectors. This follow-up asks whether an actor can write a useful vector outside that product. Every output $j$ from 1 through $n$ can use **any** predecessor $0,\ldots,j-1$. This gives $n!$ legal vectors per cell. A 32-bit word has 31 such outputs. The search visits a small subset and offers up to three graphs per method.

The [trial plan](REWIRE_PLAN.md) fixes the methods, disjoint synthetic parents, implementation budget and primary contrasts. The [frozen grouped parameters](allow-grouped.json) stay fixed. The 256 parents used for training and checkpoint selection come from positions 3200 through 3455 of the public synthetic train split. The 96 follow-up parents come from positions 3488 through 3583. The two fitting examples used to check agreement with the registered grouped constructor are 3201 and 3203. No processor test or external feedback enters the search.

## Results on 96 development parents

The generator submitted **222 of 288** tickets outside the grouped catalog. All 222 crossed at least one block boundary. In nine cases every area-minimizing feasible proposal was outside the catalog and beat the best feasible grouped actor submission. Three of those nine had a feasible grouped submission in the same cell. The grouped actor won sixteen direct comparisons, with 68 ties, two new misses for the unrestricted generator and one recovery. Generating different topologies did not establish an overall advantage.

Each column below uses the same cap on the conventional reference. The one-ticket reference is Brent–Kung. The three-ticket reference takes the best on-time graph among Brent–Kung, Sklansky and ripple in the assigned cell. The two columns therefore answer different questions.

| Method | Gain, one ticket | Gain, best of three | Signed change, best of three | On time, best of three |
|---|---:|---:|---:|---:|
| Generated | 5.447% | 4.184% | +3.709% | 94 |
| Mirror, same learned prices | 5.350% | 4.304% | +3.803% | 94 |
| Analytic, hand prices | 5.960% | 4.730% | +3.837% | 96 |
| Blocked actor | 5.214% | 4.388% | +4.039% | 95 |
| Grouped price grid | 5.242% | 4.600% | +4.239% | 95 |
| Only single-output improvements | 5.331% | 4.208% | +3.734% | 94 |
| Rounded actor without local improvement | 5.325% | 4.287% | +3.813% | 94 |
| Three ripple encodings | 4.727% | 4.449% | +4.440% | 96 |

The [paired tables](rewire/results.json) show the following differences in best-of-three gain with abstention. Positive values favor the generated method. The descriptive 95% intervals use 4,096 paired resamples and have no adjustment for multiple comparisons.

* Against mirror descent with the same learned prices, the difference was **−0.121 points [−0.278, 0.000]**. The first graph was identical on 86 parents and all three ordered graphs matched on 55. Where both methods had on-time submissions, the generated method won once, lost three times and tied 90 times.
* Against the grouped actor, the difference was **−0.204 points [−0.524, 0.112]**. Both methods used the same actor and joint prices. At one ticket the difference was +0.233 [−0.325, 0.864].
* Against unrestricted mirror descent with hand prices, the difference was **−0.547 points [−1.137, −0.010]**. The difference in signed area change was −0.128 [−0.842, 0.571]. The [selector intervention](CROSSOVER.md) separates the effects of the proposed shortlist and its final ranking.

The novel-only controls had no fallbacks. Their one-ticket gain difference was −0.005 points [−0.092, 0.061] for actor versus mirror. The nominal search space is large, but the generated submissions used only 2, 3, 2 and 27 distinct predecessor vectors at widths 12, 16, 24 and 32. Changing the encoding or cell without changing predecessors does not add a distinct vector.

The actor's search accepted 2,607 local changes, including 1,606 joint changes. On 949 joint changes every constituent was more expensive in isolation under the current model. Those modeled gains did not carry over reliably. Relative to stopping immediately after rounding, the final best-three proposals had zero direct area wins, three losses and 91 ties on commonly feasible parents. The two remaining parents lacked an on-time implementation in both arms.

All 1,330 direct AIG measurements completed and 178 missed 2 ns. The separate emitted-Verilog subset comprised two parents and 31 graphs. All 31 passed pre- and post-mapping equivalence checks, with four timing misses. The generated best-three gain on these two parents was 1.133%, with signed change −1.276%. This subset is too small to establish a reproducible implementation-flow effect. The original cold proposal pass over all methods took at most 10.349 CPU seconds per parent after imports. Proof, synthesis and timing were charged separately.

## The search

1. Construct the same cells and carry encodings as the grouped search. The learned price model reads only the pre-mapping cell observations. It estimates a fixed cost, a cost for each output choice, a price for each distinct shared interval and timing terms.
2. At each of eleven timing prices, the frozen actor performs five updates to a probability distribution over predecessors. The strongest matched control uses five mirror descent updates on the same learned prices. Both have access to every legal predecessor.
3. [Conditional expectation rounding](condition.cpp) fixes one output at a time using exact derivatives of the estimated union area and exponential path sum. The rounded assignment need not respect the old block boundaries.
4. Apply up to four [local search steps](rewire.cpp). Price every single predecessor replacement, every reroute of an existing common predecessor to another predecessor for the consumers that can use it, and every contiguous run of consumers starting at a new common origin. Take the best strictly improving successor. The decision uses estimated area plus the current timing price times estimated delay. Retain both the original and intermediate assignments.
5. [Order the tickets](block_optimizer.py) as in the grouped study. Each ticket uses a different timing margin and later tickets incur small penalties for reusing a cell or an encoding. Seal all arms before taking any measurements. The BDD, direct AIG, and emitted RTL checks use [the original instruments](PROTOCOL.md).

| Method | Initial proposal | Search after rounding |
|---|---|---|
| `generated` | Frozen actor and learned prices | Singles and joint changes |
| `mirror` | Mirror descent and the same learned prices | Same as generated |
| `singles` | Same as generated | Only single-output changes |
| `conditioned` | Same as generated | None |
| `analytic` | Mirror descent and hand prices | Singles and joint changes |
| `blocked` | Frozen actor projected onto legal block programs | Registered grouped search |
| `grid` | Exhaustive pricing of the grouped product | Direct ranking by predicted price |
| `standard` | Assigned cell | Brent–Kung, Sklansky, ripple |
| `lines` | Three encodings | One ripple circuit per encoding |

The grid control evaluates every **modeled** grouped option. Its implementation budget is still only three. Beating the submitted grid candidates would leave open the possibility that some unmeasured grouped candidate is better.

## Reading the results

The primary comparison uses the best verified feasible graph among three with the same cap on the conventional reference. A separate comparison uses only the first proposal. The [score definitions](PROTOCOL.md) keep all parents, report signed changes alongside feasible gains with abstention, and tabulate losses and timing misses. The RTL subset covers only two parents and uses a separate measurement flow.

The [analysis](rewire_report.py) independently rebuilds the grouped vocabulary. A topology is outside that vocabulary if at least one block lacks the indicated vector. An edge crossing a block boundary is sufficient for this condition. Another way to leave the vocabulary is a new combination of predecessors inside a block. Circuit identity includes the cell. Topology identity ignores the cell and encoding.

* A novel win requires the best feasible area to beat the blocked method at the same ticket cap. **Every** tied area-minimizing proposal must be outside the catalog. When the blocked method lacks any on-time graph the corresponding count is a recovery. A supplementary count additionally requires that the blocked method have a feasible submission in the very same cell as a winning novel proposal.
* The one-ticket diagnostics `new_actor` and `new_mirror` choose only outside the grouped catalog when possible. The fallback counts record when they had to use their usual first choice. These diagnostics are separate from the primary arms.
* The event tables count joint changes that would have cost more for **each** altered output in isolation at that step's timing price. This describes a local decision on modeled costs. Other routes can exist. The [mapped census design](BARRIER_PLAN.md) and [exact structural tradeoff](SHIFT.md) address different questions.
* Supplementary diversity tables count distinct predecessor vectors, modal frequencies and the minimum Hamming distance to the grouped product. Since blocks have disjoint output indices, this distance is the sum of the nearest per-block distances. The first-ticket decomposition classifies changes as an identical graph, a different encoding, a different body with the same encoding, or wiring alone in the same cell. Different cells can also have different wiring. These descriptive counts do not isolate a causal effect of wiring.

## Calling the unrestricted writer

The [standalone constructor](free_writer.py) accepts the same complete mode tables as the [grouped constructor](INFERENCE.md). It reuses the two signed models and the compiled local kernels. It does not need a training bank, a benchmark or recorded mapping labels. This API was added for reuse after the development trial. It is separate from the registered constructor. Use a fresh Python process in the pinned environment after the builds below.

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("studies/intervals").resolve()))
from free_writer import Constructor

writer = Constructor("/path/to/new/carry69")
result = writer.propose(values, width, assigned=0, selectors=True)
ordered_verilog = result.verilog("generated")
first_aig = result.first("generated")
first_by_gate_count_and_depth = result.first("generated", "structure")
print(result.charges)
```

Supply one `Rule` object per mode, including aliases. Supported widths are 12, 16, 24 and 32. Omit `assigned` to use the development protocol's deterministic assignment. The result contains each arm's ordered graphs and exposes their SHA-256 commitments in `result.plan`. With `selectors=True`, the [exploratory intervention](CROSSOVER.md) also chooses one graph from each designated source using `structure`, `learned` or `hand`. These choices reuse the original submissions. BDD verification is on by default.

The independent API replay matched all 96 original proposal seals, the complete intervention commitments and the 31 distinct emitted source digests. It repeated the BDD checks on all 1,330 submitted graphs. Setup plus proposals and all selectors averaged 6.175 CPU seconds and peaked at 9.451 after imports, with verification charged separately. This API reuses the already loaded network and observations. The reported intervention cost in [the ranking study](CROSSOVER.md) includes a second cold load and independent reconstruction.

## Replay

From the repository root, the first command recomputes the scores, structural novelty and paired contrasts. For deeper checks use the [pinned CPU environment](PROTOCOL.md) and a fresh work directory.

```bash
d=studies/intervals
python3 "$d/rewire_report.py" "$d/rewire"
work=/path/to/new
q="$work/carry69"
bash "$d/reproduce.sh" "$work" build
for phase in build checks smoke
do
    bash "$d/rewire.sh" "$work" "$phase"
done
python3 "$d/rewire_report.py" "$d/rewire" --proof --native "$q" --replay 96
python3 "$d/free_replay.py" "$q"
```

The [numerical test](rewire.py) compares conditional rounding against an independent tensor implementation. For one-step checks it enumerates the whole neighborhood in Python and matches the best successor selected in C++. Every trajectory also has its predicted prices recalculated by an independent interval-incidence and triangular timing recurrence.

The [smoke test](rewire_trial.py) compares the ordered submissions for `blocked`, `grid`, `standard` and `lines` against the original grouped implementation. Full replay regenerates the submission seals and search diagnostics, repeats BDD verification, and checks the emitted source digests for the RTL subset. The [API replay](free_replay.py) separately takes the raw mode tables through the standalone constructor and checks both the original proposal seals and the new selector commitments. To rerun the implementation and proof tools as well, continue in the same work directory.

```bash
bash "$d/rewire.sh" "$work" trial
bash "$d/rewire.sh" "$work" reports
```

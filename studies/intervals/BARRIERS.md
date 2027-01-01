# How many carry outputs must change together?

Consider a single Sklansky block. At each affected output the designer
can use either the original predecessor or the proposed one. A step can
switch any subset of the outputs in either direction. Holding all other
blocks fixed lets us ask an exact question. What is the smallest maximum
step size along any path that never increases the cost?

Here the **structural cost** counts distinct shared suffix intervals.
The block of sixteen outputs in a 32-bit datapath has fifteen affected
outputs when the common suffix is shifted by one. A nonincreasing path
requires changing **at least ten of the fifteen outputs at once**.
The proof allows arbitrary backtracking. It depends on the two specified
predecessors at each output and the same suffix split rule throughout.

## A finite proof

Number the outputs inside the block from 1 to 16. Output 1 always uses
the same predecessor. Bit zero of a mask describes output 2 and bit
fourteen describes output 16. A set bit requests the shifted predecessor.
For each output, split its suffix after the largest power of two strictly
less than the suffix length. Recurse until only individual bits remain.
The cost of a mask is the size of the union of all nonsingleton suffixes.

All 32,768 masks fit in a short enumeration. The first four masks have
the same cost of 32 and can each be reached at that cost. Only thirty
other masks cost at most 32. Their Hamming distances from the first four
are distributed as follows.

| Distance to the nearest initial mask | 10 | 11 | 12 | 13 |
|---|---:|---:|---:|---:|
| Number of other masks at cost ≤ 32 | 6 | 12 | 8 | 4 |

Any nonincreasing path must leave the initial four masks. This gives the
lower bound of ten. A matching path is 0 → 2 → 32682 → 32767. Its
successive costs are 32, 32, 32 and 28. The steps change one, ten and
four outputs. A short script independently checks both parts of the proof.

```bash
python3 studies/intervals/structural_paths.py
```

## Other structural transitions

The two optimization problems impose different conditions. The serial
column gives the smallest possible largest rise with one output changed
per step. The batch column gives the least simultaneous changes needed
when every step must be nonincreasing. Reverting earlier changes remains
legal in both columns.

| Outputs in block | Shift | Before | After | Serial rise | Batch size |
|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 4 | 2 | 0 | 1 |
| 4 | 2 | 4 | 1 | 0 | 1 |
| 4 | 3 | 4 | 0 | 0 | 1 |
| 8 | 1 | 12 | 9 | 1 | 3 |
| 8 | 3 | 12 | 5 | 0 | 1 |
| 8 | 7 | 12 | 0 | 0 | 1 |
| 16 | 1 | 32 | 28 | 2 | 10 |
| 16 | 3 | 32 | 22 | 1 | 3 |
| 16 | 5 | 32 | 17 | 1 | 2 |

For each entry [the search](structural_paths.py) returns a path meeting
the stated bound. To exclude a smaller bound, it finds the set of masks
reachable under the stricter constraint. A second check examines every
pair of masks on opposite sides of that cut. Passing `--check` also
compares the costs against the circuit implementation and the small cases
against an independent minimax path solver.

The table applies to one block at a time. If an edit can touch several
blocks in the same step, savings in one can pay for a rise in another.
Different predecessor choices or alternate logic decompositions also
change this problem.

## Measuring mapped library area

The [separate audit](BARRIER_PLAN.md) evaluates all 128 configurations
of the last eight-output block on each eligible 16-bit fitting parent.
In that experiment the fixed preceding blocks contribute five more
intervals. The structural endpoints therefore cost 17 and 14 intervals.
The direct mapping and full RTL instruments report library cell area
and setup slack independently. Timing constrains the intermediate states.
These measurements cover combinational logic before placement or routing.

The [path solver](monotone.py) counts the feasible orders and computes
four separate minima over direct orders. The [report](barrier_report.py)
checks these against all 5,040 permutations per complete case. It then
allows reversions and minimizes the largest positive increase along a
path using a priority queue. A second run gives a nonincreasing edge
the cost of its Hamming distance and minimizes the largest such cost.

For either run, `path` gives a sequence attaining the minimum. The
`below` list contains every state reachable with a strictly smaller edge
budget. A verifier checks this list by graph traversal and ensures that
it excludes the desired endpoint. If no path exists, the list contains
all reachable states without a budget. Missing measurements never supply
a claim of impossibility.

The two complementary first moves use masks 89 and 38. Seeing both of
them cost more than the starting point, followed by a cheaper final
circuit, is a four-state reversal. Proving that every serial route must
pay an increase also requires ruling out all the intermediate alternatives.
The census distinguishes the two events for each parent.

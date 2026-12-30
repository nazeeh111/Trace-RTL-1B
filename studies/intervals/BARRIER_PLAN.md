# Can a sequence of individual replacements avoid a mapped area increase?

This is an additional mechanism audit on **fitting parents**. It follows
the two-step study design. Its motivating observations include the
training reversals of grouped edits. The choice of cohort, edited outputs,
instruments and scoring rules below precedes the additional mapping runs.
Some endpoint and intermediate costs already exist as training labels.
This is neither a held-out evaluation nor a new proposal policy.

## Census and measurements

Use every 16-bit parent in synthetic train positions 3200–3455, excluding
every fifth position starting at 3200. There are 48 such fitting parents.
Use one encoding per parent, assigned by the original digest-based rule.
Each case starts at Sklansky. Change only the last block of eight outputs
to a shift of one, giving offsets (0, 0, 0, 1). This endpoint is available
from either first action of the 16-bit trajectory grammar.

The two programs differ at outputs 9 through 15. Evaluate all 128 subsets
of these seven replacements for every parent. Bit zero denotes output 9.
Record the graph hashes and check the combinational functions by BDD
before mapping. Use the same direct AIG, ABC and OpenSTA instrument and
2 ns timing cut as the main study. Measure all states afresh. Compare any
overlaps against the training panel by parent and graph digest.

An additional, separately scored RTL check uses the first eligible
parent of each encoding in bank order. These are positions 3206, 3211
and 3218. Repeat the entire 128-state measurement for each using emitted
Verilog, the full front end and both equivalence checks. Do not combine
results across instruments.

## Decision criteria

Use reported library area in integer thousandths of a square micrometre.
Report failed measurements and deadline misses separately. A case with
missing measurements is incomplete and supplies no barrier claim. A
feasible path uses only states with nonnegative slack. Endpoints must
both be feasible and the final area must be strictly smaller to count
as a useful transition.

First inspect the 5,040 orders that assign each changed predecessor once,
one output at a time. For each useful transition record whether there
exists a feasible order and whether any such order has nonincreasing area.
When feasible orders exist, record the minimum possible number of strict
rises, minimum summed uphill area, minimum largest single rise and minimum
peak above the original area. These minima may occur on different orders.
A path forced to rise need never exceed the initial area. Distinguish
infeasibility from a necessary area increase.

Then allow arbitrary reversions of the seven choices. The primary
diagnostic is the number of parents with a useful transition, at least
one feasible single-output path and **no feasible nonincreasing path**
even with reversions. Report both the full cohort and eligible counts.
For each such case, determine the least possible maximum increase on a
single step and the smallest number of outputs that must be changed
simultaneously to admit a feasible nonincreasing path. Report the
fraction with a necessary single-step increase greater than 1% of the
initial area.

Compare with the original four-state test using the grammar's two
complementary first moves. Report both directions of disagreement.
Also compute the same path statistics for structural interval counts,
which do not depend on the parent. A certificate applies to a fixed
encoding, the two specified predecessor choices at each changed output,
and the specified implementation flow. It makes no claim about paths via
a third predecessor, a different cell or an unrelated circuit rewrite.

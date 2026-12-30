# Decision criteria for the two-step trial

Written before collecting the branching trajectories in `collect_journeys.py` or running the trial. This is an internal development plan. The earlier single-cell and grouped training results motivated the shared-resource move set. No external test is involved.

## Coverage

* Use the public synthetic bank and the 256 training parent positions in [3200, 3456). Isolate every fifth parent beginning with 3200 for checkpoint selection. The fixed-cell and grouped studies may also use those training labels.
* Use the 88 distinct training parents in [3712, 3800) once for the two-step comparison. The first causal comparators and their common continuation policy are frozen before this run. Run the full RTL instrument on positions 3712, 3731, 3750, 3769 and 3788.
* Keep [3488, 3584) unused as an optional, disjoint confirmation cohort for future changes. Any debugging uses the fitting set or [3458, 3488).
* Each method has at most three sealed implementation tickets and less than 180 CPU seconds per parent for proposing all methods together. Charge child processes. Record verification separately.

## Main comparison

The first submitted graph of each active method is the terminal proposal, fixed before verification. Compare the **delayed and myopic** first players. Keep their signed 8-bit continuation player identical. The delayed player's first observations include only initial and immediate graphs. Commit the active first move and the first stop decision before rendering the terminal AIGs.

The primary statistic is the difference in mean feasible area gain with abstention over the same independently assigned Brent–Kung first ticket. Use the direct AIG, ABC and OpenSTA instrument at 2 ns. A late or failed side contributes zero gain. Keep all 88 parents. Report a paired parent bootstrap interval using the same 4,096 draws as the other contests. Also report signed change, raw wins and losses, new misses, and stopped play with only one submitted circuit. The RTL subset is descriptive.

A difference from the myopic intervention alone cannot establish a general advantage. Compare the active policy separately with a direct final-graph network, the width means, the grouped price network, a structural search of the same set, cold weights and shuffled continuation labels. Report results for fixed encodings as well as the active choice of encoding. Keep all control results regardless of their direction.

## Mechanism

A mapped reversal requires the terminal graph to improve on the selected cell's original Sklansky graph and the two complementary intermediate graphs each to be worse, with all four on time. Report count differences and paired percentage-point intervals. A robust reversal further requires strict 1% margins in all three inequalities.

Report a separate practical diagnostic for the final proposal against the best feasible implementation from each of the following three-ticket references. Keep the same assigned cell for the first two.

1. Brent–Kung, Sklansky and ripple.
2. The structural dynamic program.
3. Ripple in each of the three encodings.

For this diagnostic, count area savings only when a strict mapped reversal occurs. All other parents contribute zero. The reference remains fixed across methods. This avoids deriving credit solely from selecting an expensive starting point.

A different test compares the immediate graphs chosen by delayed and myopic policies, then the final graphs. Count where the delayed policy chooses a more costly first edit followed by a smaller terminal graph and where the reverse occurs. All four compared implementations must meet timing.

The three-ticket result of an active trajectory takes the best of its terminal and two partial graphs. It cannot be interpreted as a search over three independent terminal candidates. No decision pools measurements from different methods.

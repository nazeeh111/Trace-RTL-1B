# Generating carry networks outside the grouped catalog

This follow-up uses the disjoint development cohort reserved in
[TRIAL_PLAN.md](TRIAL_PLAN.md). The registered constructors, fitting
data and selected parameters remain fixed. The new generator never
receives their implementation outcomes. No processor test is involved.

## Scope

Use all 96 public synthetic train positions 3488 through 3583. Use the
same deterministic cell assignment and cell compiler as the grouped
experiment. Check every submitted graph by BDD before mapping. Report
direct AIG mapping at 2 ns on all parents and full emitted-Verilog
mapping on positions 3488 and 3536 separately. Seal at most three
proposals per arm before any mapping. Reuse measurements only for the
same binary graph within a parent and instrument. All proposals combined
must fit in 180 CPU seconds per parent including startup after imports.
Run code and resource checks on fitting positions 3201 and 3203 only.

## Policy

At output j choose any predecessor in 0 through j−1. Split internal
suffixes by the grouped study's common rule. This defines n! legal
predecessor assignments when n carry outputs are required. For a 32-bit
datapath n is 31. The policy generates only a small part of that space.

Use the frozen grouped price model and the original five-step actor on
each cell at the same eleven timing prices. Apply conditional expectation
rounding directly to the predecessor distributions. Four rounds of
discrete improvement then operate on each complete assignment. In each
round compare every single-output replacement, rerouting consumers of
an existing common predecessor to another legal one, and constructing
a contiguous fanout with arbitrary start and end. Only accept strict
improvement of the modeled area plus the current timing price times
the modeled delay. Retain the initial and intermediate assignments.
Apply the same ticket ordering as in the grouped study.

The primary target is `generated`. Compare it with both `mirror`, an
unrestricted control using five deterministic mirror updates instead
of the learned actor, and `blocked`, the original grouped actor. The
mirror control retains the same learned prices, rounding, neighborhood,
search depth and ticket order. The blocked method retains the learned
actor and prices but restricts the topology search. Independently compare
its ordered offers on both fitting examples with the original constructor.

Also report `singles`, which permits only one-output moves after rounding,
and `conditioned`, which stops immediately after rounding. Include
`analytic`, an unrestricted mirror control using hand prices, `grid`,
an exhaustive scan of the grouped price model, `lines`, three ripple
encodings, and `standard`, the three conventional networks in the
assigned cell.

## Criteria

Use the best feasible of three as the primary comparison. Report
precommitted ticket one separately. The primary differences use mean
feasible gain with abstention over the same `standard` reference, matching
the cap on both sides. Include signed area changes, wins, losses, timing
misses, recoveries and parent-paired 4,096-draw bootstrap intervals.
These are descriptive development results.

Count submitted programs unavailable anywhere in the grouped catalog,
programs that cross its block boundaries, and cases where every feasible
area-minimizing proposal is outside the catalog and beats the best
feasible blocked submission at that cap. A different implementation
of the same cell or encoding alone does not count as a new topology.
Two further one-ticket diagnostics, `new_actor` and `new_mirror`, rank
only generated programs outside the catalog when available. Count each
fallback to the unrestricted first ticket when none is available.
The main methods have no novelty quota.

Report how many accepted joint moves would have increased the modeled
objective for each of their constituents in isolation. This statistic
describes local model decisions. It does not rule out a better path or
establish a barrier in mapped area. The [independent census](BARRIERS.md)
addresses those stronger questions separately.

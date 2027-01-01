# Exploratory intervention on generation and ranking

This analysis was designed during the synthetic trials, after earlier
results had been observed. It reuses existing submissions and labels.
It is exploratory even where the full trial was still running at design
time. It changes no registered policy, model, dataset or primary endpoint.

## Question

If two generators each supply up to three proposals, does changing the
generator still help when a common structural rule picks the single graph
to implement? Conversely, does replacing that rule with the frozen neural
price model help on the very same proposed set?

Use the 128 grouped development parents and the separate 96 unrestricted
development parents, with their original assignment, timing and emitted
RTL subsets. Keep the instruments and cohorts separate.

| Cohort | Learned source | Non-neural source | Other controls |
|---|---|---|---|
| Grouped | `actor` | `structural` | `mirror`, `analytic`, `shuffled`, `grid` |
| Unrestricted | `generated` | `analytic` | `mirror`, `blocked`, `singles`, `conditioned` |

A source is the whole procedure that generated its ordered set, including
any learned ranking used to form that set. No selector may add a circuit
or combine proposals across methods. Distinct submitted graphs within
each set number at most three. Each intervention then chooses **one**
graph, fixed before looking up any recorded implementation labels.

## Interventions

Use the same first-ticket score as the grouped writer. It is log area
plus 2.4 times squared delay excess above 1.84 ns plus 0.8 times delay
excess above 1.98 ns. Negative excess contributes zero.

* The structural selector uses the actual pre-mapping gate count and
  depth. Its area proxy is the larger of 1 and 0.62 times gate count.
  Its delay proxy is the larger of 0.45 and 0.20 plus 0.025 times depth.
* The learned selector uses the frozen grouped joint price model with
  exact interval unions and the original triangular timing recurrence.
* An additional hand-price selector applies the analytic prior used by
  the original mirror control. This reproduces the unrestricted
  non-neural arm's original first choice. Both cohorts also get the
  common structural selector.

Preserve source order for score ties within 1e−10 and report their
frequency. Check original first choices against their corresponding
selectors. The grouped structural source originally ranked by the
structural rule. The unrestricted analytic source originally ranked by
hand prices. Both learned sources and both learned-price mirror controls
originally ranked by learned prices.

For the two main sources, also restrict both sets to the lowest common
cell number when one exists. Repeat the selectors on the restricted sets
and report the matched count. An unmatched parent contributes zero to
both sides of this restricted contrast, with its absence reported
separately. This is a descriptive comparison on shared support. It
cannot estimate circuit quality for cells a source did not offer.

## Accounting

Prepare choices using only the trial header and pre-measurement proposal
records. Record and hash choices before opening the implementation
tables. Charge the original cold proposal time for **all** source methods
plus another cold load and the full measured ranking replay across all
sources and selectors. This conservative cost includes the neural
ranking work, cell reconstruction, observation extraction and repeated
setup after imports. Report its maximum and mean, also reporting the
additional ranking time separately. A single branch does less work.
The trial's original verification and implementation CPU remain separate.

Compare signed area change and feasible gain with abstention relative to
the same first conventional Brent–Kung submission for each parent. Use
the [existing definitions](PROTOCOL.md) at 2 ns. Keep every parent in
the denominator, including late or failed implementations. Each excluded
area comparison contributes zero on its side. Separately report new
misses, recoveries, failures, ties and direct wins and losses. Resample
parents in 4,096 paired bootstrap draws from seed 690113. Report
descriptive 95% percentile intervals with no correction for multiplicity.

For target source T and non-neural source B, let S and N denote the
structural and learned selectors. The four values per parent are
T/S, T/N, B/S and B/N. Compute these paired differences for each metric.

1. The main diagnostic is T/S minus B/S, the generation effect under
   the common structural selector. Also compare T/N minus B/N.
2. Hold the source fixed to measure the effect of neural ranking.
3. Subtract the two ranking effects for the interaction. Average the two
   source effects and the two ranking effects for an additive breakdown
   of T/N minus B/S.
4. Repeat with the hand-price selector replacing S. Also compare each
   additional source with T under each common selector, particularly the
   matched mirror control that omits the actor and keeps learned prices.

The intervention is a controlled recomputation on sealed proposals.
It can identify how changing a selector or replacing the whole shortlist
affects these recorded outcomes. It cannot establish what would happen
after retraining, remove the original selection of the shortlists, or
show transfer to an independent population.

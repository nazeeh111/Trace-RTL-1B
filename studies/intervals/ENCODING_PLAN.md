# Can a learned selector improve an ordinary ripple circuit?

This is an exploratory synthetic development study. Results for
unrestricted and delayed generation are already known. The grouped trial
is still running at design time. The unrestricted study gave two reasons
to isolate encoding choice. Three conventional ripple implementations
performed well, and replacing the area term on a generated shortlist
changed timing success. Here the carry topology is held fixed.

## Inputs

Use the same three ripple circuits at the first cell of each encoding.
Generate them independently from the complete mode table. Each method
can implement **one** circuit. The candidate set is independent of
the fitted predictors and identical across all methods. No policy may
see implementation outcomes at selection time.

Use only the 204 fitting parents in positions 3200 through 3455 of the
public synthetic train split, excluding every fifth row from 3200. Fit
on the three corresponding ripple measurements per parent. Use no
validation labels or new hyperparameter tuning. The existing signed
neural predictor uses its original checkpoint selected on 52 parents.

All three development trials measured these same controls. Use all 312
distinct parents from 3488 through 3799. Preserve the 96 unrestricted,
128 grouped and 88 delayed cohorts as separate strata. Analyze the
grouped stratum first and report the other two separately. Additionally
pool these identical-topology one-ticket comparisons across strata, with
equal weight per parent. Do not pool any comparisons of the different
generation methods. Use the preassigned emitted-Verilog subset of each
trial as a separate descriptive check. Keep all failures.

## Learning rule

For each fitting parent let B be the best on-time ripple area among the
three encodings. For an available graph with area A set its cost to
min(1, A/B − 1). A missed timing target or failure costs 1. When none
are feasible, all three costs are zero. This explicitly penalizes a
miss as much as doubling the area. It is a training and diagnostic
convention. Report timing and area separately.

Compare two linear models trained by ridge regression on the same
parent-centered costs. Include the twelve width-by-encoding indicators.
For each pair of estimated prices, include log area, delay and the
two timing penalty features from [the fixed score](CROSSOVER_PLAN.md).
Center the three feature rows within each parent. Divide each feature
by its root mean square across the fitting sample, using divisor one
for a constant. Minimize the sum of squared errors plus 32 times
the sum of squared coefficients. Score all three graphs and take the
minimum. Ties within 1e−10 go to the lowest encoding.

* The main model uses the structural gate and depth prices, analytic
  hand prices and the frozen grouped neural prices.
* Its matched non-neural control has the identical fit and inputs
  except for omission of the neural prices.
* An empirical control selects the best constant encoding per width
  under this same cost. Also report the best global constant and each
  individual constant.
* Further first choices use only the original structural, hand and
  neural scores. The assigned encoding and the separate conventional
  Brent–Kung first graph are references. The hindsight best of the
  three ripple graphs is an oracle diagnostic.

The first question is whether adding neural prices reduces mean cost
against the matched fit. The second is whether the main model improves
on the fixed choice by width. To compare with broader searches, report
the original first submissions from each trial's main neural and
structural or analytic procedures. Do not use their other submissions.

## Verification

Reconstruct every graph and check its complete Boolean function. Record
exact graph identities, predicted prices, the resulting commitments
and first-choice CPU costs before joining implementation receipts.
Cross-check the three hashes against the original submissions for every
parent. The cost of a first decision includes common setup after imports,
all three graph constructions, all predictors and ranking work. Record
proof CPU separately. The deployment model must be callable from raw
rules with no bank or implementation labels.

Use paired parent-level differences in mean cost, including failures.
Also report signed direct area savings in library units and percentages,
timing misses and recoveries, and direct wins, ties and losses. Give
zero to an area comparison lacking an on-time graph on either side.
Retain every parent in the denominator. Use 4,096 paired bootstrap
draws with seed 690113 for descriptive 95% percentile intervals.
No correction is applied for multiple comparisons. Distinguish learned
choice among fixed circuits from generating a new carry topology.

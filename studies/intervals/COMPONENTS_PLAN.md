# Which predicted quantity changes the decision?

This exploratory follow-up uses the proposals and three prices from
the [ranking study](CROSSOVER_PLAN.md). The unrestricted results are
already known. The neural selector recovered eleven missed timing
targets there. The grouped trial is still running when this plan is
written. Both cohorts are synthetic development data. No new circuit
will be proposed or implemented.

## Interventions

Consider the same structural and learned price functions. Each produces
an area estimate and a delay estimate. For each source keep its original
set of at most three graphs, apply the same log-area plus delay-penalty
rule, and submit one graph. Evaluate four combinations of price inputs.

| Rule | Area | Delay |
|---|---|---|
| SS | Structural | Structural |
| NS | Learned | Structural |
| SN | Structural | Learned |
| NN | Learned | Learned |

The structural quantities use actual AIG gate count and depth under the
original affine scaling. Keep source order among scores tied within
1e−10. The diagonal choices must agree with the existing intervention.
Repeat with hand prices in place of structural prices. No weights,
thresholds or candidate sets change. A mixed score can have different
calibration from either source, so a contrast identifies a decision
rule change. It cannot identify the quality of an isolated predictor.

The main contrast is **SN versus SS** on the generated shortlist in
the unrestricted study and the actor shortlist in the grouped study.
Does supplying the learned delay while leaving the area rule intact
recover more timing misses than it adds? The second question is
whether SN improves complete mapped area on on-time pairs. Include
the reverse intervention NS versus SS, then the two marginal changes
when the other learned input is already present. Estimate the mean
contribution of each input by averaging its marginal changes in the
two possible orders. Their sum must equal the change from SS to NN.

For each study also test this intervention on its main classical
source, then on the same-price mirror control. Compare each changed
policy directly to the original first choice of the classical source,
which is the structural search for grouped edits and hand-price search
for unrestricted edits. This is a separate question from recovering
timing misses on an identical shortlist.

## Accounting

Use the 96 unrestricted and 128 grouped parents with the existing
deterministic RTL subsets. Keep the two studies and the two instruments
separate. Save one decision per rule and source before joining labels.
Only the header and original plan table may be read from the source
database during this pass. Keep the first decision CPU charge from
the ranking study, including neural reranking, and add the time of
this pass, including setup after imports.

Report the paired difference in percentage on time at 2 ns and signed
whole-datapath area saved, with direct wins, losses, ties, new misses,
recoveries and failures. For the additive decomposition also use
feasible gain and signed change over the original assigned-cell
Brent–Kung choice. Late or failed comparisons contribute zero area.
All parents remain in the denominator. Use 4,096 paired parent
resamples with seed 690113 for descriptive 95% percentile intervals,
without multiple-comparison adjustment. The small RTL subsets are
diagnostics only. No comparison pools implementation measurements
across different methods.

# Can an implementation error tell us which circuit to try next?

This secondary study starts from the same 160 fitting and 36 development panels as the [main experiment](PROTOCOL.md). It makes a separate prediction for every ordered pair of distinct circuits in a panel. The first circuit supplies two measurements. The second is the target. No target measurement is available at prediction time.

## Estimation

Use four folds of complete fitting parents. Fit the linear, summary and kernel ridge predictors on three folds. Use the remaining fold to create predictions and error labels. The hyperparameters are those previously chosen on the 36 development parents. In deployment use the already frozen full-data versions of those predictors. Each model estimates log area and log delay relative to a graph-size baseline. The mean of their predictions in log units is the starting forecast.

For each target and observed circuit, predict an additive offset and a 2 by 2 matrix from their graph features. Multiplying that matrix by the observed circuit's standardized log errors gives an adjustment to the target forecast. A separate pair of outputs estimates conditional uncertainty. This local regression permits directional effects. For example, an unexpectedly long path in the first circuit can alter the forecast area of the second. No symmetric covariance matrix is required.

Train a small network on the 21,120 directed pairs from fitting panels. The loss includes conditional error, uncertainty, timing classification and the expected benefit of switching to an alternative that meets timing. Select epochs on the 36 development parents. Fit a linear ridge baseline to the same pair features and observed-error interactions. Compare the real network with three interventions.

* Refit the same architecture after exchanging anchor errors between fitting parents of equal width. The target labels stay intact. All testing reports are genuine.
* Suppress the learned feedback term at deployment. Keep the measured area cap when computing the value of a second submission.
* Reverse the sign of the feedback term at deployment. This diagnostic uses the original report and never reads another outcome.

## Complete panels

Use the 32 densely measured fitting parents that were set aside for computing the fixed portfolios. No predictor trained on their labels. These are development diagnostics. For each parent, try each distinct graph as the first report in turn. The second submission competes against every other distinct graph. Average errors and savings within each parent before comparing methods across parents. A complete action table lets us see what would have happened after other first reports. This is an exhaustive replay on those measured tables. It supplies no causal claim about external processors.

## Fresh family transfer

Use the 16 smallest training-bank digests from each of borrow, pass and bitclear in indices 2900 through 3199. All 48 cases are distinct from the fitting, tuning, dense and primary transfer samples. The choice of this secondary experiment occurred after the main study was underway. We fixed the sample, allocation and controls before collecting these 48 outcomes.

For the main comparison here, the first report is always the second historical submission, a Brent–Kung circuit. Each method can request one further implementation. We compare the counterfactual network, the interventions, pairwise ridge, the three-predictor mean with the original overlap update, the original joint estimator, the component ridge fits, graph size and the analytic blend. We also test unrestricted two-slot methods that can choose their first reports. That includes the two dense-fit fixed portfolios truncated to two and the historical first two. All methods have at most two submissions. The shared fallback, functional checks, mapper, timing acceptance, percentage saving and paired uncertainty calculations are the same as in the main protocol.

Separately draw six graphs uniformly without replacement from the remaining distinct graphs on each parent with a seed derived only from its digest. These observations measure forecast error independent of the choice of second action. The policies never see these reports unless they independently submit the same graph. Report mean absolute relative area and delay errors and timing Brier loss. The two central comparisons are mean saving against the unrestricted first-order predictors under a common first report and prediction loss against the matched exchange-of-errors control. Report the unrestricted two-slot performance too. Treat this follow-on study as exploratory.


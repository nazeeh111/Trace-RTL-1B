# Family transfer experiment

This protocol separates the synthetic experiment from exploratory processor work. The source of every synthetic case is the project's 4,096-row microcode **training** bank. This experiment does not give us another external processor holdout. Earlier project studies could have used the same training bank.

## Sources and budgets

The synthesis labels in this experiment come from fresh local runs. Other study checkpoints and historical observations play no role. The implementation library includes previously published classical constructors and a fixed carry schedule informed by exposed development work on Amber.

* For fitting and tuning, take only compare, arith and logic families with training indices below 3200. The integer formed from the first ten hex digits of the source digest modulo seven selects the split. Remainder zero goes to development.
* Fit the graph predictors on the first 160 fitting parents. Measure 12 distinct graphs per parent. The deterministic sampler always includes the historical three submissions and favors small graphs with different carry forms.
* Use the first 36 development parents with 18 graphs apiece to choose training epochs and regularization strengths and to calibrate standard deviations. Quick development rankings are restricted to those sampled graphs and use the second historical submission as reference. They are a tuning aid.
* Give the fixed portfolio controls the next 32 fitting parents, with every distinct graph measured. Select the best unordered triple among all 34,220 possible triples of constructor slots. Resolve ties by constructor order. Repeat the search separately for each width. A width absent from this fit uses the global triple.
* The transfer run includes all 99 borrow, bitclear and pass cases between training indices 3900 and 4095 inclusive. No measured outcome from these cases is available to training, checkpoint selection, policy design or the controls. Whole-word BDD unit tests can exercise multiple families elsewhere in the training bank. All compared designs have distinct parent digests and semantic tags. Reused primitive functions such as addition and subtraction still occur across families.

Each policy has the same panel of 60 constructor slots. Twenty combine standard cells and four fixed carry patterns. Forty factor the response into two shared cofactors. Different slots can produce identical AIGs. Compiling an alias still consumes a slot. No synthesis or STA call is made to construct or score the panel. The old-only ablation restricts nomination to the 20 standard slots.

Each method receives three implementation reports, including failed timing. A method can condition only on earlier reports from that same method on the same parent. Static nominations do not change with reports. Identical graph hashes across policies share the same measurement to save compute. The comparison includes one additional conventional static Brent–Kung graph as the shared fallback for everyone. Its measurement is withheld from nomination.

## Models and controls

The primary method is `joint_adapt`. Three neural models use 240 structural summaries and standard-cell cover statistics to predict a joint Gaussian distribution across log area and log delay for all candidates. Each network predicts a diagonal noise term and six latent factors per scalar outcome. The factors can correlate area with delay, including across circuits. Training combines robust absolute errors, within-parent differences, a binary timing objective and the joint likelihood of each measured parent panel. Model weights come from seeds 5171, 6513 and 3571. The ensemble matches the first two moments of the mixture.

At each step the method integrates the estimated probability of meeting the 2 ns constraint and beating each of 96 area thresholds. It uses Gaussian conditioning on the first one or two reports. A quadrature for the bivariate normal CDF keeps the predicted area and delay association. The adaptive rule may change the next two submissions. Its encoder weights remain frozen.

The independent model `policy` predicts graph-specific means and standard deviations with all 1,032 descriptors and a shared, fixed kernel for updates. The same kernel is used for all non-joint controls. Static counterparts choose a diverse portfolio without reports. These are separate experiments from the project's existing response model, which also uses Gaussian updates. The new experiment couples the two outcomes and uses a fresh graph cover, constructor and label population.

The controls include the following.

* `prior` uses the three historical ripple, balanced and mixed submissions. `hardware` takes the three smallest AIGs. `small` favors a compact cofactor implementation in each of three carry codes.
* `fixed` and `per_width` are the exhaustive fit-only portfolios.
* `size`, `cover` and `blend` use respectively size and depth, the analytic Liberty cover, and their predetermined blend.
* `affine`, `statistics`, `linear` and `kernel` are ridge methods on ten log charges, 240 summaries, all descriptors and a Gaussian kernel on all descriptors. Each fits the same labels as the neural models. The regularization sweep uses development data.
* `aig` and `cuts` isolate the neural structural and cover features. `ensemble` combines one full neural model, a structural neural model, linear ridge and kernel ridge.
* `scramble_adapt` is the learning control for the primary method. It uses all three seeds and exactly the same architecture and training code. We permute each fitting panel's paired area and timing outcomes among the candidate graphs, preserving the parent-level distribution. This negative control still uses real development outcomes for epoch selection and calibration. `shuffle` repeats that intervention on one independent neural model.

## Acceptance and reporting

Each submitted AIG must match a whole-word BDD built from its specification. Isolated ABC mapping must prove the netlist by CEC. Nangate45 cell totals must match an independent Yosys area calculation. OpenSTA must report an endpoint for every output with a 2 ns virtual clock, 0.1 ns input and output delays, 0.05 ns input transition and 5 fF output load. Missing mapping evidence stops the run. Negative slack is a failed submission.

The per-parent score is the percentage reduction from the shared reference area to the smallest timing-clean submission, floored at zero. If either the reference or all three submissions fail timing, score zero. Keep every parent in the denominator. Report feasibility, wins, ties and losses, the paired mean difference and a 20,000-resample percentile bootstrap interval with seed 55071. The two-sided sign test excludes exact ties. Intervals across many controls are descriptive. These three synthetic family labels cannot support a population claim about arbitrary processors.

To examine sensitivity to implementation flow, use the eight lexicographically smallest source digests from each transfer family. For each method in `rtl_replay.py`, take its smallest timing-clean submission from the first flow or return to the reference. Regenerate and recheck both AIGs, emit continuous-assignment RTL and use full Yosys synthesis, ABC mapping and OpenROAD static timing. Require CEC from the original AIG to the emitted design and from that design to the mapped netlist. A method gets no follow-up choice and no feedback from this second flow. The synthetic RTL sample has 24 designs.

Results on previously exposed processors remain development results. The expanded basis, shifter insertion, secondary adder replacement and any additional searches there are separate from the fixed synthetic comparison above. They have no role in its fitted checkpoints or test ranking.


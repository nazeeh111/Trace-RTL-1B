# Is a guide matching programs to the source?

This follow-up uses the **same** 99 synthetic transfer sources as the [primary experiment](PROTOCOL.md), the 24 sources from the [hybrid experiment](HYBRID.md) and the 32 dense fitting sources. We designed it after inspecting primary results and before completing any of these transfer panels. It is a mechanism audit. It adds no processor target, changes no deployment parameter and provides no independent confirmation of an earlier finding.

## Completing the tables

Freeze the original actions and losses. For each source reconstruct all 60 slots on the applicable panel. Verify each distinct AIG against the whole-word specification. Reuse an earlier isolated measurement only for the same training-bank source and graph hash under the same flow. Run the identical ABC mapping, equivalence, area and timing checks for all missing graphs. The deployment panel contains both original and new implementations. Only its 60 slots are eligible in the hybrid analysis. Measurements of original-panel graphs outside it cannot count toward its upper bound.

Fit one exhaustive triple and one triple per width on the 32 fitting parents for each panel. Use all 34,220 triples with the original optimization and tie rules. The result for the original panel must reproduce the previously frozen table. The hybrid fit uses extra labels on the same fitting parents. Disclose their number. The hybrid fit is a stronger diagnostic control unavailable to the original comparison. It remains separate from the inference assets.

The primary score is unchanged. Credit is percentage area saved against the conventional static Brent–Kung graph at 2 ns, with zero credit if the reference misses timing or if none of the submissions improves it and meets timing. The first and third slots define the two reported budgets. All 99 and 24 sources stay in their respective denominators.

For context enumerate the exact mean of a uniformly chosen triple of distinct **slots**, the strongest fixed triple on the evaluated sample itself and the best possible choice on each complete panel. Even an aliased slot consumes an attempt. These last two optima use evaluation outcomes. Neither is a deployable control.

## Source specificity

Measure what would happen if a method retained its preference for certain implementation slots but lost the association between that preference and the source. For each static method, replace a source's chosen slots with the slots selected on another source in the same block. A selector that operates over distinct graphs uses the earliest slot for each graph, exactly as in the deployment trace. For the explicitly specified fixed portfolios and the first-basis rule, preserve the actual slot numbers. Use all assignments, including self-assignments, when computing the exact expectation under a random within-block permutation. Singleton blocks contribute zero difference.

Report two block definitions, first width alone, then width and operation family. Record the exact mean loss in percentage points upon reassignment. Use 20,000 seeded simultaneous permutations of the sources within blocks to locate the observed matching in the reference distribution. Use a one-sided tail for an association at least as beneficial as the observed one, adding one to numerator and denominator. These are exploratory randomization diagnostics conditional on these tables. They rely on exchangeability within blocks and do not establish a causal effect of pretraining. Different methods can share the same slot pattern. Fixed global and fixed per-width policies must give zero loss under either permutation.

## What did earlier measurements add?

Replay the frozen adaptive joint selector. Compare its three submissions to the following interventions, each with its own history.

* Static selection receives no measurements.
* The cap-only rule uses the area of a timely earlier submission as a bound on attainable improvement. Predictions stay fixed.
* The zero-innovation rule updates uncertainty using the identities of the previously mapped circuits. It retains the genuine area cap and substitutes the forecast mean for each observed log error.
* Withhold each error channel separately by substituting its forecast mean. The cap still uses the real area and pass status. This isolates the effects of observed error values conditional on the uncertainty update.

All adaptive variants use the same first action. The original policies must reproduce their recorded choices. The complete table is accessible only through previous submissions when replaying a decision. Static, cap-only and uncertainty-only choices can differ even when an error carries little useful information.

## Initialization controls

The archived three-seed `scramble` treatment uses the same architecture, optimizer, epoch-selection rule, data and nominal seeds as the joint model. Its label permutation also advanced the PyTorch random stream before initialization. We repeat its exact within-parent permutation with a **separate** generator. Training then starts at the original unpermuted seed. This pairs initialization, example order and dropout randomness. For the independent model the original `shuffle` uses a separate NumPy generator. Reproduce it at seed 5171 and extend it to the two remaining policy seeds. For both architectures replay unpermuted training and require tensor-for-tensor agreement with the frozen model at each seed. Compare each three-seed ensemble to its own aligned permutation control.

Every comparison is descriptive. The protocol does not select a new model, recommend a different budget or modify a CPU evaluation.

## Transfer to other timing limits

Repeat the delay sensitivity diagnostic using the same eleven limits between 0.8 and 3.2 ns and the same measured netlists. Unlike the leave-one-out check on the fitting set, the 32 fitting sources now choose the best fixed program or triple for each limit. Repeat that search separately by width. Both use all eligible slots on the corresponding panel. The 99 original-panel and 24 hybrid-panel transfer sources supply no fitting outcomes.

For each limit, move predicted and observed log delays by `log(2 / limit)` before applying the existing 2 ns rule. Every adaptive choice uses only its own previous reports. At 2 ns the overlapping static and adaptive methods must reproduce the earlier submissions. As an additional control, rescore the slots that a method selected for 2 ns under the other limits without changing those slots. This measures whether explicitly supplying the target clock changes performance.

Credit is 100 times the minimum timely panel area divided by the selected timely area. A miss scores zero. Break the loss from 100 into deadlines impossible across the panel, avoidable timing misses and area loss after meeting timing. Give each source equal weight after averaging its eleven credits. Paired intervals resample sources. This measures sensitivity to a changed acceptance threshold on fixed mapped netlists. It cannot predict a timing-driven resynthesis or route for a new clock.

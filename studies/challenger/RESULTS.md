# Which part of the ALU optimizer helps?

The adaptive joint neural model saved **16.31% mapped cell area** on 99 synthetic instruction tables. A kernel ridge model saved 16.25% and a fixed set of three implementations saved 16.08%. The results support using measured implementation labels and allowing the carry logic to participate in the data output. They leave the advantage of a particular neural architecture over strong conventional predictors unresolved.

On the previously studied Amber A23 ALU, an independent neural model's first choice cut routed cell area by **23.45%** relative to the original under default ABC. A simple rule written after seeing this result selects the same circuit within three attempts. Amber is development evidence for the circuit, with limited evidence about the need for learning.

## The three-report comparison

Every method gets the same instruction table and up to three implementation reports. The complete panel has 60 construction slots. Each area reduction is relative to a conventional static Brent–Kung implementation measured separately. An infeasible reference, three timing misses or three choices that fail to reduce area score zero. All 99 references met timing. Every source remains in the average.

The comparison used 1,920 labeled graphs from 160 fitting sources and 648 from 36 tuning sources. Fitting the fixed triples used all 1,918 distinct graphs across 32 further sources. The three evaluation families differ from the three fitting families. The sources come from the project's synthetic training bank. This is an internal transfer experiment.

The table shows selected comparisons from the [full analysis of 37 methods](results/analysis.json). Differences are the primary model's percentage saving minus the comparator's, paired by source. The intervals use a 20,000-draw paired bootstrap. The win, tie and loss counts refer to the primary model. In particular, frequency of wins and average size of wins answer different questions.

| Comparator | Mean saving | Difference in points | 95% interval | Wins / ties / losses |
| --- | ---: | ---: | ---: | ---: |
| Joint neural model with feedback | 16.312% | 0 | — | 0 / 99 / 0 |
| Neural model with AIG features only, adaptive | 16.401% | −0.089 | [−0.434, 0.211] | 7 / 83 / 9 |
| Kernel ridge, adaptive | 16.246% | +0.066 | [−0.187, 0.328] | 13 / 72 / 14 |
| Linear ridge, adaptive | 16.228% | +0.085 | [−0.173, 0.346] | 17 / 69 / 13 |
| Independent neural ensemble, static | 16.217% | +0.095 | [−0.205, 0.425] | 14 / 69 / 16 |
| Best fixed triple on fitting data | 16.078% | +0.234 | [−0.109, 0.532] | 34 / 52 / 13 |
| Joint neural model, static | 16.051% | +0.261 | [0.029, 0.562] | 8 / 88 / 3 |
| Analytical blend, adaptive | 14.835% | +1.477 | [0.931, 2.074] | 46 / 48 / 5 |
| Three smallest AIGs | 14.687% | +1.626 | [0.997, 2.326] | 47 / 50 / 2 |
| Joint adaptive model restricted to 20 conventional slots | 13.675% | +2.637 | [1.890, 3.368] | 71 / 12 / 16 |
| Joint architecture trained with shuffled labels | 12.300% | +4.012 | [3.300, 4.724] | 80 / 12 / 7 |
| Historical three choices | 10.649% | +5.664 | [4.941, 6.372] | 94 / 1 / 4 |

The isolated implementation flow measured 1,956 distinct graph submissions across these sources. Identical AIGs could share a measurement. No policy saw a cost before choosing that graph. The joint model found a timing-clean improvement on every source. In 87 of its 99 winning programs the readout and the carry shared a cofactor implementation. Restricting selection to conventional slots also reduces the number of available choices, so this comparison alone cannot identify the effect of a particular Boolean transformation.

The attempt budget matters. With only its first submission, the joint model saved **13.98%**, versus **14.81%** for the first member of the fitted triple. The paired difference was −0.83 points [−1.49, −0.23]. The joint model won 18 cases and lost 24, with 57 ties. Both first choices met timing on 95 sources. With three submissions the joint model won more often than the fitted triple, giving an exact sign-test probability of 0.00309, or 0.0494 after Holm adjustment across 36 contrasts. The bootstrap interval for its mean advantage still includes zero. The sign test ignores the size of each change.

The static joint model and its adaptive version start with the same choice. They differ on 25 second choices and 50 third choices. The unordered set changes 38 times and the winning graph changes 11 times. They tie on 88 of 99 final scores. The two-sided exact sign test gives 0.227 on the remaining 11. Small differences among the top rows should be interpreted in light of ties, multiple comparisons and the limited range of task families.

The family mix also matters. The joint model saved 14.96% on the 37 borrow sources, 15.30% on the 19 bitclear sources and 17.93% on the 43 pass sources. Kernel ridge saved 14.46%, 15.27% and 18.21%, respectively. More than half the sample used 32-bit words. On those 53 sources both estimators saved about 18%.

The original shuffled joint model spent random numbers on label permutations before initializing the weights. We repeated the comparison with a separate generator for the same permutations. The [alignment record](results/matched/alignment.json) covers three seeds for each neural architecture. All six real-label fits reproduced every tensor and selected epoch of their frozen counterparts. The independent control at seed 5171 also reproduced the historical single-seed shuffle. Each paired run used the same initialization, training order, dropout random stream and epoch-selection rule. The selected epoch was free to differ between real and shuffled labels.

Storage varies considerably. The AIG-only network occupies 58,744 bytes. The three joint models occupy 220,208 bytes, linear ridge 17,992 bytes and kernel ridge 7,950,864 bytes. A matched number of implementation attempts does not equalize search time.

## Which part of the search used the labels?

The [crossed experiment](CROSSED.md) reevaluated 24 of the 99 parents. Four generators each created a population of 60 circuits by mutating an identical initial population. Each selector then received three reports on each population. The 16 method combinations shared 553 distinct maps. The [record](results/crossed.json.gz) contains each population and the choices. Entries are mean percentage area savings against the same source-specific reference.

| Generator | Joint selector | Linear selector | Analytical selector | Shuffled selector |
| --- | ---: | ---: | ---: | ---: |
| Joint | 14.76 | 14.55 | 12.42 | 12.90 |
| Linear | 14.55 | 14.17 | 12.48 | 12.71 |
| Analytical blend | 13.35 | 12.50 | 12.37 | 12.34 |
| Shuffled joint | 14.74 | 14.73 | 14.35 | 13.19 |

Keeping the joint selector and substituting the shuffled generator changed savings by only −0.02 points [−1.36, 1.34]. Keeping the joint generator and substituting the shuffled selector changed savings by −1.86 points [−3.27, −0.64]. In this sample the measured labels appear more useful in selection than in generation. The two roles can interact, and there are many comparisons. This trial used the original shuffle control, which permuted labels before initialization and advanced the random stream.

## Can a measurement error predict the next circuit?

The [forecast check](results/dense.json.gz) withheld two historical choices from the scoring set on each of the 32 fully measured fitting panels. The predictors trained on other sources. Across the remaining 1,854 graphs, giving the joint model those two reports changed its source-averaged relative area error from 4.01% to 3.99%, delay error from 7.18% to 7.23% and timing Brier loss from 0.03536 to 0.03629. Updating the area and delay channels separately yielded 3.97%, 7.19% and 0.03609. The full covariance update gave no consistent improvement in forecast accuracy here.

A separate [two-report experiment](PAIRING.md) used four-fold predictions and 21,120 directed training pairs. On 32 dense fitting panels it could replay 113,044 ordered pairs of distinct graphs. The [dense diagnostic](results/paired-dense.json.gz) averages over all first actions within a source before averaging over sources.

The [transfer test](results/paired-transfer.json.gz) used 48 additional synthetic sources and 789 measured graphs. Given a common first report, the directional model saved 16.50%, the same architecture trained with exchanged errors saved 16.39%, and the fixed rule saved 16.81%. The observed directional advantage over exchanged errors was +0.105 points with a 95% interval of [−0.359, 0.508]. Seven sources favored correct errors, four favored exchanged errors and 37 tied. When allowed to choose both submissions, the directional model saved 16.89% and the fixed rule saved 17.22%.

The six independently sampled targets per source gave a second check. The correct-error model had slightly lower mean absolute relative area error than its exchange control, 3.83% versus 3.92%. It had slightly higher delay error, 8.31% versus 8.27%, and timing Brier loss, 0.04781 versus 0.04722. These results give little reason to prefer the extra feedback model for this task.

## Did moving logic into the carry help?

The [state experiment](TRANSPORT.md) adds 40 generated variants to 20 common ancestors. Across 24 additional synthetic sources, the joint model acting as both generator and selector saved 14.73%. The same selector on the original fixed panel saved 15.15%. The joint guide selected generated circuits in just two of 72 submissions. One met timing and neither became the winning implementation. Removing the state constraints from the chosen programs left all 24 final scores unchanged.

Forcing all three choices to come from the new programs made the intervention measurable. The constrained circuits saved 7.02% versus 10.34% for their matched twins with the state constraints disabled. The paired difference was −3.32 points [−5.62, −1.21]. Eight sources favored the constraint, 15 favored removing it and one tied. This compares the particular submitted programs. A different state encoding or generator could change the outcome. The [record](results/transport.json.gz) contains 556 distinct maps used by the comparison and 59 additional maps for twins after the decisions.

## Does the processor panel transfer?

The [hybrid-panel study](HYBRID.md) introduced signed rows and Boolean bases on 24 further synthetic tables. No original predictor had seen measurements of these new programs. There were 597 measured AIGs. All comparisons used the same conventional reference on each source.

The independent neural ensemble saved 15.12% on the hybrid panel, versus 10.07% for the simple rule suggested by Amber. The paired difference was +5.05 points [2.79, 7.50], with 17 wins, four ties and three losses. This is evidence against using that one rule as a general substitute for selection. Other simple methods were competitive. The three smallest AIGs saved 14.75% and static kernel ridge saved 15.07%. The neural ensemble's differences from these two have intervals of [−1.01, 1.84] and [−0.81, 0.83] points, respectively.

On the original panel, the same ensemble saved 16.48% on these 24 tables. Switching to the processor panel changed its average by −1.36 points [−3.11, 0.30]. The [full record](results/hybrid.json.gz) includes the original and hybrid panels, forecasts' identities, each policy's own submissions, proofs, mapped costs and slacks.

## Development case on Amber A23

The same 60-slot hybrid panel contained 57 distinct AIGs. The methods together nominated 22 graphs. The independent neural ensemble's first proposal used the first orientation, a generate carry and a Brent–Kung topology. The decoder chose three masks from six valid bases. With the bit ordering in [response_basis.py](response_basis.py), masks 3, 6 and 10 represent the complemented signed second operand, operand XOR and the first operand. This lets the readout reuse logic from the transition.

| Design | Mapped area (µm²) | Mapped slack (ns) | Routed area (µm²) | Routed slack (ns) |
| --- | ---: | ---: | ---: | ---: |
| Original source | 641.858 | +0.215737 | 867.692 | +0.173216 |
| [Adaptive linear ridge choice](results/development/amber-numeric.json) | 458.584 | +0.161638 | 684.950 | +0.252759 |
| [Independent neural choice](results/development/amber-neural.json) | 443.954 | +0.329162 | 664.202 | +0.254184 |

The neural choice reduced default mapped area by 30.83% and routed cell area by 23.45%. Each matched route was repeated twice with the same resulting area and slack, zero reported routing violations and zero reported electrical violations. Verification included SAT, EQY, mapped equivalence, all output bits defined and 4,096 simulation vectors. These figures describe cell area on a fixed floorplan under the project flow. They do not establish production signoff or transfer to another processor.

The [post-hoc basis rule](results/basis-first.json) chooses slots 36, 38 and 40. Slot 40 is the same AIG and emitted RTL as the neural winner. The rule was specified after inspecting Amber and before measuring the separate synthetic hybrid comparison. Its agreement on Amber rules out attributing the circuit improvement to the neural network alone.

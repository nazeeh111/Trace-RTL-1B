# Out-of-repository continuation experiment

The [roster](roster.json) and [screen](README.md) precede source collection. This document, [executable plan](methods.py) and [serialized plan](plan.json) specify the comparison before obtaining the listed RTL. All learned proposals have already been fitted. Calibration data on synthetic relations and switches, earlier CPU panels, and the bundled smoke examples informed this research. They cannot validate this experiment. Report any experiment informed by these new measurements separately. There is no reinforcement learning update on these circuits.

## Claim and estimand

Use `path` as the single primary learned method. Test whether predicting the downstream consequences of an action improves *whole designs*. On unrestricted inputs the learned method must beat the complete synthesis portfolio, fixed search, smaller models and the coding agents. Compare the same search under `imitation`, `direct`, `noprior`, `placebo` and `randomtarget` to identify the marginal effects of training targets, reranking and conditional weights. Other arms are secondary. `plan` is the main secondary comparison for additional search with an allowance for transient growth. Never choose a primary method using test results.

Use the common [constraints and evidence rules](../../forge/evaluation/PROTOCOL.md). Let $S_i$ be the least area among timing-feasible, verified maps of the input under all eight recipes, conditional on completing every reference and a valid default. Let $A_{mi}$ be the best independently verified, timing-feasible candidate strictly improving the default in the three submissions from method $m$. Score

$$
g_{mi}=\begin{cases}
1-A_{mi}/S_i & \text{if both are verified and } A_{mi}<S_i,\\
0 & \text{otherwise}.
\end{cases}
$$

The primary outcome is the arithmetic mean over **all 16 listed CPU blocks**, including ineligible, duplicated, late, failed and unsupported cases. Report the analogous seven floating point and 20 EPFL outcomes separately. A missing run never earns credit. Distinguish pending comparisons from observed ties. Also report first submissions, the default alone and the three-recipe comparator (`abc`, `choices`, `twice`), area, slack, failures, fractions accepted and realized costs. The local deployment always retains the input without strict evidence.

Show paired win, tie and loss counts and mean differences against each comparator, including the best complete comparator. Report the five CPU repository means separately and leave-one-repository-out effects. Use the exact paired sign flip distribution on repository sums as a sensitivity analysis, respecting ties. Five clusters have very low resolution. Include the per-design envelope of the fixed algorithms as an additional, larger-budget diagnostic. No claim of a substantial learned advantage unless the full-panel advantage over the strongest baseline exceeds two percentage points, is positive on at least three CPU repositories and remains positive after deleting any one, includes a repeated routed advantage, and survives the causal controls. Treat this as a descriptive decision rule on a convenience sample. A win against a single mapping script or on narrow isolated windows is insufficient.

## Locked comparisons

The names below refer to the keys of `plan.json`. Rebuild every selected entry and check exact equality before evaluation. The `dev-` identifier distinguishes this separate study from the sealed primary benchmark.

| Question | Controlled methods |
|---|---|
| Do intervention costs teach the reranker? | `path` uses seed 757, `imitation` uses supervised labels on the same menus, `combined` uses both, `randomtarget` shuffles intervention prices within fit menus and `earlypath` fits fewer parents. `firstmove` and `forecast` score menus without the fitted reranker. |
| Does the sparse model matter? | `noprior` disables the conditional branch, `placebo` permutes it, `shufflefeatures` rotates six expert-dependent features within each state's fixed slate, and `path8` quantizes the sparse branch and reranker. The auxiliary joint model stays at training precision. Disabled experts leave shared features available. |
| What if we skip counterfactual prediction? | `direct` uses the larger compact joint network, `retention` its predecessor and `blend` a fixed mixture. `v2`, `int8v2`, `trunk`, `disabled`, `misroute` and `previous` vary the gate prior. |
| Do learned whole-word proposals matter? | Compare `plainpath` to `path`. Compare `wordcontrol`, `shuffledwords`, `nowords` and `downhill` to `v2`. `shuffleall` perturbs both stages. `classic` and `spectral` pair analytic proposals with fixed gate priors. `gatecontrol` changes the word stage of `classic`. |
| Do we need to expand the live frontier? | `plan` adds capped enumeration. Compare `prunedplan` which forbids retaining both operands during enumeration, and `flatplan` which assigns static cell priorities there. The original beam is retained in each. `downhill` instead constrains the separate word trajectory. Neither control rules out all possible uphill moves throughout the compiler. |
| Does learned ordering outperform strong search? | `fixedplan` and `staticplan` run the additional solver with analytic proposals ordered by cell or consumption cost. `quickplan` uses the direct joint policy. `altplan` replaces only the learned word constructor. `noplansparse`, `badplan`, `teachplan` and `plan8` give the corresponding removal, misrouting, imitation and quantized controls. |
| How do earlier methods compare? | `compiler`, `fixed`, `structural`, `trace`, `int8`, `unchanged`, `compact`, `q25`, `q35` and `editor` reuse the original sealed programs. The agents use local Qwen2.5-Coder-1.5B or Qwen3.5-2B in the fixed tool interface. They do not represent unrestricted frontier agents. |

New methods share an analytic host, 32 requested local sites, beam three and gate horizon seven. Additional enumeration allows at most 32,768 transitions per eligible request with at most eight live inputs, canonical topological ordering and independent truth-table replay. Learned priorities change the root order. A finite cap can truncate this search. Costs used for learning and internal search are approximations.

All methods have one thread, three submitted implementations, 180 cumulative proposal CPU seconds including children, and identical access to completed feedback. Count all attempts including duplicates, unchanged outputs, invalid edits and timeouts. A per-process timer supplements the frozen boundary check. Report overshoot, actual CPU, verification (standalone and executed), shared work and setup separately. Equal ceilings need not imply equal consumption. Never combine the winners of several arms and call that a single matched run.

## Physical reproduction

Use the same fixed Nangate45 typical library, 2 ns virtual clock, 0.1 ns input and output delays, 0.05 ns transition, 5 fF load and max-delay check across the experiment. Require definedness, interface equality, SAT and mapped checks, EQY, simulation and independent implementation repeats. Do not substitute a default specialization or translated shell for an upstream parameterized module.

For each strict mapped improvement selected at three slots, target repeated layouts of the original, strongest valid **mapped** recipe and selected RTL under the same floorplan and guarded OpenROAD repair. Use [the paired routing gate](../../forge/evaluation/route_panel.py). Require both comparisons to pass and both complete repeats to agree. Reuse only identical verified work with its input hashes and report actual and standalone cost. Use zero savings on missing evidence. Give the number of distinct layouts, area and worst slack. This does not rank the entire reference set by routed area. No hardware measurement, hold closure or silicon signoff is implied.

If resources limit the experiment, prioritize reference screens, the complete CPU panel with trained and fixed methods, counterfactual controls, compact and agent comparisons and their repeated routes before secondary arms and other panels. Publish unfinished rows. Do not substitute another circuit or tune a method using these measurements.

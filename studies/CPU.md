# What transferred to 25 processor blocks?

The frozen sparse policy `trace` saved **9.40%** mapped cell area relative to single-recipe synthesis. The strongest control without the sparse experts saved **9.57%** with the same search plan (`off`). Across the 17 directly comparable blocks, `trace` won five comparisons with `off`, lost six and tied six. Eight other blocks receive zero credit in both arms. This experiment finds useful verified rewrites and **no reliable advantage from activating the billion-parameter component**.

The [protocol](../forge/evaluation/PROTOCOL.md) identifies `trace` as primary. These are the [original frozen programs](../forge/evaluation/schedule.py) on [the independent collection](README.md). Subsequent development using any of these blocks counts as development. The objects under test are specific normalized combinational instances, including CPU decode, arithmetic, memory and control logic. No result establishes equivalence for a complete processor.

## Methods and results

All savings are arithmetic means of per-block percentages with a denominator of 25, including unsupported inputs and failed standard baselines. Two inputs failed the clock, reset or test-port screen. Another six lacked an eligible baseline. A method has three proposal slots, including failures, and a cumulative 180 CPU seconds per block for generation. The local general editing agent is `editor`. Two constrained agents use Qwen2.5-Coder-1.5B (`q25`) and Qwen3.5-2B (`q35`). The [program definitions](../forge/evaluation/PROTOCOL.md#programs-and-budgets) give their permitted actions. This tests these specific agent interfaces.

The default ABC recipe, best three recipes and best eight valid recipes saved 0%, 5.338% and 6.844% relative to default. The first and search columns use that same denominator. The signed column instead divides by the best of eight on each comparable design and charges losses. If a deployment retains the stronger incumbent on every loss, the resulting positive-only score is shown separately. W/L/T uses the 17 comparable cases against eight. Slack is the minimum in ns for the search results. The last columns are generation and standalone verification CPU seconds, including charges for work shared between arms. They exclude setup and interrupted processes.

| Program | First % | Search % | Signed vs eight % | Positive only % | W/L/T | Slack | Generate | Verify |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `compose` | 6.419 | 10.650 | 3.977 | 5.720 | 12/5/0 | 0.1674 | 1314.6 | 2676.3 |
| `cells-fixed` | 6.551 | 9.708 | 2.485 | 5.362 | 12/5/0 | 0.3295 | 1241.0 | 2285.0 |
| `greedy` | 6.620 | 9.688 | 2.487 | 5.450 | 10/7/0 | 0.1674 | 1146.4 | 2711.3 |
| `unchanged` | 6.155 | 9.634 | 2.510 | 5.144 | 10/7/0 | 0.1414 | 877.5 | 2745.1 |
| `off` | 6.155 | 9.566 | 2.449 | 5.123 | 10/7/0 | 0.1522 | 867.5 | 2699.2 |
| `movement-off` | 6.367 | 9.524 | 2.409 | 5.205 | 9/8/0 | 0.1674 | 928.8 | 2717.1 |
| `shuffle` | 6.522 | 9.520 | 2.393 | 5.134 | 10/7/0 | 0.1674 | 1010.1 | 2720.3 |
| `thirtytwo` | 6.597 | 9.508 | 2.418 | 5.061 | 9/8/0 | 0.1674 | 925.6 | 2717.1 |
| `forecast` | 6.606 | 9.491 | 2.398 | 5.057 | 8/9/0 | 0.2222 | 876.7 | 2718.7 |
| `repair` | 6.471 | 9.469 | 2.373 | 5.056 | 8/9/0 | 0.1522 | 877.9 | 2684.7 |
| `sparse` | 6.247 | 9.456 | 2.351 | 4.944 | 9/8/0 | 0.1414 | 1011.3 | 2747.2 |
| `one` | 5.938 | 9.444 | 2.332 | 4.988 | 9/8/0 | 0.1522 | 903.7 | 2695.2 |
| `trace` | 6.247 | 9.402 | 2.286 | 5.009 | 9/8/0 | 0.1674 | 992.2 | 2779.8 |
| `retrained` | 5.411 | 9.395 | 2.262 | 4.950 | 9/8/0 | 0.1522 | 961.8 | 2566.5 |
| `movement` | 6.175 | 9.389 | 2.266 | 4.964 | 8/9/0 | 0.1674 | 1110.5 | 2698.2 |
| `masked` | 6.555 | 9.367 | 2.248 | 4.898 | 8/9/0 | 0.2222 | 990.1 | 2696.7 |
| `arbiter` | 6.443 | 9.355 | 2.217 | 4.976 | 8/9/0 | 0.1611 | 1099.7 | 2667.9 |
| `lookahead` | 5.807 | 9.348 | 2.180 | 5.012 | 9/8/0 | 0.1022 | 895.6 | 2758.2 |
| `compact` | 5.890 | 9.297 | 2.139 | 4.992 | 9/8/0 | 0.3299 | 833.5 | 2693.9 |
| `int8` | 5.445 | 9.231 | 2.015 | 5.067 | 8/8/1 | 0.1674 | 1340.6 | 2708.5 |
| `fixed` | 5.695 | 9.225 | 1.933 | 5.002 | 10/7/0 | 0.1860 | 636.9 | 2353.5 |
| `operand` | 5.103 | 8.970 | 1.737 | 4.913 | 9/8/0 | 0.1522 | 864.3 | 2566.8 |
| `cells` | 5.193 | 8.201 | 0.859 | 4.564 | 9/8/0 | 0.1674 | 1623.1 | 2236.6 |
| `ignore` | 5.293 | 6.540 | -0.837 | 2.723 | 8/9/0 | 0.1022 | 696.4 | 2963.2 |
| `online` | 5.293 | 6.447 | -0.918 | 2.628 | 7/10/0 | 0.3295 | 696.4 | 2954.6 |
| `proof-random` | 1.903 | 5.649 | -1.588 | 2.052 | 7/10/0 | 0.0010 | 328.1 | 2451.7 |
| `proof-counterexample` | 2.320 | 5.641 | -1.603 | 2.113 | 7/10/0 | 0.0010 | 568.1 | 2422.2 |
| `proof-local` | 2.228 | 5.361 | -1.906 | 2.021 | 7/10/0 | 0.0010 | 352.5 | 2339.6 |
| `proof-change` | 2.404 | 5.124 | -2.226 | 1.848 | 7/10/0 | 0.0010 | 572.5 | 2381.5 |
| `q25` | 5.021 | 5.021 | -2.226 | 1.399 | 6/10/1 | 0.1875 | 1303.8 | 899.4 |
| `q35` | 1.949 | 4.665 | -2.672 | 1.630 | 5/12/0 | 0.2229 | 1485.8 | 2895.0 |
| `compiler` | 3.469 | 3.808 | -3.958 | 0.956 | 6/11/0 | 0.2706 | 39.1 | 2325.4 |
| `structural` | 2.016 | 2.093 | -6.052 | 0.109 | 3/14/0 | 0.2171 | 128.2 | 2772.5 |
| `editor` | 1.702 | 1.702 | -6.639 | 0.871 | 4/13/0 | 0.2173 | 1747.7 | 1480.3 |

## What caused the gains?

* **Search and components.** `compose` had the highest mean of 34 programs. It changes both the writer and the site order. Its advantage over `greedy` was 0.962 percentage points, with a paired repository-bootstrap interval of [−0.120, 1.970]. This is exploratory selection across programs. It cannot isolate the effect of any one model.
* **Feedback.** Counterexample-guided search lost 0.008 percentage points to random observations [−0.173, 0.301]. Online implementation feedback lost 0.093 points to ignoring it [−0.392, 0.067]. These are search-time interventions with frozen weights. They do not estimate the benefit of training on new feedback.
* **Sampling uncertainty.** The primary estimate has a 95% repository-bootstrap interval of [2.70%, 14.27%]. Omitting a repository yields 5.00% to 11.19%. The paired differences in percentage points of savings against default are −0.164 [−0.644, 0.070] against `off`, +0.177 [−1.959, 1.512] against `fixed`, +2.558 [−0.996, 4.785] against eight and +7.699 [1.392, 13.116] against `editor`. Each resample keeps repositories together. With eight clusters and many comparisons these intervals are descriptive.
* **Area weighting.** Summing the 17 eligible default areas gives 13,966.330 µm². The primary method returned 11,557.700 µm², a 17.25% area-weighted reduction. This places greater weight on larger blocks and is secondary to the per-block result.

## Verification and accounting

The measurements use the typical Nangate45 library and 2 ns benchmark with fixed I/O constraints. A submitted change has to pass source and implementation equivalence, definedness, EQY, simulation, timing and strict area checks including independent replay. Failures retain the original. The measurements here are **mapped estimates**. Extracted post-route measurements and silicon results cannot be inferred from this table.

The 24 recorded sessions used 81,309.74 CPU seconds and zero GPU seconds. The [separate overrun ledger](overruns.json) records more than 143 additional CPU hours in the first interrupted process alone. The affected search returned no accepted proposal. The [timer correction](README.md#search-interruption-and-cost-correction) retains the original generation limit. Do not use the sum of the two CPU columns as total resource use.

## Recheck

The [compressed records](receipts/cpu-mapped.json.gz) contain 2,817 entries, SHA-256 `a41737a409497382c8182a9616726f771a7efc63736392080670a3fcb5bbe6cd`. They exclude processor source code. Run this from the project root to validate records, exercise tamper checks and reconstruct the paired comparisons, costs, status counts, bootstrap intervals and sensitivity results.

```sh
python3 studies/scorecards.py cpu --test --output cpu-report.json
```

This audit checks saved evidence. To execute the tools again, follow the [reconstruction and evaluation recipe](README.md#reproduction) with the pinned inputs, libraries and models. [Two clean replays](README.md#clean-checkout-replays) include a separate verifier invocation.

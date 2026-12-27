# Learning the meaning of an intermediate wire

A scan here is an acyclic combinational circuit. At each boundary, merge input histories exactly when the same tuple of unreported output functions remains. [Decision diagrams](residual_states.py) establish this property for every primary input assignment. Emit each output as soon as possible. There are no new registers, legal-input assumptions or changes to reset behavior.

Now make an implementation decision. What should each bit between two stages mean? A bit can name any subset of the reachable histories. For states $i,j$, demand $\sum_b [b(i)\ne b(j)]\ge 1$. This permits redundant codes and reusing overlapping predicates. All downstream logic is correct on the image of its encoder. A full-output equivalence check guards the composition.

[Training](fit_coordinates.py) starts from random weights. A [graph network](predictor.py) sends demand for distinctions backward across stage boundaries and evidence for cheap implementations forward. It predicts predicate scores from the relation. A [layered dynamic program](oracle.py) supplies labels for today's cost and the cheapest continuation, restricted to sampled code sets and a structural decoder cost. The network can choose a combination absent from this teacher. No implementation result from the current parent is visible before the proposal set is sealed.

## The baseline changed the conclusion

[Generators](machines.py) assign ten families to training, three to selection and three to transfer, then deduplicate normalized relations before variants. There are 3,728, 250 and 100 parents respectively. All numbers below are on selection. The first 64 recur in the larger panel. These are original synthetic functions.

* With 32 proposals per parent and the first decoder, the small continuation model saves 6.80% against analytical search on 64 cases. Local features alone save 10.76%. Both pick by structural cost before measurement.
* [An improved classical constructor](supply.py) implements all available predicates together. It charges only the additional gates relative to the mandatory outputs and bits already selected. Against this stronger one-pass rule the same small model saves 0.96% on 64 cases with 17 wins, 16 losses and 31 ties.
* On all 250 cases the effect reverses. The small model loses 0.34% on average, with 71 wins and 76 losses. Training the larger network on 2,048 parents gives a loss of 0.40%, with 85 wins and 89 losses. Scaling this signal alone did not produce a reliable advantage.

Savings are the equal-parent mean of $100(1-A_{\rm method}/A_{\rm analytic})$ on pairs with nonnegative max-delay slack. The reports give both valid counts and summed areas. They include regressions. [Remapping](evaluate_states.py) uses the shared Nangate45 ABC and static timing flow. The exact decision diagram check includes constant outputs, which the fast mapping label projects out for all implementations. These are mapping estimates. No deployment or routed improvement is claimed.

## Reproduction

Start at the repository root with the [local study toolchain](../cover/README.md), PyTorch and a C++17 compiler. Keep thread counts at one and use the pinned Liberty file. For a quick check of the published networks, programs, graph hashes and proof obligations run

```bash
make -C studies/transducer check
python3 studies/transducer/release.py --graphs
```

[The full recipe](reproduce.sh) regenerates the data, trains ten networks, checks the initial, FP32 and INT8 exports, and compares new proposals and measurements against the published receipts. SQLite jobs can resume in the same output directory. CPU times and peak memory are measurements and can differ. The panels share identical proposals across methods when possible, so the total cost for collecting labels differs from the sum of independent runs.

```bash
bash studies/transducer/reproduce.sh scratch/state-codes
```

[The transfer protocol](transfer.json) fixes the generator, weights, proposal and measurement code, budget and seed. The primary comparison is one-pass future prices against one-pass classical incremental accounting. The 32-slot search is a separate comparison using the earlier decoder. The controls include random initialization, immediate-cost training, shuffled supervision and INT8 inference. Their CPU times can differ at the same proposal limit. None of these specialized networks is the sparse billion-parameter checkpoint.


## Frozen transfer results

The [registered commit](https://github.com/nazeeh111/Trace-RTL-1B/commit/c27f08dca25290431fcd8922247ed83fb0402903) preceded evaluation of the 100 transfer functions. The [receipts](results/transfer.json.gz) cover 1,104 distinct graphs counted within parent. Every parent passed decision-diagram verification. All mapping calls returned, with timing misses below. The run took 547.74 CPU seconds, including 342.01 for shared mapping and timing. No GPU time was used.

| Generator | On time / 100 | Paired | Mean saving | Wins / losses / ties | Mean slack change, ns | Proposal CPU s |
|---|---:|---:|---:|---:|---:|---:|
| Incremental classical reference | 98 | 98 | 0 | 0 / 0 / 98 | 0 | 3.54 |
| **Registered continuation model** | 97 | 97 | **0.93%** | 36 / 25 / 36 | +0.0162 | 4.78 |
| INT8 | 97 | 97 | 0.05% | 34 / 28 / 35 | +0.0166 | 5.32 |
| Random initialization | 91 | 91 | −8.84% | 24 / 43 / 24 | −0.0388 | 4.35 |
| Immediate cost | 96 | 96 | −2.27% | 38 / 35 / 23 | +0.0158 | 4.46 |
| Smaller continuation model | 97 | 97 | 0.91% | 36 / 17 / 44 | −0.0037 | 3.83 |
| Shuffled supervision | 96 | 96 | −5.04% | 34 / 40 / 22 | −0.0215 | 4.08 |
| Additive continuation prices | 99 | 98 | 1.65% | 38 / 22 / 38 | +0.0153 | 3.87 |

Each row uses the intersection of its timing-clean cases with the reference. The primary paired median was zero. The descriptive two-sided sign test gives $p=0.200$ if the 61 non-ties are independent. With only three generator families this assumption is uncertain. The family means were +1.524% on 40 choice cases, +0.703% on 37 relation cases and +0.172% on 20 status cases. Nineteen status cases tied. The larger model beat its initialization by 7.53% on 91 clean pairs and immediate-cost training by 1.95% on 96. The additive continuation arm is secondary.

The earlier decoder with 32 slots gave +2.82% for the continuation model against the earlier analytical search on 92 clean pairs, with 36 wins, 14 losses and 42 ties. Both met timing on 94 cases individually. Proposal CPU was 18.96 versus 17.52 seconds. **Against the improved one-pass classical constructor, that neural search lost 14.50%** on 93 comparable cases. A wider search does not compensate for the decoder difference.

Only 69 original synthetic implementations met timing. To retain the denominator, also score each generator relative to the unoptimized synthetic source, assigning zero when either failed timing or the candidate was larger. Across all 100, the registered model saved 41.102% by that diagnostic and the incremental reference 40.803%. Most of this improvement is available without learning. This baseline is a deliberately simple encoding. None of these percentages compares with the strongest mapped or routed processor implementation. The experiment does not enable automatic replacement.

Run the following for the paired statistics and full reconstruction of these graphs.

```bash
python3 studies/transducer/summary.py
python3 studies/transducer/release.py --graphs --panels transfer45
```

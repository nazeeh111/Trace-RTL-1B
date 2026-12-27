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


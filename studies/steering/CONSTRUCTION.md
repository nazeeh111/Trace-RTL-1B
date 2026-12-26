# Learning new implementations of shared control logic

This experiment asks whether an optimizer can invent a reusable intermediate operation by predicting missing or permuted rows of a data movement table. We compare the resulting **circuits**, including the wiring to recover the exact specified output. We also check a weaker question about predicting the hidden rows. Performance on that prediction problem turns out to be a poor guide to final area.

## What the model writes

The input table $T$ maps each control word to a vector of signed input literals and constants. An entry is data-dependent even though it takes only a few bytes to describe. A proposed construction must work for every input to every lane. The original [split](tablegen.py) assigns entire generators to partitions before creating variants and checks fingerprints across the partitions. Training uses up to 1,392 specification parents. The results below use the 140 development parents from three families. All three influenced method development. The 224 transfer parents stay outside the experiment.

* [Link prediction](pretrain_links.py) uses generated pairs of hidden wire substitutions. The network reconstructs partners and bypasses without the original row order. Its INT8 accuracy is 74.33%. Removing contextual message passing gives 56.27%.
* [Permutation learning](transport.py) scores all source and destination pairs. Messages pass between possible matches when flipping the same residual control bit. A bipartite matching constructs a bijection. The decoder inserts real gates for the new address function and solves the residual table. [The teacher](swap_search.py) retains the ancestry of proposals so we can inspect intermediate cost increases.
* [Completion and repair](analog.py) predicts a latent table $H$ from partially masked entries and then realizes the difference between $T$ and $H$. For each output lane a mux applies an explicit exception whenever the latent symbol differs from the required one. Exact table replay rejects any remaining discrepancy. The predictor gets 7,634 of 9,495 masked decisions right, compared with 5,446 using only local features.
* [Address reassignment](address.py) moves every occurrence of a selected word at once. [Cell prediction](cell_model.py) tries to anticipate the type and count of mapped cells from a candidate network. The release includes the controls and failed approaches. Cell prediction gave 5.42% mean selection regret on the saved development pools, above the sequence model's 4.28%.

All of these networks were trained locally. They are small components. The separate [sparse Transformer](../expert/SPARSE2.md) can supply gate-level proposals alongside them.

## Which savings survive mapping?

Each arm receives one external implementation slot per parent after its internal search. The table uses the same Nangate45 mapping and 2 ns timing screen for every method. A late or larger candidate falls back to the fixed-axis solution. Let $a_i$ denote that reference area. For timing-feasible candidate area $c_i$ use $b_i=\min(a_i,c_i)$. If a candidate misses timing set $b_i=a_i$. Report the arithmetic mean of $1-b_i/a_i$. This diagnostic measures isolated mapping. An area decrease is insufficient for the public optimizer to accept an RTL change.

| Experiment | Mean area saved | Proposal CPU s over 140 parents |
|---|---:|---:|
| Recode then solve | 4.58% | 26.67 |
| Learned permutation | 1.21% | 16.16 |
| Completion, untrained | 5.43% | 23.99 |
| Completion, shuffled | 8.41% | 28.19 |
| Completion, trained | 11.86% | 25.83 |
| Completion, strongest analytic rule | 11.95% | 17.65 |

The learned completion wins 16 and loses one against shuffled predictions. Against the strongest analytic rule it has **zero wins, two losses and 138 ties**. The paired difference is −0.088 percentage points with a descriptive family bootstrap interval from −0.300 to 0.000. Three families and extensive model selection make this interval exploratory. External slots match, CPU time varies. [Full comparisons](results/constructor-check.json) include the denominators, timings and both definitions of relative area.

### Searching through increases

Each [paired run](barriers.py) compares the same 685 combinations of design and pivot. It gives each search 62,520 distinct trials in total. An increase is a rise in the provisional score along the selected path. The experiment does not establish a rise in physical area.

| Seed | Unrestricted wins / losses | Winning paths with an increase | Total decrease, unrestricted | Total decrease, monotone |
|---:|---:|---:|---:|---:|
| 725 | 32 / 44 | 5 | 8,442 | 9,487 |
| 1987 | 30 / 36 | 4 | 9,146 | 9,950 |
| 6131 | 31 / 41 | 4 | 8,500 | 11,217 |

An occasional successful path can mask a population loss. The monotone restriction gives a larger total score decrease for each seed. The [ancestry receipts](results/barriers.json.gz) preserve the selected intermediate permutations and scores.

### A new circuit and a selection effect

The INT8 transport policy proposed 382 assignments absent from the corresponding sampled teacher pools. Fourteen of the 685 decisions beat their teacher's provisional best, across eight parents. [Remapping those fourteen](results/show31.json.gz) found eleven wins against the corresponding teacher and two timing failures. Only **one** beat every measured comparator in that follow-up. This procedure selects on observed success. The full 140-parent comparison above is the test of the decision rule.

For `permute` instance 29 at pivot 1, the predicted permutation is $(7,5,6,4,0,1,2,3)$. On three residual control bits $(a,b,c)$ in decreasing significance this represents $(1,\lnot c,\lnot b)$ when $a=0$ and $(0,b,c)$ when $a=1$. The network therefore discovered a conditional exchange and inversion in that search space. It is possible that other synthesis methods already implement this function. The isolated area is 102.942 µm² with +1.364332 ns slack. Affine recoding gives 109.060 µm² and +1.484202 ns. These are mapped estimates, and this example gives no evidence of generalization by itself.

## Reproduction

From the root, use the [pinned environment](../../forge/README.md), set `LIB` and use a dedicated scratch directory. The first command checks the published tables and hashes. The second rebuilds the synthetic training data, retrains all included models, replays checkpoint interruptions, remaps the held-out development constructions and compares all four weight files for every training run. Mapping can take several hours. The source table, search plans and training checkpoints are regenerated separately.

```sh
python3 studies/audits/constructor_check.py --weights
bash studies/steering/reproduce_constructors.sh "$scratch"
```

To exercise the combined experimental interface, install the V2 expert shards as described in [the sparse model recipe](../expert/SPARSE2.md). Use a new directory per call. Supply the contract only if all its conditions apply. The audit must succeed against the reference mappings. The [local CLI](compose_rtl.py) also offers a `--route` argument for matched implementation checks. For this stronger check supply the same verified platform directory on both calls. Without it the local contract covers mapping and static timing only.

```sh
make -C studies
python3 studies/steering/compose_rtl.py "$src" "$top" "$scratch/proposal" \
  --mode trained --model quantized --nangate45-2ns
python3 studies/steering/compose_rtl.py "$src" "$top" "$scratch/recheck" \
  --replay "$scratch/proposal" --nangate45-2ns
```

Only replay an accepted design. Deployment requires agreement of both reports and the emitted bytes. Unsupported sequential logic, missing constraints or incomplete evidence must leave the source unchanged. See the [supported input and clock contract](README.md).

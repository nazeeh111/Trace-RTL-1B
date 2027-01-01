# Does routed feedback change which circuit we should build?

[Locked predictions](results/foundry/grid100.json) · [Checkpoints](results/foundry/ref94) · [Inputs](results/foundry/grid-inputs.npz) · [128 measurements](results/foundry/native16.json.gz) · [Audit](native_audit.py)

On these internal synthetic datapaths, the model using routed feedback had a small first-choice edge over the mapped model under the route-only criterion. The difference changed sign when timing had to pass at both stages. Sorting by AND count won at three submissions. These data give no reliable advantage for learning from a small set of routes.

## What was measured

Each of 16 parents contributes eight candidate graphs from the same factorial design. The first address is the unchanged reference. The study used one implementation per graph, a shared floorplan side within each parent, a 2 ns virtual clock, Nangate45, OpenROAD native repair at 0.40 target density and extracted timing. The [flow](../duplex/native_grid.py) used ordinary repair with targeted repair disabled. The receipts include mapped and routed equivalence flags, hashes for design and extraction files, area, slack and costs. They record 12,156.64 CPU seconds across the 128 implementations, with no GPU. The total excludes generating candidates, model fitting and the earlier calibration set. No chip measurements were made.

The [orderings](afterward.py) were fixed before aggregate scoring. Routing was already under way and partial logs were available. This is an internal diagnostic with one physical implementation per candidate. It cannot authorize a deployment. The previous 16 parents were separate from this panel and included 12 calibration examples. Of the new 16, twelve had contributed to earlier fitting on mapping labels. Four were held out from both stages. There are six broad families. None of these observations is a held-out processor trial.

Of 128 candidates, 114 met mapped timing, 123 met routed timing and 114 met both. All five routed timing misses had negative slack and no reported electrical or routing violation. Nine candidates that were late at mapping passed after routing. In nine of the 16 groups, the smallest on-time mapping selected a worse routed outcome than the best eligible physical choice. This count compares a deterministic mapped choice to an eight-address hindsight optimum.

## First proposal and search

For parent $i$, let $A_{ij}$ be routed area at address $j$ and $E_{ij}$ its eligibility. The gain credited at budget $k$ from a fixed ordering $s$ is

$$
g_i(k) = 100 \max_{j\in s_{1:k}} \mathbf{1}\{E_{i0} \land E_{ij}\}
\max\left(0,1-\frac{A_{ij}}{A_{i0}}\right).
$$

We average across seeds within each parent and then across every parent. Failed, ineligible and losing proposals earn zero. Route eligibility requires successful repair and verification, nonnegative extracted slack, zero reported electrical violations and zero routing violations. The additional strict analysis also requires nonnegative mapped slack. Neither analysis replaces the independent repeat required by the optimizer.

| Ranking | Route, first | Route, three | Both, first | Both, three |
|---|---:|---:|---:|---:|
| Paired, routed feedback | 5.775% | 6.745% | 4.440% | 6.599% |
| Paired, mapping only | 5.676% | 6.590% | 5.676% | 6.520% |
| Paired, shuffled routed labels | 4.141% | 5.485% | 3.863% | 5.158% |
| Pointwise, routed feedback | 5.516% | 6.734% | 5.071% | 6.622% |
| AND count | 4.994% | 7.529% | 4.690% | 7.029% |
| Hindsight best of all eight | 8.479% | 8.479% | 7.735% | 7.735% |

The [paired objective](refinement.py) combines 70% within-parent error contrasts with 30% pointwise error. The pointwise ablation drops the contrasts. Routed calibration fits log residuals with regularized linear regression on learned features. Shuffling permutes routed targets within each calibration parent. Three seeds, two loss functions and five calibration choices give 30 learned orderings. Four preexisting estimators and AND count complete the 35. The table uses the five named comparisons fixed in the prediction file. The full output reports every method. For example, the alternative absolute calibration on paired features obtained 5.977% on the first proposal with route eligibility. Choosing that variant from this result would reuse the evaluation labels.

The first-choice paired difference between routed and mapping-only feedback was +0.099 percentage points with a descriptive 95% paired bootstrap interval of [−0.81, +0.94]. Two parents improved and three regressed. Against AND count the difference was +0.780 [−1.21, +3.13] at one and −0.784 [−1.98, +0.13] at three. Against shuffled labels it was +1.633 [+0.41, +2.91] at one. With both timing checks the latter interval includes zero. These are 10,000 parent resamples after seed averaging with no multiple-comparison correction. The audit also reports how the mean changes when leaving out one family at a time.

Among the four parents held out from both stages, route-only gains for paired routed feedback were 10.459% at one and 12.135% at three. Mapping-only feedback scored 10.782% and 11.935%. AND count scored 8.756% and 14.585%. With both timing checks, paired routed feedback fell to 5.118% at one. Four correlated tasks provide little precision.

## Reproduce

From the repository root, use Python with the dependencies of the [training pipeline](README.md). The first command needs only the Python standard library. The second reads the released inputs and verifies numerical outputs against the fixed ranking hashes **before** opening any outcomes. It then computes the original metrics and cross-checks every first and best-of-three score with a separate implementation. Use a fresh output directory.

```sh
tmp=$(mktemp -d)
python3 studies/foundry/native_audit.py --output "$tmp/audit.json"
python3 studies/foundry/price_replay.py --output "$tmp/regenerated.json"
cmp "$tmp/audit.json" "$tmp/regenerated.json"
```

The canonical score digest is `802e72e1444bc7b9468a0e7d2a1dd16a5154dd17bc80789c573a7cced7d786f4`. This replay verifies the stored evidence and predictions. It does not regenerate the routes. The circuit and placement stages are implemented in [crossing](../duplex/crossing.py), [graph features](../duplex/lanes.py), [implementation](../duplex/silhouette.py) and [the sampling procedure](../duplex/native_grid.py).

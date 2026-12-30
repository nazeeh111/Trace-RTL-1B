# What predicts a useful construction?

The [fitting observations](results/interventions.json.gz) support two
different tests. A local predictor can choose the next gate immediately.
It can also choose **which gate deserves a second implementation** and
use a structural check before adopting the new branch. The difference
matters in this data.

## Predicting the next gate directly

Of 8,570 unordered pairs, 5,848 have unequal mapped areas and enter
the [direction test](results/validation.json). The pairs include
rival against rival as well as each rival against its factual action.
A tied prediction earns half credit. Each
prediction is made by a model that was fitted without the generator in
question. The hand fee is available to every method.

| Action price | Correct direction | Mean area saved per decision |
|---|---:|---:|
| Hand fee | 55.96% | 0.000 |
| Hand fee with joint bypass discount | 55.93% | 0.002 |
| Neural adjustment trained on mapped area | 55.16% | 0.010 |
| Same fit with error features masked | 56.04% | 0.036 |
| Same architecture with shuffled area labels | 50.68% | −0.107 |
| Same architecture trained on analytical cover | 56.71% | 0.057 |
| Analytical cover with error features masked | 57.19% | 0.064 |

Area savings use the least expensive predicted option at each of 2,880
states, including the original action as an option. The reference is
the program obtained by keeping the hand action. Choosing by true
mapped area would save 1.026 units per decision. The physical fit recovers
little of that opportunity. Its directional accuracy is slightly below
the hand fee. Three decisions share each underlying controller.

## Choosing where to spend one extra implementation

The [query check](results/query-decisions.json) considers up to six rival
gates from three states of the same hand walk. For every fitting parent
choose one of the rivals, complete the rest of its circuit by the same
deterministic rule, and admit it only if the AIG uses fewer AND nodes.
This check is reproducible from the recorded branches. No physical
measurement enters the nomination or admission at prediction time.

| Nomination rule | Admitted | Less area | More area | Mean area saved |
|---|---:|---:|---:|---:|
| Closest hand fee | 221 | 120 | 67 | 0.234 |
| Large problem with small fee gap | 272 | 159 | 81 | 0.328 |
| Joint bypass discount | 213 | 115 | 66 | 0.227 |
| Query trained on mapped area | 290 | 169 | 91 | 0.415 |
| Same fit with error features masked | 307 | 165 | 109 | 0.351 |
| Query with shuffled area labels | 232 | 136 | 75 | 0.266 |
| Query trained on analytical cover | 307 | 175 | 94 | 0.332 |
| Query trained on changes after admission | 292 | 162 | 106 | 0.336 |
| Same after-admission fit with errors masked | 301 | 158 | 109 | 0.294 |

All 960 parents contribute to each mean, including unchanged circuits.
Gains are signed in Liberty area units. The query trained on mapped
area saves 0.087 more than the fixed large-problem rule on average.
The two choose the same question on 282 parents. After admission their
results split 134 wins, 125 losses and 701 ties for the network.
The neural gain is positive in seven of the ten fitting families and
largest on `reservoir`. Removing its error inputs costs 0.063 on average.

The admission rule itself does important work. Forcing every nomination
from that same network without checking node count would **increase**
mean area by 0.015. An oracle that can inspect all alternative mapped
areas, followed by the same node-count admission, saves 1.206. That
oracle can still lose when every rival is poor.

The 0.415 result belongs to the ungated model with all channels,
called `policy` in the transfer study. The development election chose
the masked, gated variant. Its score here is 0.294, below the impact
rule's 0.328 and below the masked, gated analytical control's 0.360.
The selection used whole-controller results on different generators.
It would be misleading to attribute the strongest local diagnostic to
the elected model.

## What this comparison can establish

These five folds use disjoint generator families for fitting and
prediction within each fold. Cross-fold training sets overlap. We used
the diagnostics to develop the writer. They provide a reason to study
the second mechanism in a whole-controller comparison. They cannot
establish performance on new generators. The [transfer study](README.md)
uses a separate panel and the full writer, which has many more decision
states available at each walk.

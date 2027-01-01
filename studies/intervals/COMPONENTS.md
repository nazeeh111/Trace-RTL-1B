# Separating area and delay predictions

The [source and ranking comparison](CROSSOVER.md) switches both
predictions together. This follow-up switches just one of them at a
time. It asks if a learned delay term can reduce timing misses when
the area rule still ranks smaller pre-mapping circuits first.
It was [planned](COMPONENTS_PLAN.md) after seeing the unrestricted
results and before reviewing the completed grouped trial. Both are
development studies. The conclusions are exploratory.

## Unrestricted proposals

The [96-parent results](crosses/rewire-parts.json) show that **changing
the delay prediction alone recovered zero timing misses** on the
generated sets. Changing the area prediction alone recovered eleven
and introduced none. Switching to the full neural score recovered
eleven overall, with one new miss and one recovery relative to using
the neural area term alone.

| Rule on generated proposals | On time | Graphs changed from SS | Recovered / new misses versus SS | Mean full area saved versus SS |
|---|---:|---:|---:|---:|
| SS | 76 | 0 | 0 / 0 | 0 |
| SN | 76 | 4 | 0 / 0 | +0.208 |
| NS | 87 | 28 | 11 / 0 | +1.125 |
| NN | 87 | 28 | 11 / 0 | +1.108 |

On the generated sets the average contribution to timing success
was +11.458 percentage points [5.729, 18.229] for changing area and
0.000 [−1.563, 1.563] for changing delay. The corresponding contributions
to feasible gain over the common reference were +0.526 [−0.022, 1.190]
and +0.014 [−0.094, 0.136]. In the main SN versus SS comparison the
direct area advantage came entirely from one parent. There were 75
ties on other on-time pairs. The two emitted-Verilog parents yielded
identical choices for all four rules.

This effect depended on the proposal set. NS versus SS recovered
seven misses without introducing any on the learned-price mirror
sets. On the analytic sets it introduced four and recovered none.
The original analytic control met timing 91 times. Using NS on the
generated sets gave six misses and two recoveries against that
control and saved +0.543 [−2.480, 3.486] library units on average.
The hand-price comparison also exposes sensitivity to calibration.
On the generated sets, switching only the hand delay term to the
neural estimate introduced ten misses. Switching only hand area
to the neural estimate recovered three.

The conservative first decision charge including both preceding
passes was 10.604 CPU seconds on average and 13.888 at maximum after
imports. The additional pass added 0.029 seconds on average.

## What changes

Each source submits up to three fixed graphs. The cost functions
provide an area and a delay estimate for every submitted graph.
Write S for the scaled pre-mapping gate count and depth, H for the
analytic hand-price model and N for the neural network. The first
letter in each rule selects the area model and the second selects
the delay model. SN therefore uses the actual gate count and the
neural delay estimate. All seven rules use the same log-area plus
timing penalty. The original order resolves ties at tolerance 1e−10.

The [selection pass](components.py) reuses the ranking pass's
predictions and checks them against the original submissions. Its
read-only database connection has access to the experiment header
and proposal table only. It hashes every decision before the
[evaluation pass](component_results.py) opens the receipts. The
three diagonal decisions have to reproduce SS, HH and NN exactly.
Each rule uses one implementation ticket. All rules use the same
complete datapath, 2 ns target and measurement instruments.

For any outcome with a common reference, average the two area
contrasts NS minus SS and NN minus SN. Then average the two delay
contrasts SN minus SS and NN minus NS. These averages sum to NN
minus SS. The analysis checks this identity on every parent for
timing success, feasible gain and signed change. The latter two
use the assigned Brent–Kung first choice, as in the [original
protocol](PROTOCOL.md). Analogous contrasts use hand prices.

Separate direct comparisons use the signed difference in complete
mapped area, control minus candidate. They retain regressions and
give zero to any comparison where a graph is late or failed.
Timing misses, recoveries and failures appear separately. All
parents contribute to the denominator. Intervals use 4,096 paired
parent resamples and have no correction for multiple comparisons.
The small emitted-Verilog comparisons are descriptive.

An improvement under one mixed score can reflect scale calibration,
interactions with the area term, or a better prediction. The design
can attribute outcomes to the choice of decision rule on recorded
inputs. It cannot establish a general improvement in prediction
accuracy or an advantage for generating the original shortlist.

## Reuse and verification

After calling the [unrestricted generator](REWIRE.md) with
`selectors=True`, select one of its generated circuits directly.
The returned indices are zero-based.

```python
from components import selections

arm = "generated"
offered = result.plan["offers"][arm]
prices = result.plan["selection"]["prices"][arm]
which = selections(offered, prices)["SN"]["index"]
graph = result.circuits(arm)[which]
```

Run the recorded comparisons from the repository root with NumPy.

```bash
d=studies/intervals
python3 "$d/components.py"
python3 "$d/component_results.py"
python3 "$d/component_results.py" rewire "$d/crosses" "$d/rewire"
python3 "$d/component_results.py" grouped "$d/crosses" "$d/release/grouped"
```

For a full rerun, first collect the original two trials and perform
both ranking passes as in [the ranking replay](CROSSOVER.md). Use a
fresh work directory. Run these decisions after the ranking passes
and before reviewing implementation results.

```bash
q="$work/carry69"
python3 "$d/components.py" rewire "$q/rewire-trial.sqlite" "$q/crosses"
python3 "$d/components.py" grouped "$q/block-trial.sqlite" "$q/crosses"
```

Then finish the two original analyses and their ranking comparisons.
Use the output of those same runs to compute the component scores.

```bash
python3 "$d/component_results.py" rewire "$q/crosses" "$q/rewire" --write
python3 "$d/component_results.py" grouped "$q/crosses" "$q/release/grouped" --write
```

# When does delayed credit change a carry circuit?

The two-stage writer learned to continue more often after a costly edit. On 88 synthetic development parents it completed 83 trajectories when stopping was allowed. The immediate-cost control completed 34. Both used **the same frozen continuation network**. On the [primary comparison](TRIAL_PLAN.md), which requires completing a trajectory, the estimated effect on feasible area gain was **+0.103 percentage points** with a 95% paired bootstrap interval of **[−0.256, +0.472]**. This leaves the effect on terminal choice unresolved.

The networks here are small CPU models trained on generated arithmetic and logic units. These measurements establish neither performance of a billion-parameter model nor transfer to external processors.

## What changed

The [first network](TRAJECTORIES.md) sees the current graph and possible immediate edits. Its first choice and stopping decision are recorded before the terminal graphs are built. The delayed network trains on expected costs under a shared second network. The myopic network trains on immediate costs. The active comparison makes both take two steps. In the separate stopped comparison, each can instead keep the root or the intermediate circuit.

All scores below use the independently assigned Brent–Kung circuit as the common reference. The first submitted graph is fixed before verification. ABC maps each direct AIG and OpenSTA measures slack at 2 ns. When both graphs meet timing, signed change is the percentage area saved relative to the reference. Gain with abstention clips a loss to zero. A late or failed side contributes zero to both averages. All 88 parents stay in the denominator. Gain with abstention therefore assumes the option to fall back to a verified reference after measurement.

| One submitted graph | Gain with abstention | Signed change | Wins / ties / losses when both on time | New misses / recoveries |
|---|---:|---:|---:|---:|
| Delayed, active | 3.303% | +2.133% | 44 / 16 / 24 | 1 / 3 |
| Myopic, active | 3.201% | +1.920% | 39 / 21 / 24 | 1 / 2 |
| Delayed, stopping allowed | 3.284% | +2.113% | 44 / 16 / 24 | 1 / 3 |
| Myopic, stopping allowed | 2.580% | +1.606% | 31 / 33 / 20 | 1 / 1 |
| Cold first network, active | 3.290% | +2.314% | 44 / 18 / 21 | 2 / 2 |
| Shuffled returns, active | 3.220% | +1.415% | 37 / 19 / 27 | 2 / 2 |
| Terminal network | 3.289% | +2.514% | 44 / 20 / 20 | 1 / 1 |
| Empirical path per width | 3.318% | +2.113% | 44 / 12 / 26 | 3 / 2 |
| Learned price scan | 3.529% | +2.493% | 47 / 13 / 24 | 1 / 2 |
| Structural scan | 0.584% | −4.965% | 18 / 1 / 66 | 0 / 3 |
| Delayed, assigned cell only | 0.383% | −0.472% | 16 / 40 / 29 | 0 / 0 |
| Myopic, assigned cell only | 0.362% | −0.506% | 12 / 42 / 31 | 0 / 0 |

The stopped delayed policy kept 4 roots and 1 intermediate graph. The myopic control kept 52 roots and 2 intermediates. With stopping, the paired advantage in gain was **+0.703 points [0.183, 1.304]**. The signed difference was **+0.507 points [−0.531, 1.518]**. An exploratory [breakdown](delayed.json) compares each player's stopped and active results. Allowing stops reduced delayed gain by 0.020 points and myopic gain by 0.620 points, accounting for 0.601 points of the difference between players under stopped play. This is an arithmetic decomposition on the same parents.

The result depends on the control. With stopping allowed, the gain difference against a cold first network was +0.105 points [−0.191, 0.448]. Against shuffled returns it was +0.083 [−0.335, 0.449]. Against a network that could inspect the final graphs it was −0.005 [−0.224, 0.216]. The active delayed policy changed encoding on 61 of 88 parents. Restricting both active policies to the assigned cell gave the same terminal graph on 80 parents. These controls limit what can be attributed to delayed credit.

All intervals resample parents 4,096 times and are descriptive, without multiple-comparison adjustment. The original [score tables](returns/journeys/results.json) use seed 690113 for active scores and 691771 for stopped scores and reversals. The exploratory breakdown uses the same draws from seed 690113 for every term. It gives a differential stopping effect of +0.601 points [0.226, 1.090]. Using common draws slightly changes the stopped interval endpoints while leaving the point estimates unchanged.

## What the intermediate graphs show

Each active trajectory supplies the chosen final graph, the intermediate graph and a graph with only the complementary change. On **28 of 88** parents the delayed policy's final graph was strictly smaller than the starting Sklansky circuit of the chosen cell, both partial edits were larger and all four met timing. The margins exceeded 1% on 23. The myopic player had 25 strict reversals. The paired rate difference was +3.409 points [−5.682, 11.364].

Only 12 delayed reversals also beat the best feasible conventional three-ticket reference, 10 beat the structural dynamic program and 3 beat the best of three ripple encodings. Across all 88 parents, strict reversals contributed 0.054% mean feasible gain over those ripple choices. This comparison tests two chosen partial edits. It leaves other orders and decompositions open.

On 86 parents both players' intermediate and final graphs were on time. The delayed intermediate cost more and its final cost less than the myopic choices in 12 cases. The opposite happened in 4. At fixed encoding, the counts were 3 and 0 among 85 comparable parents. Full [results](returns/journeys/results.json) also include three-ticket results. Two of those tickets are partial edits, so that table cannot be read as a search over three final graphs.

## Scope of the evidence

* The [training labels](returns/labels/journeys.json.gz) cover 5,874 measured states on 256 public synthetic training rows from 3200 through 3455. All mapped and 179 missed timing. Of these parents, 204 supplied fitting data and 52 supported checkpoint selection. The trial used distinct training rows from 3712 through 3799. No external test parents were used.
* The [receipts](returns/journeys/receipts.json.gz) retain the first commitments, ordered programs, graph digests, BDD node counts, areas, slacks, and RTL equivalence outcomes and digests. Every submitted AIG passed full combinational BDD comparison. Of 2,073 distinct within-parent graphs, 72 missed timing and none failed mapping. The maximum cold proposal cost across all methods together was 12.57 CPU seconds after imports. Verification and mapping were charged separately.
* Five predetermined parents also went through emitted Verilog and remapping. All 121 submissions on those parents passed equivalence checks before and after mapping, and 8 missed timing. On those five, delayed minus myopic gain was −0.153 points with mandatory completion and −0.824 points with stopping. This subset is too small for a transfer conclusion. The direct AIG and Verilog figures use separate instruments. Neither measures routed silicon.
* The archive retains the two log digests for each successful RTL equivalence check. It omits tool logs, generated RTL and netlists. A digest alone cannot certify a proof. The full implementation run below regenerates these checks. Timing, CPU and logs may vary by environment.

## Replay

Run at the repository root. The quick checks use NumPy, the [public bank](../microcode/banks52.json.gz), [signed checkpoints](returns/models) and measured receipts.

```bash
d=studies/intervals
python3 "$d/inference_allowlist.py" delayed --check "$d/allow-delayed.json"
python3 "$d/audit_journeys.py" "$d/returns"
python3 "$d/delayed_results.py" "$d" --check "$d/delayed.json"
```

For the deeper checks use the pinned environment in [PROTOCOL.md](PROTOCOL.md). Set `work` to a fresh working directory. The first replay rebuilds every policy decision, repeats BDD verification and checks generated Verilog digests. The last two commands regenerate the fitting observations, repeat their BDD checks and refit the journey networks from the archived measurements. The separate grouped price control is already present as signed weights.

```bash
work=/path/to/new
bash "$d/reproduce.sh" "$work" build
python3 "$d/audit_journeys.py" "$d/returns" --proof --policy
python3 "$d/training_labels.py" "$d/returns" "$work" --proof
bash "$d/reproduce.sh" "$work" journey-fit
```

To repeat all trial measurements from the frozen policies, use a fresh output directory, the same build and the following command. It reruns the mapper, timing analysis and RTL equivalence checks. The [training and trial instructions](TRAJECTORIES.md) also support regenerating the fitting labels and grouped price control from scratch.

```bash
q="$work/carry69"
python3 "$d/journey_trial.py" studies/microcode/banks52.json.gz \
    "$d/returns/models" "$q/measured.sqlite" --start 3712 --end 3800 --rtl_every 19
python3 "$d/journey_report.py" "$q/measured.sqlite" --out "$q/measured"
```

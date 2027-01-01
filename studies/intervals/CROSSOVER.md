# Where does a one-ticket gain come from?

**Exploratory analysis.** Some earlier results were already known when
the [analysis plan](CROSSOVER_PLAN.md) was written. This intervention
uses logged synthetic development proposals. It changes nothing in any
registered constructor or original trial.

Each source produced up to three precommitted circuits. Fixing a selection
rule and switching the source tests whether one procedure offered a better
shortlist under that rule. Fixing the shortlist and replacing the rule
tests which circuit the selector chose. Every resulting policy gets **one
implementation ticket**. No policy can compare measured implementation
costs before choosing, combine arms, or add a replacement circuit.

## Findings on the unrestricted development cohort

The neural selector recovered **11 timing misses** on the generated
shortlists without adding any misses relative to structural ranking.
Yet the generated shortlists performed worse than the non-neural
shortlists under the common structural rule. Learning mattered differently
for preparing the set and choosing its first circuit.

| Source | Selector | On time out of 96 | Gain with abstention | Signed change |
|---|---|---:|---:|---:|
| Generated | Structural | 76 | 4.907% | +4.461% |
| Generated | Neural | 87 | 5.447% | +5.236% |
| Analytic | Structural | 91 | 5.960% | +5.166% |
| Analytic | Neural | 87 | 5.844% | +4.978% |
| Mirror with learned prices | Structural | 78 | 4.879% | +4.425% |
| Mirror with learned prices | Neural | 85 | 5.350% | +5.139% |

The [unrestricted estimates](crosses/rewire.json) include all 96
parents. There were zero implementation failures. The independently
assigned reference missed timing twice. Intervals below are paired
percentage-point differences in feasible gain, except where marked signed.

* **Generation under structural ranking.** Replacing the analytic
  procedure with the generated shortlist changed gain by −1.053
  [−1.836, −0.315]. There were 24 wins, 18 losses and 34 ties on
  commonly feasible parents. There were 15 new misses, no recoveries
  and five cases where both missed. The signed difference was −0.705
  [−1.554, 0.111]. With neural ranking on both sources, the gain
  difference was −0.397 [−1.148, 0.314].
* **Ranking on a fixed shortlist.** Replacing structural ranking with
  the neural selector on the generated set changed gain by +0.540
  [0.002, 1.195] and signed change by +0.775 [0.177, 1.484]. On the
  analytic set the gain change was −0.116 [−0.664, 0.450]. Replacing
  hand-price ranking on the generated set gave a smaller gain difference
  of +0.299 [−0.176, 0.869].
* **Combined effect.** Neural selection on generated proposals versus
  structural selection on analytic proposals gave −0.513 [−1.295, 0.280].
  Averaging the two source contrasts gives −0.725, and averaging the
  two ranking contrasts gives +0.212. The interaction was +0.656
  [0.011, 1.382]. On the analytic proposals the hand-price and
  structural selectors chose the same first graph on all 96 parents.
* **Replacing the actor only.** The generated and learned-price mirror
  methods differed by +0.028 [−0.306, 0.394] under structural ranking
  and +0.097 [−0.077, 0.365] under neural ranking. These comparisons
  leave the contribution of the learned actor unresolved.

The two main sets shared a cell on 63 parents. Restriction to the
lowest common cell gave a gain difference of −0.464 [−1.059, 0.075]
under each ranking rule. The other 33 parents contributed zero.
Only four matched parents had more than one choice in **both** restricted
sets. The rank comparison in this stratum has little scope to distinguish
selectors. In the unrestricted comparison the structural scores were
tied for first in 35 generated and 15 analytic lists. Using graph digest
order within ties gave −1.146 [−1.929, −0.412] for the common structural
generation contrast. Neural scores had no first-place ties in either set.

The maximum conservative cold charge for a first decision was
**13.859 CPU seconds**, averaging **10.575** after imports. The original
setup took 4.170 seconds and the additional setup took 2.753. Ranking
all sources under all selectors, including cell reconstruction, averaged
0.381 and took at most 0.758 seconds per parent. Neural inference and
the associated cost calculation averaged 0.025 seconds inside that pass.

Both ranking rules gave the same generated first choice on the two
emitted-Verilog parents. The generation contrast under structural
ranking there was −1.238 points. Neither parent had shared-cell support.
This subset is descriptive. The crossed comparisons on logged development
shortlists give no evidence of generalization to processor workloads.

## Comparing complete mapped area directly

The [whole-datapath analysis](whole_area.py) additionally compares
the chosen designs head to head. It was added after seeing the
unrestricted results. Each measurement includes all logic in the
synthetic ALU. The direct area saving per parent is control area
minus candidate area in library units. The percentage is relative
to that parent's control. Both retain regressions and give zero to
comparisons missing either on-time implementation. The analysis
reports timing misses and failures separately. An additional pooled
ratio divides the sums of areas over the common on-time parents.
It weights larger controls more heavily. The main means retain all
parents with equal weight.

The supplementary analysis compares the original first choices and
the best feasible choices at cap three for each source. It also
applies the main one-ticket interventions. For the emitted-Verilog
subset, the analysis fixes **exactly the graphs chosen in the direct
AIG flow** and looks up their independent RTL measurements. At cap
three the direct choice is the first graph of minimum feasible area.
When none is feasible, the first submission is carried through as
a fallback. The fallback count is reported. A second RTL table
allows reselection on the RTL measurements to distinguish selection
changes from remapping the very same graph.

On the [96 unrestricted parents](crosses/rewire-area.json), neural
ranking versus structural ranking on identical generated sets saved
an average **1.108 library units** [−0.193, 2.718] or **0.321%**
[−0.120, 0.850]. The comparison had eight wins, five losses and 63
ties when both met timing. The eleven recoveries contributed zero
area in this direct comparison. They do contribute to the earlier
comparison of gains over the common reference.

| Generated source in original order versus | Tickets | On time, generated / control | Mean area saved | Mean percent saved |
|---|---:|---:|---:|---:|
| Analytic | 1 | 87 / 91 | +1.003 | +0.247% |
| Analytic | 3 | 94 / 96 | +0.504 | −0.094% |
| Three ripple encodings | 3 | 94 / 96 | −2.134 | −0.686% |
| Three conventional networks, assigned encoding | 3 | 94 / 94 | +11.743 | +3.709% |

At three tickets, the interval for mean percent saved against the
analytic control was [−0.787, 0.566]. Small and large datapaths
receive different relative weight in the percentage and absolute
metrics, so the signs can differ. The three ripple encodings beat the
generated method on 37 parents, lost on 19 and tied on 38, with two
additional timing misses for the generated method. The generated
method's mean area difference was −2.134 [−4.367, −0.025] library units.
On the two RTL parents the direct-flow choices against this same
control saved −7.847 units on average under each instrument. Against
the analytic control the corresponding savings changed from −16.492
to +1.197 when one frozen analytic choice missed timing in the RTL flow.
This illustrates the importance of counting availability separately.

## Which comparisons are informative?

| Change | What it tests |
|---|---|
| Learned generator versus non-neural source under the same structural selector | Whether the learned procedure produced a better shortlist for a fixed gate-count and depth rule |
| Learned price selector versus structural selector on the same proposals | Whether learned ranking changes which graph should be implemented |
| Actor versus mirror descent under a common selector | Whether replacing five learned updates with five deterministic updates matters when the search keeps the same learned prices |
| Same comparisons restricted to the lowest shared cell | Whether a difference remains when both methods must use the same cell and encoding, on the subset where such a match exists |

The [grouped study](PROTOCOL.md) uses the actor and the structural search
as the main sources. The [unrestricted study](REWIRE.md) uses the
generated and analytic methods. Its non-neural source searches the same
unrestricted space by mirror descent with hand prices. Its original
ranking rule uses those hand prices. The common structural selector uses
only actual gate count and depth for both studies. A second analysis uses
the analytic hand-price selector in both.

The source includes all computation that selected the initial shortlist,
including any learned prices and rankings used by that procedure. A
generation effect therefore concerns the entire shortlist procedure.
The actor versus mirror comparison isolates a narrower change. Restricting
to a shared cell can shrink each shortlist and selects for overlap.
Unmatched parents remain in the denominator with zero contributions to
both sides of that comparison. We report the matched count separately.

## How a decision is made

The [ranking pass](cross_rank.py) opens each trial database read-only.
Its SQLite authorizer permits reads of only the experiment header and
the original pre-measurement plans. Each proposal contains the chosen
cell, predecessor vector, structural observations and original predicted
prices. The selector sees no implementation measurements. It regenerates
the cell observations and predicts costs for all proposals by the signed
grouped price network and the hand-price model. The structural rule uses
the sealed pre-mapping observations. The [rules](cross_rules.py) preserve
the original order within ties at tolerance 1e−10. This order can carry
information from the source. A supplementary sensitivity check breaks
the same ties by graph digest and repeats the generation contrast under
each common selector.

The pass records every choice, cost prediction, tie and timing charge,
then hashes the decisions. A separate [scoring pass](cross_results.py)
checks the commitments before joining the original implementation
receipts. It checks the source seals, recomputes the rules, and verifies
that each corresponding original selector reproduces its first choice.
The optional policy replay rebuilds all predictions and compares the
decision hashes again.

The cost bound for a first decision includes the largest measured setup
cost of the original source run, each parent's proposal time for **all**
source arms, a fresh second setup, and the entire intervention pass for
that parent. The pass includes rebuilding observations, neural inference,
the analytic recurrence, all ranking rules and the shared-cell
comparisons. The reported neural forward and predicted-cost time is
already inside this charge. We count CPU after imports. Verification
and mapping are separately recorded by the original trials. The
implementation-ticket budgets are matched. Proposal work can differ.

## Interpreting a difference

Every area change uses the same independently assigned Brent–Kung
reference at 2 ns. The [score definitions](PROTOCOL.md) keep every
parent, including any with late or failed implementations. Infeasible
comparisons contribute zero to signed area change and to gain with
abstention. Wins and losses compare on-time proposals directly. Timing
recoveries, misses and failures appear separately. A favorable change
in gain with abstention can coexist with a signed loss.

The four main policy combinations give two generation contrasts and
two ranking contrasts. Averaging the two effects of each kind gives
an additive decomposition of the change from the non-neural source
with structural ranking to the learned source with neural ranking.
The difference of the two ranking contrasts is the interaction.
The intervals use 4,096 paired parent resamples. They are descriptive
and unadjusted for multiple comparisons. The two development cohorts
and their small emitted-Verilog subsets are reported separately.

## Replay

From the repository root, use NumPy for the recorded scores. Each
cohort can be checked independently when its corresponding receipts
are installed. The two cohort checks in `cross_results.py` also work with `--policy` in the
[pinned CPU environment](PROTOCOL.md) after building dependencies.

```bash
d=studies/intervals
python3 "$d/cross_results.py"
python3 "$d/cross_results.py" grouped "$d/crosses" "$d/release/grouped"
python3 "$d/cross_results.py" rewire "$d/crosses" "$d/rewire"
python3 "$d/whole_area.py" grouped "$d/crosses" "$d/release/grouped"
python3 "$d/whole_area.py" rewire "$d/crosses" "$d/rewire"
```

To generate fresh decisions from trial databases, complete the two
original trials in the same new work directory. Commit the two selector
passes before reading the corresponding measurements. Then generate
the original score tables and evaluate the interventions using the
receipts from those same runs. New timing charges will vary.

```bash
work=/path/to/work
q="$work/carry69"
python3 "$d/cross_rank.py" grouped "$q/block-trial.sqlite" "$q/crosses"
python3 "$d/cross_rank.py" rewire "$q/rewire-trial.sqlite" "$q/crosses"
bash "$d/reproduce.sh" "$work" reports
bash "$d/rewire.sh" "$work" reports
python3 "$d/cross_results.py" grouped "$q/crosses" "$q/release/grouped" --write
python3 "$d/cross_results.py" rewire "$q/crosses" "$q/rewire" --write
python3 "$d/whole_area.py" grouped "$q/crosses" "$q/release/grouped" --write
python3 "$d/whole_area.py" rewire "$q/crosses" "$q/rewire" --write
```

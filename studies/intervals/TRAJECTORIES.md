# Learning a costly first carry edit

This experiment asks a narrower question than the [architecture search](PROTOCOL.md). Can a small network learn which first move to make when that move can increase the mapped area and a second move can release shared logic?

The inputs are synthetic training rows of the public [banks52 generator](../microcode/banks.py). All mapping labels for learning are confined to rows 3200–3455. Every fifth parent from row 3200 supplies internal model selection. The final trial reserves 88 different training parents, rows 3712–3799. It shares no parent with the two 128-parent contests. These are development measurements. No model here has access to an external benchmark.

## Action tree

Each first action picks one of three carry encodings and changes a subset of the consumers of a shared Sklansky subtree. A second action may complete that change, potentially adding edits to other blocks. A stop action can also keep the current graph at either stage.

For every allowed completed circuit, the first subset and its complement together change exactly the required predecessors. Their intersection is empty. The isolated complement is a counterfactual and need never be played by the agent.

| Width | First edits per encoding | Remaining choices after each first edit, excluding stop |
|---|---:|---:|
| 12 | 2 | 1 |
| 16 | 2 | 2 |
| 24 | 2 | 2 |
| 32 | 3 | 2 |

The [grammar](journeys.py) uses the largest full suffix block. At width 16 the two initial actions use opposite orientations of the same partition. Widths 12 and 24 have two equal largest blocks. At width 32 the three first actions instead use offsets 1, 3 and 5.

A second action picks one of the two extremes of final resource use, subject to keeping both partial resource counts at least as high as the initial one. Width 12 admits only one continuation per first move. The subset dynamic program in [switch_barrier.py](switch_barrier.py) certifies an unavoidable structural increase for every allowed completed move at widths 16, 24 and 32. The structural result applies to direct one-output replacements between these endpoints. Mapped area and feasibility are measured independently.

## What the networks see

Every state is represented by its pre-mapping gate and level counts, cut statistics, interval use and current carry wiring, together with tap statistics from the same cell's ripple implementation. Each action is represented by its source and its change from the source and designated reference. No row identifier, measured timing, mapped area, terminal description or mapper output enters the first decision.

The first network compares only initial and immediate states. At trial time the code **writes the first decisions to SQLite before constructing any terminal AIG**. It checks that these same inputs are recovered when the rest of the tree is rendered. The second network independently compares the choices for each intermediate state. The two networks have separate parameters. Both networks use common weights across action positions and a permutation-equivariant comparison with the current action set.

The restricted myopic player receives the same first observations and optimizer schedule as the delayed player. Its first network fits and selects checkpoints on immediate consequences alone. Both players use exactly the same frozen second network. At inference the immediate player's first choice also precedes the construction of terminal AIGs.

## Training and exact credit assignment

[Collect every reachable training state](collect_journeys.py) and test the full combinational function by BDD before ABC mapping. A cached label can be reused only for a matching AIG digest in the same parent and instrument. A feasible state's cost equals its mapped area divided by the area of the designated Sklansky graph. A missed deadline or failed mapping costs 1.5 in training. The evaluation metric below uses measured 2 ns feasibility directly.

Let C(i,j) be the cost after first choice i and second choice j. Within a state, action zero is stop. Let qᵢ be the second network's distribution and p be the first network's distribution. The value assigned to a first edit is

    V(i) = sum over j of qᵢ(j) C(i,j).

The immediate control instead assigns C(i,0). The first network minimizes an expectation over its own actions, with V(i) for each edit and the current root cost for stopping. Every expectation is summed exactly. [The unit test](bellman.py) compares both the expected return and its derivatives against direct enumeration of all trajectories.

Training gives equal weight to ordinary play with stopping available and to active play conditional on taking a step at each stage. This preserves a ranking of first edits even if a myopic player usually stops. Both losses include entropy regularization with weight 0.012 and cross-entropy with weight 0.012 to a soft target proportional to exp(−cost/0.05). The second player trains on all observed intermediate states. The first network receives continuation probabilities from the signed 8-bit version of that frozen player. The checkpoint criterion equally weights expected and greedy internal regret in the two play modes. [The trainer](fit_bellman.py) checkpoints each epoch.

| Control | What it isolates |
|---|---|
| Myopic | Learning first choices from immediate cost only |
| Shuffled | Random alignment of first choices and measured continuation returns within each fitting parent |
| Cold | Untrained first player with the same trained continuation policy |
| Fixed delayed and fixed myopic | Same trained players restricted to the same independently assigned encoding |
| Direct | A separate network with access to complete pre-mapping terminal graphs at the first decision |
| Means | Best empirical terminal path per width, averaged over the fitting parents |
| Structural | Pre-mapping gate count and a penalty for high logic depth |
| Price | A grouped neural cost model scanning the same completed programs |
| Standard, dynamic, lines, roots | Conventional baseline schedules, structural dynamic programming, and three cell encodings with fixed ripple or Sklansky wiring |

## Interpreting the receipts

The active policy takes the modal first action conditional on committing, then the modal completion conditional on completing. Its ordered list is the **completed circuit first**, the intermediate graph second and the isolated complement third. This spends two of the three implementation tickets on causal diagnostics. The one-ticket area result is the precommitted terminal choice. The best-three result additionally allows either partial switch to win. The separate stopped-play tables evaluate just one graph, including the original circuit when the policy declines to act. No verified outcome from another arm is available to the player.

The reference for a four-graph reversal is the Sklansky graph of the chosen cell. Such a reversal requires all four graphs to meet 2 ns and the strict mapped-area inequalities terminal < original < both partials. The robust version requires margins above 1%. A different comparison asks whether the delayed player first accepts a costlier intermediate graph than the myopic player, then wins on the final graph. All four compared circuits must meet timing. The fixed-cell comparison removes differences from changing encodings.

The gain and signed area tables instead use a common reference shared across methods, as defined in [the main protocol](PROTOCOL.md). All parents remain in the denominator. The implementation and timing instrument is ABC and OpenSTA on the directly emitted AIG. Every nineteenth parent starting at 3712 also receives the full Verilog front end, including equivalence proofs before and after technology mapping. The two instruments have separate tables.

A non-monotone path is evidence about the move set. A neural advantage requires a separate paired comparison with the direct, myopic, empirical and structural policies. A successful comparison with a Sklansky root alone can still lose against a standard ripple circuit.

## Reproduction

Start in the repository root with the pinned tools described in [PROTOCOL.md](PROTOCOL.md). The main script runs all stages. The following commands isolate the extra stages after the common build, checks, block data and block fitting stages.

```bash
d=studies/intervals
for stage in journey-data journey-fit journey-trial journey-reports
do
    bash "$d/reproduce.sh" /path/to/work "$stage"
done
```

The output directory is `/path/to/work/carry69/returns`. NumPy suffices to recompute the paired tables and check all recorded digests. Adding the policy and proof options requires the pinned environment. Those options replay every first commitment and completed proposal, check the full BDD functions and regenerate the source Verilog digests.

```bash
python3 "$d/audit_journeys.py" /path/to/work/carry69/returns
python3 "$d/audit_journeys.py" /path/to/work/carry69/returns --proof --policy
```

To regenerate the training panel without remapping, load the portable measured labels into a new work directory. The importer reconstructs pre-mapping observations and checks the exact panel identity against the model metadata. The `--proof` option repeats each training graph's equivalence check.

```bash
python3 "$d/training_labels.py" /path/to/work/carry69/returns /path/to/new --proof
bash "$d/reproduce.sh" /path/to/new journey-fit
```

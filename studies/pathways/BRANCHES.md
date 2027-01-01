# Do learned first gates pay off?

A change in **where** we branch can look like a change in **which gate** the writer invents. We reran the structural and random generators at the same first-gate positions as the sparse writer. The apparent advantage over the structural generator disappeared. A second experiment, which kept the entire proposal pool fixed, favored learning the implementation price.

## Recheck

From the repository root with Python 3.10 or later, run

```sh
sh studies/pathways/replay_branches.sh
```

This reads the [receipts](results/branches), evaluates every output pair over its complete local domain with a scalar interpreter, reconstructs the shared-control four-copy AND graphs and checks their identities. It then verifies the common measurement table, counts of up to three submissions, saved decisions, first attempts, up-to-three outcomes and paired intervals. The aggregate file is compared byte for byte after decompression. The script uses stored mapping observations.

For a new implementation run with the pinned library in `LIB` and the project ABC, Yosys and OpenSTA binaries on PATH, run

```sh
python3 studies/pathways/remap_branches.py
```

This [second path](remap_branches.py) rebuilds 9,298 distinct graphs and repeats ABC mapping, combinational equivalence, Yosys area accounting, OpenSTA checks and netlist hashes with the [same flow](../../forge/order/map_cost.py). To checkpoint a long run, add `--log` with a fresh writable filename. Reusing an existing progress file skips the completed groups. Each graph gets a separate ABC network. Disjoint instances share the Yosys and STA invocation. Default constraints are a virtual 2 ns clock, 0.1 ns I/O delays, 0.05 ns input transition and output load 5 in library units. Positive input wires, constants and duplicate outputs cost zero in this local objective.

## Results

These are **exposed internal tasks**, drawn from the V3 training archive and used for development. A valid program can realize any legal output pair on each row of a relation. The numbers measure local mapped cell area with four independent data pairs and a shared control bus. They say nothing directly about whole-chip timing, physical area, routing or silicon. CPU is the recorded proposal charge including ranking. Each row has up to three submissions. A row contributes zero on abstention, absent reference, failure to improve or a late-only result. All means include the five rows without a usable reference. There are 384 distinct relations.

| Generator | Ranker | First | Best of 3 | Improved by 3 | Proposal CPU s |
|---|---|---:|---:|---:|---:|
| Initial pool | Four-copy cover | 1.987% | 3.645% | 145 | 7.374 |
| Uniform first gate | Neural | 2.734% | 4.257% | 153 | 32.058 |
| Structural first gate | Four-copy cover | 2.888% | 3.973% | 136 | 26.884 |
| V4 first gate | Four-copy cover | 2.836% | 4.006% | 144 | 37.436 |
| Structural first gate | Neural | 3.277% | 4.631% | 160 | 37.144 |
| V4 first gate | Neural | 3.078% | 4.557% | 165 | 46.493 |

The nominal width of 64 buys a 24-wide common prefix search plus five 8-wide continuations. All five branch choices occur at depth zero in the matched arms. The initial pool is a separate reference. All choices for a batch are recorded before implementation. Within each arm the two rankers see exactly the same proposals. The resource match is width, continuation count and mapping calls allowed. Actual CPU and number of submissions vary. Collection of implementation labels used 474.54, 264.38 and 163.61 CPU seconds across the three shared pools. No GPU is used for this test.

* With the neural ranker, the sparse V4 generator trails the identical-position structural arm by 0.199 percentage points on first attempts and 0.074 points after search. Descriptive 95% intervals are [−0.580, 0.168] and [−0.436, 0.268].
* If structural search branches at depths 0, 2, 4, 0, 2 instead, the difference after search looks favorable at +0.419 points [0.020, 0.832]. That comparison changes two factors.
* Replacing the four-copy ranker with the neural ranker for the same V4 pool gives +0.242 points [−0.096, 0.568] on first attempts and +0.551 [0.308, 0.795] after search. Of 165 wins, 86 use a new continuation. Membership alone does not establish causation.

Intervals resample 24 contiguous batches of 16 tasks, 4,096 times with seed 18443. This preserves local dependence within batches. There is no adjustment for multiple comparisons. These exploratory intervals cannot establish transfer to a new processor family. All controls, per-example programs and failures are retained. No model is promoted by this diagnostic.

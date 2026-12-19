# External resynthesis experiment

This second experiment adds a 320-parameter neural selector trained from random weights on 16 original MIT logic fixtures in four width groups. It predicts two relative mapped area changes from 18 source statistics through 16 tanh units. The CLI loads 8-bit weights, expands them for scoring and ranks two ABC resynthesis scripts (AND graph and four-input LUT). Each emits structural Verilog. Both sides then use identical standard-cell synthesis. This is a choice between two tool flows. The pilot cannot freely generate RTL.

## Reproduce

Use Python 3.12 with NumPy 2.5.5, Yosys 0.33 with ABC, EQY tag yosys-0.33, GNU Make, OpenROAD v2.0-17598 and Icarus 12.0. Use trusted, standalone files and a fresh output directory. No arbitrary project SDC or hierarchical compilation is supported. Install tools on PATH, then run in the project directory.

```sh
data=$(mktemp -d)
root=$PWD
(cd "$data" && sh "$root/fetch.sh")
export LIB="$data/cells.lib" OPENBLAS_NUM_THREADS=1
python3 general.py "$data"/RTL-*/benchmark/comparator_8bit/comparator_8bit.v "$data/decision" --contract binary-2ns
cat "$data/decision/report.json"
# To regenerate the training labels and evaluation, work in a disposable copy
python3 policy.py
python3 transfer.py "$data"/RTL-*/benchmark "$data/yosys-yosys-0.33/tests/simple"
```

Use --budget 1 to run only the predicted first choice. With no contract the CLI retains the source. The Python entry point is general.optimize_general(src, out, 'binary-2ns', policy.ranking(src)). The returned result.v is the original unless all gates pass. The per-run directory includes the user's source, tool logs and third-party technology files. Do not publish that directory.

## Contract

Only opt in for unparameterized, unsigned, two-state combinational ANSI modules. Inputs are capped at 18 bits total for exhaustive simulation. Outputs are capped at 64 bits. The parser excludes clocked logic, parameters, directives, assertions and many unsupported constructs. Elaborated port order, names, directions and widths must match. Internal names, formatting and procedural output declarations can change. Hierarchical references, external assumptions, delays, X/Z behavior and project constraints are outside scope. There is no mapped-netlist or routed signoff.

Nangate45 typical, virtual 2 ns clock, 0.1 ns input and output delays, 0.05 ns input transition and 5 fF load are fixed. The Yosys miter must pass and both mapped area and worst max-delay slack must be available. The candidate must be smaller and meet timing. A fresh run must reproduce the selected source hash and measurements. EQY groups related outputs to preserve their correlations, and Icarus compares all binary input vectors. The SAT search limit is 10 seconds with a 60-second subprocess limit. Unknown results fail closed.

Training always precedes external scoring. The arithmetic ranker's synthetic experiments, Qwen agents and feedback ablations in the original report are separate. No Qwen score is claimed on these new actions. All 126 hash-pinned external files were reserved from training. This is a follow-up on previously screened repositories. The four-bit comparator and four-bit subtractor helped debug verification and are reported as development cases.

## Frozen results

| RTL-OPT input | Cell area before / after (µm²) | Slack before / after (ns) | Reduction | Exhaustive vectors |
|---|---:|---:|---:|---:|
| comparator_2bit | 10.374 / 9.310 | 1.615 / 1.689 | 10.26% | 16 |
| comparator_4bit (development) | 23.142 / 21.812 | 1.567 / 1.608 | 5.75% | 256 |
| comparator_8bit | 46.550 / 37.240 | 1.458 / 1.577 | 20.00% | 65,536 |
| divider_4bit | 52.934 / 36.974 | 1.222 / 1.496 | 30.15% | 64 |
| sub_4bit (development) | 22.610 / 21.812 | 1.621 / 1.538 | 3.53% | 256 |

The other 35 RTL-OPT files and all 86 Yosys simple files retain their original bytes. Mean reduction is 1.742% across RTL-OPT, 0% across Yosys and 0.553% pooled. Removing both development cases gives 0.487% over 124 files. Only nine files had a measured pair. Unsupported, timed-out, invalid and non-improving outcomes receive zero. See results/transfer.json for every attempt. Measurements are pre-layout estimates.

Fixed four-input LUT resynthesis reaches the entire two-slot gain on the first attempt. The AND strategy reaches 0.087% across RTL-OPT. The three learned first choices reach 0.087%, 1.097% and 0.087%. Fixed LUT is preferable on this sample. The uncalibrated selector has no demonstrated advantage. The label run used 135.89 child CPU seconds and the final evaluation used 122.10 child CPU seconds. No GPU was used. No external comparison is claimed for general free-form generation.

## Evidence

The Git repository includes results/comparator8 with the optimized RTL, area and timing logs, SAT proof log, grouped EQY log, exhaustive simulation result and upstream MIT notice. The source circuit is from hkust-zhiyao/RTL-OPT at commit 25e4bbe. Reproduce it in the Git checkout with check_transfer.py, passing the path of the original comparator_8bit.v and a fresh output directory. The smaller Hub snapshot omits the evidence folder. See the per-file measurements and hashes in results/transfer.json.

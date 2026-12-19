# Learning carry prefix graphs under a timing constraint

This experiment learns a proxy for the mapped cost of individual carry graphs. It uses a small five-network ensemble with 24 hidden units per network. The weights in `prefix.npz` belong to this experiment only. All circuits are generated here, so the evaluation measures transfer across widths and operations inside one arithmetic family. It provides no evidence about independent repositories or whole CPUs.

Each output bit combines an earlier carry and a balanced block of propagate and generate signals. A vector of per-bit distances defines the whole adder. Overlapping blocks share wires. The first stage samples regular, irregular and partially accelerated chains. The next stage scores hundreds of distinct graphs from carry depth, stride, fanout, graph size and width, using both raw depth and a second estimate that collapses two-bit jumps. The second estimate reflects observed mapping behavior in the training data. Each network regresses mapped area per bit and slack. Search minimizes mean area per bit plus half a standard deviation with a tenfold penalty for slack shortfall, using mean slack minus half a standard deviation. The slack targets are 0.12 ns for addition and 0.25 ns for transfer. This is a learned implementation-cost surrogate with a hand-designed search space. SAT checks correctness and supplies no training gradient.

## Reproduction

Use the parent repository's Python, NumPy and EDA environment with LIB pointing to the pinned Nangate45 liberty file and the adjacent LEFs. Run from this directory. A new output directory prevents reuse of measured labels and frozen jobs.

```sh
export PYTHONPATH="$(cd .. && pwd):$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1
mkdir replay
cp *.py replay/
cd replay
python3 add.py
python3 learn.py fit test
python3 audit.py
python3 report.py audit
python3 ablation.py
python3 smoke.py
```

The scripts checkpoint completed EDA jobs by RTL digest. Resume with the same library, tools and sources. The cost files count child CPU seconds and maximum individual child RSS in KiB. Wall times include concurrent use of two workers. Training and inference use CPU NumPy. No GPU was used. The saved cost counters cover the EDA batches. Reusing the provided JSONL files skips completed jobs. For fresh checks use the new directory above.

## Contract and evidence

```sh
python3 -c "from add import construct; print(construct(16,'add'), end='')" >input.v
python3 optimize.py input.v evidence --nangate45-2ns
```

The flag opts into unsigned modular two-state combinational semantics at a 2 ns virtual period, 0.1 ns I/O delays, 0.05 ns input transition and 5 fF output load. Only exact generator inputs from the evaluation list are supported. Omit the flag if there are other constraints or assumptions. Unsupported input passes through untouched. The optimizer saves the original bytes first, then requires a Yosys SAT proof, successful area and maximum-delay checks for both versions and strict improvement. A fresh directory must reproduce the measurements exactly and pass EQY. Read `evidence/result.v` and `evidence/report.json`. The local directory also contains the tool scripts and logs. Proof covers source RTL. Nangate45 area and OpenROAD static timing are pre-layout estimates with no routed parasitics or hold signoff.

## Comparison protocol

The 161 training RTL hashes cover plain addition at widths 12 through 76 in steps of eight. Test widths are 16 through 72 in steps of eight. Subtraction, carry-in addition and conditional addition/subtraction appear only at test time at widths 32 and 64. Training's `bk` is a dyadic heuristic. The test `brent` control uses the Brent–Kung half-size split at a power of two. The `ks` control uses Kogge–Stone prefix splits.

`frozen.json` fixes the model hash and primary proposals before evaluation. Each method gets one implementation per design, deduplicated by source hash. The learned method and ridge and depth controls score the same candidate space. Random samples one candidate. Fixed topologies directly emit a single design. Offline CPU work differs. The five individual network choices and fixed stride three are additional post hoc controls recorded in `audit-frozen.json`.

`results.json` reports percent savings from the default Yosys arithmetic operator, averaged across all 14 cases. Every timing failure, missing proof and non-improvement contributes zero. Even an original that misses timing forces fallback. Only ensemble wins are emitted and independently rechecked. Controls are SAT-screened comparisons. The strict control oracle in `comparison.json` has access to all non-neural control measurements per design and exceeds the single-implementation budget. The resampling range draws eight widths with replacement, keeping operations of each width together and holding the best overall control fixed. With eight related widths this is descriptive only.

The five predictors have 2,410 learned scalar parameters in total. The auxiliary ridge control has 36 coefficients. In this run the combined fit and primary test command used 267.28 CPU seconds, of which 260.55 were EDA subprocesses. Data generation, secondary controls and independent checks are recorded separately.

## Observed results

The ensemble saved 2.2755% across all 14 cases. Four candidates passed the complete acceptance procedure. Mean savings were 2.5770% for Kogge–Stone, 2.0570% for Brent–Kung and 1.7523% for ridge. The neural method lost to the strongest fixed topology by 0.3016 percentage points. It missed the plain 32-bit addition gain found by Kogge–Stone. The five single-network runs ranged from 1.6946% to 2.2755%. All ensemble proposals met timing, while six original designs and three Kogge–Stone proposals missed timing.

The only strict win over every non-neural control was 32-bit addition with carry-in. Area fell from 183.274 to 168.378 square microns with 0.596098 ns slack. The 8.1277% saving exceeded the 5.0798% Kogge–Stone result. The other accepted cases were 16-bit and 24-bit addition and 32-bit conditional addition/subtraction. The conditional operator saved 11.58%, tied with simple fixed alternatives. These results provide no basis for a general advantage over conventional topologies.

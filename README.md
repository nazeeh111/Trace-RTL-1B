# Trace-RTL-1B

[Run locally](studies/transfer/REGISTRATION.md#local-use) · [Weights](https://huggingface.co/nazeeh111/Trace-RTL-1B) · [Training](studies/outcomes/README.md) · [Processor study](studies/transfer/ENROLLMENT.md) · [Model card](MODEL.md)

Trace-RTL proposes a smaller combinational circuit and returns the input when proof, constraints or improvement fail. Its [local API and CLI](studies/transfer/deploy.py) can compare eight synthesis recipes, independently check equivalence, and repeat implementation in OpenROAD. The supplied contract uses binary inputs, Nangate45 and a 2 ns virtual clock. It does not authorize changes to sequential logic or assumptions.

## Run the V4 optimizer

After [installing the tools and weights](studies/transfer/REGISTRATION.md#local-use), try this complete example from the repository root. Use `--route "$platform"` in place of `--mapped-only` for a physical decision with the [routing files](parity/fetch_rc.py).

```sh
run=$(mktemp -d)
python3 studies/transfer/deploy.py studies/holdout/example.v ArithmeticExample \
    "$run/example" --nangate45-2ns --mapped-only
python3 studies/transfer/arithmetic.py "$run/example"
```

| Bundled 16-bit arithmetic example | Mapped area (µm²) | Slack (ns) | Saving vs best reference |
|---|---:|---:|---:|
| ABC | 575.624 | +0.895 | |
| Best of eight | 503.006 | +0.607 | |
| First proposal | 370.006 | +0.577 | 26.44% |
| Best of three | 359.898 | +0.485 | 28.45% |

[Optimized RTL](studies/transfer/results/arithmetic/result.v) · [Decision](studies/transfer/results/arithmetic/report.json) · [Independent check](studies/transfer/results/arithmetic/recheck/report.json)

This is a familiar example. The arithmetic writer handled it. SAT, EQY, gate-level equivalence and repeated timing checks passed. The example took 339.91 CPU-seconds including independent replay. The result describes mapped cells. It gives no estimate of processor transfer or the added value of model size.

The [V4 release](https://github.com/nazeeh111/Trace-RTL-1B/releases/tag/trace-sparse-v4) continues the sparse 1,000,525,006-parameter circuit model. One local decision activates 1,309,006 parameters. A separate set of small networks handles complete arithmetic cells, controls and implementation estimates. The [prospective study](studies/transfer/REGISTRATION.md) tests the combined optimizer against classical synthesis and local coding models. Its [population](studies/transfer/ENROLLMENT.md) includes 34 primary processor files, 13 of which passed screening. Excluded inputs remain in the denominator.

The [circuit repair experiment](studies/semantic/README.md) tests whether showing a model a single failing input can teach it a reusable edit. It includes all 24 compact models, an exact Boolean control and a locked set of 11,590 synthetic requests.

## Earlier sparse models

[Run V3 locally](studies/liveness/README.md#try-it) · [Weights](https://huggingface.co/nazeeh111/Trace-RTL-1B/tree/main/studies/liveness/results/v3) · [Retrain](studies/liveness/README.md#reproduce-the-continuation) · [Processor experiment](studies/holdout/PROTOCOL.md) · [Model card](MODEL.md)

**Trace-RTL-1B V3 builds Boolean circuits and decides when a wire can disappear.** Its sparse Transformer has 1,000,525,006 parameters, with 1,309,006 on a decision path. The [local optimizer](studies/holdout/dispatch.py) uses implementation feedback to change its next candidate. It starts from your original RTL and requires equivalence, timing and an area win over eight synthesis runs before returning a rewrite. Use the [physical check and independent replay](studies/liveness/README.md#try-it) for routed decisions.

We continued training from V2 on 181,342 circuit states. After expert updates, correct joint gate and wire decisions rose from 8,719 to 8,880 on 12,877 internal validation states. The [training ledger](studies/liveness/results/v3) records which paths changed. The open question is whether that learning saves area on new processors. We [fixed the processor sample](studies/holdout/subjects.json) and [registered 59 methods](studies/holdout/frozen.json) to test that question.

**[Reproduce a routed RV32I ALU](studies/holdout/results/core01_1/README.md)** · [Independent replay record](studies/holdout/results/core01_1/native.json) · [Second ALU and fixed-rule comparison](studies/holdout/results/core12_1/README.md)

On the first ALU, attempt one kept the input. Attempt two reduced routed cell area from 1,638.294 to 984.732 µm² with +0.226 ns slack under native OpenROAD sizing. The reference used the smallest timing-feasible design among eight mappings. This follow-up on an earlier design tests the complete optimizer. The second ALU shows how closely a fixed construction can match it.

The new [controller](studies/choicecontrol/README.md), [arithmetic predictor](studies/challenger/RESULTS.md) and [carry constructors](studies/intervals/INFERENCE.md) include separate compact weights and controls. Wider hand search matched the controller on average. Kernel ridge came within 0.06 percentage points of the primary arithmetic predictor on synthetic inputs. The [new processor sample](studies/transfer/ENROLLMENT.md) is evaluated separately.

**[Two expensive edits, one smaller circuit](studies/microcode/README.md)** · [Paper](paper/ordered.pdf) · [LaTeX](paper/ordered.tex) · [Run the INT8 optimizer](studies/microcode/README.md#run-the-int8-optimizer)

On a synthetic 20-bit task, two edits each raised routed area. Together they cut it from 349.790 to 275.044 µm² despite using more logic nodes. The [executable example](studies/weave/example_pair.py) shows why that construction works and where it fails. It came from a training search. On a previously studied SCR1 processor block the learned optimizer beat greedy construction before routing and lost afterward. The [records](studies/microcode/results/scr1) include both results.

[How an ALU keeps its flags](studies/latent/README.md) traces a carry through instructions whose output bus hides it. A classical reconstruction of the previously studied Amber A23 ALU saved 11.07% in routed cell area versus default ABC. The [paired records](studies/latent/results/layout) also show why a smaller RVX implementation is ineligible. These are development controls for evaluating learned construction.

**[Trace-RTL-1B V2](studies/expert/SPARSE2.md) is a sparse Transformer that writes local Boolean programs.** It has 1,000,509,889 neural parameters in total and uses 1,293,889 per decision. A learned tree routes each state to one of 1,216 trained paths through four feed-forward blocks. The shared Transformer was pretrained from scratch on synthetic logic. [Install V2](studies/expert/SPARSE2.md#use) for offline use. The [original V1](forge/SPARSE.md) remains available for reproducing the frozen comparisons.

V2 learns which gates make future outputs possible from fewer wires. We continued all paths on 477,876 fitting states. With the same updated shared network, cheapest-action hits at 2,507 development starting states rose from 2,213 to 2,252. These are local supervision targets. They do not measure savings on unseen RTL.

The [counterfactual decoder](studies/continuation/README.md) trains from 300,666 forced decisions and their consequences. Its [ledger](studies/continuation/results/branches.json.gz) includes failed continuations. In 1,210 states, every cheapest observed continuation began by keeping both operands and adding a live wire. The [new processor study](studies/independent/PROTOCOL.md) locks 50 comparisons before collecting RTL. A better local decision can still lose after mapping.

In the [control-logic experiments](studies/steering/CONSTRUCTION.md) a neural network proposed 382 switch assignments absent from the sampled search pool. One selected circuit beat all four comparators on mapped area. Across the full development panel, the strongest analytic completion still led. On the [arithmetic example](studies/expert/results/word_ops), permuting expert assignments kept the same result. Its savings cannot be attributed to expert specialization.

This research release targets combinational RTL. The optimizer can keep a rewrite only after whole-module verification and implementation checks. The older Forge CLI still defaults to its compact policy. The V3 CLI defaults to the experimental sparse policy. Neither a dense 1B pretraining run nor an advantage on unseen CPUs has been established. The separate rank-12 adaptation of a pretrained TinyLlama 1.1B backbone underperformed the compact decoder.

The [routed RTL-OPT comparison](studies/PUBLIC.md#repeated-openroad-measurements) found strict gains on three designs with the frozen sparse policy. The compact model led on average. With all 40 originals included and failures scored as zero, mean gains were 0.8115% for the sparse policy and 1.097% for compact. Seven designs qualified.

[A compact neural circuit writer](studies/expert/DEPTH.md) completed 420 of 512 generated problems in a single pass, compared with 385 for imitation. With retries the same comparison was 489 versus 491. [Weights and traces](studies/expert/results/cofactor) are available for replay. This development result measures program validity. [Three-seed feedback trials](studies/expert/FEEDBACK.md) on 3,072 generated problems found higher first-pass completion with price supervision and no reliable advantage from counterexample weighting over its shuffle.

[Build and verify a whole steering network](studies/steering/README.md) with the INT8 or classical policy. On one previously examined processor shifter both produced the same circuit, saving 70.35% routed area versus default mapping. The separate [trajectory experiment](studies/steering/results/paired.json) found no clear advantage over strong classical search on its three development families.

[Local INT8 cell generation and independent replay](studies/cover/README.md) are available as an additional experimental optimizer. Its learned proposals improved synthetic mappings with equal attempts and lost to analytic search under a stricter CPU budget. [Training on priced completions](studies/expert/README.md#matched-continuation-trial) improved the cheapest first-action count from 2,246 to 2,297 of 2,964 development states, tying imitation. These findings are separate from the [prospective CPU evaluation](studies/README.md).

[Learning to share logic](forge/EXTENSION.md) increased exact factoring solutions from 6,438 to 7,166 of 7,349 synthetic problems. The optimum is limited to one extraction grammar. Separate physical experiments reproduced 890.834 µm² and +0.484 ns setup slack on a **development** RISC-V ALU with the compact gate policy, 2.05% smaller than the independent compiler. The [16-expert recovery test](forge/results/stage4/training/switch-replay.json) is a pilot. Its next-action accuracy fell below the unmodified checkpoint.

The [operand Transformer](forge/JOINT.md) constructs two replacement functions together. Trained from scratch, it solved 420 of 512 synthetic transfer problems against 284 for a wider frozen search. The [isolated mapping replay](forge/EXTENSION.md#independent-mapping-replay) estimated local savings of 0.758% against 0.712% after restoring losing proposals. The difference is inconclusive. Earlier batched estimates reversed the order. The [standalone int8 checkpoint](forge/weights/operand-early-int8.safetensors) also passed the independent processor-decoder replay. The results include stronger fixed controls and failure cases.

The [int8 example](forge/results/stage2/word-discovery.json) reduced mapped area from 370.538 to 264.138 µm² with 0.705 ns setup slack. A [development RISC-V ALU](forge/results/development-riscv.json) fell from 1,213.758 to 797.202 µm² with 0.722 ns slack. The latter also has a competitive analytic solution. Neither example estimates expected gains on unseen CPUs.

Training on proved alternatives increased recovery from 297 to 313 of 512 synthetic functions with the same search width. Area savings on commonly solved functions averaged 0.04%. On CPU development blocks, detailed routing reversed several mapped gains. [See the controls, costs and failures](forge/RESULTS.md).

Use the [new CLI and Python API](forge/README.md) with the explicit Nangate45 2 ns contract. Unsupported semantics, missing constraints, incomplete proofs and inconclusive improvements retain the original bytes. The evidence includes Yosys SAT, independent EQY, mapped equivalence, Icarus simulation and OpenROAD timing. Routing is optional and reported separately.

The [frozen RTL-OPT comparison](studies/PUBLIC.md) includes all 40 designs and admits seven. Mean mapped savings against default synthesis were 2.83% for sparse Trace, 2.98% for INT8 and 3.27% for the early compact model. Each beat the eight-flow synthesis reference on four designs, lost on two and tied on one. The other 33 designs retain their original RTL.

## Previous CPU releases

[CPU optimizer](cover/README.md) · [Paper](paper/cpu.pdf) · [LaTeX](paper/cpu.tex) · [Demo](cover/walkthrough.mp4) · [Weights](https://huggingface.co/nazeeh111/Trace-RTL-1B/tree/main/cover) · [Clean checks](cover/clean.json)

## CPU datapaths and control

The quantized mapper reduced area after ordinary RTL resynthesis on three of nine pinned CPU blocks. The other six retain their original RTL. Every gain passed independent equivalence checks and pre-layout setup timing. The ALU and execution unit missed timing even in the default flow.

| Accepted block | Area change in µm² | Saving | Setup slack |
|---|---:|---:|---:|
| Hazard3 branch comparator | 143.640 → 139.650 | 2.78% | 1.297 ns |
| tinyriscv decoder | 365.484 → 339.948 | 6.99% | 1.015 ns |
| OR1200 register to memory | 71.022 → 70.756 | 0.37% | 1.495 ns |

Across all nine blocks the mean saving was **1.13% vs default synthesis** and **0.58% vs the best verified ABC control per block**. Zeroing learned weights saved 0.91% vs default, as did two other training seeds. The learned advantage is small and sensitive to the graph. With standalone Verilog the OR1200 saving disappears. In the separate [arithmetic study](prefix/README.md), a five-network ensemble won one of 14 cases outright and lost on average to a fixed prefix topology.

## Memory parity construction

[Research paper](paper/sharing.pdf) · [Source](paper/sharing.tex) · [Model card](MODEL.md) · [Run the optimizer](parity/README.md) · [Weights](https://huggingface.co/nazeeh111/Trace-RTL-1B) · [36-second walkthrough](parity/walkthrough.mp4)

The parity model learns the downstream cost of creating a gate from sets of unresolved output equations. It scores all reusable operand pairs, constructs the chosen gate and repeats. There is no runtime finetuning. The input grammar, exact all-input proof checker and fail-closed contract are documented in [parity](parity/README.md). The default is the seed-11 quantized export with 4,225 parameters.

| Experiment | Finding |
|---|---|
| Eleven OpenTitan encoders | 17.39% mean mapped area reduction from ordinary synthesis, 3.38% relative to a nonlearned rollout search |
| Five additional nonduplicate blocks | 1.62% smaller on average than 2,048 randomized greedy restarts, with two wins from one family and three ties |
| A2O 72-input syndrome block | 348 µm² of routed cells with 1.351 ns slack, versus 358 µm² for restarted search and 377 µm² for native logic |
| Context intervention | 80.23% accuracy on clear rollout preferences, versus 50.45% using just local features |
| Seven general RTL blocks | The separate [Boolean decomposition model](decomposition/README.md) established no practical whole-design improvement |

The routed comparison is a selected follow-up. Cell area excludes empty die area. No silicon or production signoff is claimed. The model has no demonstrated broad advantage over arbitrary RTL synthesis or commercial agents. See the [prespecified transfer protocol](parity/PROTOCOL.md), [per-design measurements](parity/transfer), [routing receipts](parity/receipts), [summary](parity/summary.json) and [related research](RELATED.md).

## Earlier CPU experiments

Read the [first paper](paper/main.pdf), [cost estimate](CAPACITY.md) and [original walkthrough](demo.mp4). Everything below describes the earlier workflows. For the new model use [the parity instructions](parity/README.md).

## Updated external evaluation

The separate [strategy selector and resynthesis experiment](TRANSFER.md) expands eligibility beyond the original byte grammar. Use general.py for that experiment. The figures below describe the original optimize.py only.

## Original result

The fixed rewrite and all fine-tuned arms save 37.44% mean mapped area on four synthetic mux inputs. Frozen base search reaches the same result in two slots. General Qwen2.5-1.5B selects invalid actions twice and its coding counterpart succeeds on retry. All 40 RTL-OPT and 86 Yosys simple inputs are outside scope and retain their original bytes (0% realized savings). The pooled mean over 130 inputs is 1.15%. This measures coverage as much as quality. There is no evidence for reinforcement learning or a feedback advantage.

[The five-bit example](results/example/report.json) drops from 104.272 to 57.456 square microns with max-delay slack decreasing from 1.403169 to 1.371230 ns. Yosys SAT, EQY, and 32,768 binary simulations pass. See [proof](results/example/sat.log), [EQY](results/example/eqy.log), [timing](results/example/gatesta.log), and a [rejected alternative](results/example/witness.json). Logs replace local paths. Mapping and virtual-clock STA are pre-layout estimates. No routing, extracted parasitics, hold signoff or hardware measurements were performed.

## Run locally

The tested Linux setup uses Python 3.12, NumPy 2.5.5, Yosys 0.33 (2584903a060) with yosys-abc, EQY built from tag yosys-0.33 against the matching yosys-dev headers, GNU Make, Icarus Verilog 12.0 with vvp, and [OpenROAD v2.0-17598](https://github.com/Precision-Innovations/OpenROAD/releases/tag/2024-12-14). Install the tools and their runtime libraries on PATH. Run these commands in a clean checkout. Fetch downloads third-party inputs outside the repo. Refer to each upstream license before use.

```sh
python3 -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
root=$PWD
data=$(mktemp -d)
(cd "$data" && sh "$root/fetch.sh")
export LIB="$data/cells.lib"
python3 optimize.py example.v "$data/output" --contract binary-2ns
python3 -m unittest -v
```

The Python API is `optimize.optimize(source_bytes, fresh_directory, "binary-2ns", budget=2)`. It writes result.v, report.json and per-attempt logs. The destination must be new. The source is never overwritten. Review accepted and reason in the report. If the contract is absent, evidence is missing or any recheck fails, the output stays original. A report can contain the user's RTL. Keep run directories private.

Only use this contract for isolated unsigned two-state combinational modules exactly matching flow.candidates(width, operator)[0], widths 2–6, operators +, - or ?. It sets a virtual 2 ns clock, 0.1 ns I/O delays, 0.05 ns input transition and 5 fF load at the pinned Nangate45 typical corner. It cannot read a project SDC or detect external assumptions. If the design has other requirements, omit the contract. Unsupported bytes never enter EDA scripts. A second trial repeats mapping and STA using the same tools, then EQY and an independent simulator check the source rewrite. This is RTL-to-RTL proof. There is no separate post-map netlist proof.

## Reproduce the experiment

Run in a disposable clone so regenerated reports and checkpoints can be compared with the originals. Use the environment above. Optional PyTorch CPU 2.6.0 runs the separate decoder. Full tables and seed-level orders are in results/. Scores use cached evidence for exactly three proposals per input. Every policy may request two distinct proposals. The external eligibility filter precedes every policy. The two greedy llama.cpp agents receive one action token per attempt and a previous outcome on retry. There is no unconstrained editing or agent access to files.

```sh
git clone --no-local "$root" "$data/replay"
cd "$data/replay"
python3 bench.py train "$data/train"
python3 train.py
python3 scale.py
python3 bench.py test "$data/test"
python3 external.py "$data"/RTL-OPT-*/benchmark "$data/yosys-yosys-0.33/tests/simple"
python3 verify.py "$root"
# Optional external baselines require llama-cli b5046 and 2.24 GB of models
(cd "$data" && sh "$root/baselines.sh")
python3 compare.py "$data"/*.gguf
# Optional demo requires Pillow, imageio-ffmpeg and DejaVu Sans Mono
python3 demo.py
(cd paper && pdflatex main.tex && pdflatex main.tex)
```

verify.py checks NumPy arrays and compares per-input witnesses, metrics and fallback decisions, excluding runtime. The decoder independently checks exact checkpoint recovery. Tool versions and CPU math matter. Test receipts contain wall time, child CPU seconds and largest child RSS, which is not aggregate parallel memory. Scores record cumulative external CPU. See results/training.json and results/decoder.json for the separate training costs.

## Data and provenance

All byte-ranker training bytes come from original MIT fixtures reconstructed by bench.designs and flow.candidates. The arithmetic and mux source groups are synthetic, not separate mined repositories. Their split precedes width expansion, with four-bit mux excluded after development. Both independent upstream repositories are reserved entirely for evaluation. External files are hashed and tested for pass-through only. The comparator8 evidence folder includes transformed RTL with the upstream MIT notice. Technology libraries and Qwen weights are excluded. fetch.sh and baselines.sh pin their sources.

For an audited manifest, split.py reads JSON lines on stdin and groups all records linked by upstream repository, circuit family or exact SHA-256 before deduplication and deterministic assignment. Supply canonical IDs and reviewed licenses. Inspect near clones, third-party notices and small or empty splits before creating variants. The manifest tool does not infer licensing or prove circuit independence.

Prior work and reference implementations include [VeriReason](https://arxiv.org/abs/2505.11849), [ChipSeek-R1](https://arxiv.org/abs/2507.04736), [Alpha-RTL](https://arxiv.org/abs/2606.05253), [RTL-OPT](https://github.com/hkust-zhiyao/RTL-OPT), [TuRTLe](https://github.com/HPAI-BSC/TuRTLe), [LitGPT](https://github.com/Lightning-AI/litgpt) and [TRL](https://github.com/huggingface/trl). No upstream benchmark ranking is claimed.

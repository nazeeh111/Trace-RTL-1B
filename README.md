# Trace-RTL-1B • CPU pilot

**No 1B checkpoint or full training run.** This repository contains small scratch experiments, an offline optimizer for specific modular expressions, a controlled comparison and a negative transfer result. Read [the paper](paper/main.pdf), [model card](MODEL.md), [cost estimate](CAPACITY.md) and [25-second walkthrough](demo.mp4).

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

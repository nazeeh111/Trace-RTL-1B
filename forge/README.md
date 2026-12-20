# Verified synthesis of shared Boolean programs

[Trace-RTL-1B](SPARSE.md) is the optional 1,216-path circuit Transformer. Use its [installation instructions](SPARSE.md#local-inference) after completing the setup below. The core tools and compact models work without the expert download.

The standalone CPU release includes a small network trained from random initialization to emit Boolean instructions, a second learned model that guides the synthesis of shared words, and a separate experimental [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) adaptation. The adaptation underperformed compact models. The default uses the compact inverse policy. No dense 1B model has been trained from scratch.

See [learning to share logic](EXTENSION.md) for the extended experiments, model sizes, conditional pilot, exact targets and the repeated physical comparison.

## Run the optimizer

Use a local Linux x86-64 host with Python 3.12, GNU C++17 with POPCNT, GNU Make, Yosys 0.33 (2584903a060) and its ABC, EQY from tag yosys-0.33, Icarus Verilog with vvp and OpenROAD v2.0-17598-ga008522d8. Training the mapping teachers also requires OpenSTA 2.6.0 (aa598a2f14). The technology files are a separate download. The paths below start at the repository root.

```sh
python3 -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python3 -m pip install -r forge/requirements.txt
export OPENBLAS_NUM_THREADS=1
(cd forge/weights && sha256sum -c SHA256SUMS)
root=$PWD
d=$(mktemp -d)
(cd "$d" && sh "$root/forge/fetch.sh")
export LIB="$d/cells.lib"
make -C forge check
python3 forge/lift/check.py
python3 forge/optimize.py forge/examples/word_ops.v word_ops "$d/example" \
  --weights forge/weights/paired-f17-int8.safetensors --nangate45-2ns
cat "$d/example/report.json"
```

Use `result.v`. The proposal and intermediate netlists may have failed. The [original example](examples/word_ops.v) used 370.538 µm² in the reference flow. The [int8 run](results/word-ops-int8.json) used 274.246 µm² with +0.836020 ns setup slack. This is an illustrative synthetic case. The area is a mapped cell-area estimate. No silicon measurement was performed.

```python
from pathlib import Path
from forge.optimize import CONTRACT, Proposer, optimize
model = Proposer("forge/weights/paired-f17-int8.safetensors")
rtl, report = optimize(Path("forge/examples/word_ops.v").read_bytes(),
                       "word_ops", "fresh-run", weights=model, contract=CONTRACT)
print(report["accepted"], report["reason"])
```

Use trusted local Verilog and a fresh output directory. The runner executes external EDA tools without sandboxing them. Nothing in inference calls an external service. The contract requires a single combinational module with continuous assignments (including signed ports and constant ascending or offset ranges) or a restricted wildcard process with unsigned descending zero-based ports, binary unconstrained inputs, no environment assumptions, no special clock/reset behavior, no hold requirement, and the pinned typical Nangate45 library. The fixed virtual clock is 2 ns. Each input and output has 0.1 ns delay, input transition is 0.05 ns and each output load is 5 fF. Supplying the flag asserts that these constraints describe the intended job. Unsupported semantics, protected clock/reset/test ports, unknown constraints, proof failures and timeouts retain the source bytes. A fallback does not certify the source.

The acceptance path requires strict cell-area reduction and nonnegative setup slack on both sides. A second run starts from source bytes in a separate directory. It must agree on interface, hashes, area, slack and constant endpoints. The evidence includes Yosys SAT with defined inputs and undefined-value tracking, ABC equivalence checks from the reference to both technology maps, EQY and differential Icarus simulation. Only identical constant outputs may be excluded from timing. Use `python3 parity/fetch_rc.py "$d/platform"` followed by `--route "$d/platform"` on a fresh optimization to require a matched placement, buffer repair, detailed route, clean routing check, extracted SPEF timing and equivalence of both routed netlists. A timing rescue alone cannot replace RTL. The flow does not certify hold, power, manufacturing signoff or process corners.

A [restricted procedural front end](procedural.py) permits one `always @*` or `always @(*)` process in an unsigned ANSI module with up to 512 input bits and 128 output bits. Only blocking assignments to whole output registers are permitted. It rejects output reads, explicit sensitivity lists, assumptions, nonblocking assignments and storage. The elaborated process must be combinational with fully defined outputs. Through 16 input bits Icarus checks every vector. For larger processes, a [second translation](structured.py) tracks complete assignments through nested `begin`, `if` and ordered `case` statements with constant labels, requires a driver on every path, and emits width-matched continuous assignments. Yosys must prove those drivers defined and equivalent to the original on all binary inputs. This check shares Yosys's expression semantics. The separate candidate proof still uses the original process. Icarus additionally checks at least 4,096 distinct inputs for larger processes. The [tests](check_procedural.py) include missing paths, an arithmetic mutation, a name collision and an override after a branch.

The `--guarded` routing option adds headroom for detours to the selective sizing rule by considering predicted loads above 87% of the permitted capacitance. Use it with `--route`. Replays compare routed netlists, placement and routing DEF, and extracted SPEF after removing exactly one date line.

## Models and controls

| File in [weights](weights) | Role |
|---|---|
| `initial` and `pretrain3600` | Random and pretrained 80,645-parameter inverse gate policy |
| `paired-r17`, `paired-c17`, `paired-f17` | The same base continued on random observations, formal counterexamples or complete truth tables |
| `*-int8` | Per-output-channel weights for dynamic int8 linear inference |
| `word-initial`, `word` | Random and validation-selected 30,241-parameter cost-to-go networks |
| `lora-313` | Experimental pretrained adaptation with a rank-12 update to the last TinyLlama MLP and a conditional gate decoder |
| `source-313`, `target-313`, `pair-313`, `fixed-313` | Source, target, pairwise and frozen-transformer controls |

All checkpoint filenames have the `.safetensors` suffix. See [the license notice](weights/NOTICE) for the adaptation. Add `--approach shared-plus --scorer forge/weights/word.safetensors` to test shared-word decoding. The model predicts a cost for each successor specification. It can discover broadcast predicates that do not appear in the source. Its output passes through the same verification path. The gate tokenizer uses signal pairs and five operators. The first four are AND with the low two opcode bits indicating operand inversion. The fifth is XOR. [The symbolic grammar](lift/algebra.py) derives its instruction vocabulary by enumeration. [Continuous input tokens](backbone/circuit.py) for the pretrained experiment have independent semantics.

## What the experiments establish

On [synthetic problems](results/coverage.txt), training used only four-input truth spaces. A 12-expansion search with learned costs solved 154/160 three-input tasks versus 121/160 with the analytic priority. Five-input coverage was 85/160 versus 32/160. Paired program costs improved at three inputs and worsened at five. These are completed-program checks and nominal instruction costs. The 160 tasks per width are development diagnostics.

The first whole-circuit adapter preferred the implementation from the smaller design in 42.35% of 2,066 mixed-family cut comparisons. The unchanged compact network scored 59.97%. In [formal completion tests](results/programs) with the same privileged candidate divisors, that adapter recovered 1,160 functions, the unchanged network 1,534 and source supervision 1,709. The cut boundary comes from a pair of implementations and benefits every arm. This diagnostic cannot establish whole-circuit savings. [Direct mapping](results/local-cost.json) showed that a smaller whole design often has a larger local implementation. The [follow-up](results/local) uses only local area preferences that lose at most 20 ps and regularizes the policy. Its graph model reached 79.61% on 412 decisive comparisons against 73.30% for the unchanged network, while the LoRA arm scored 67.96%. The objectives differ. All these experiments use supervised or search-derived targets. There is no reinforcement learning.

The normalized [development RISC-V ALU](results/development-riscv.json) reached 797.202 µm² from 1,213.758 µm², with +0.721559 ns setup slack, using `paired-f17`. Disabling gate learning in that compiler yielded 881.790 µm² and the independent coding-agent compiler reached 821.408 µm². A subsequent analytic shared-control search reached 796.670 µm² on this block. The positive case does not establish a general learned advantage. Reconstruct the evaluation-only third-party source locally with [the original manifest](../blocks/README.md).

```sh
mkdir "$d/blocks"
(cd "$d/blocks" && python3 "$root/blocks/rebuild.py")
python3 forge/optimize.py "$d/blocks/designs/riscv_alu.v" riscv_alu "$d/rv" \
  --benchmark --weights forge/weights/paired-f17.safetensors --nangate45-2ns
```

`--benchmark` is restricted to recognized, digest-pinned research front ends. Equivalence is against the normalized binary instance with parallel-case directives stripped for the independent specification. It does not extend to original four-state or parameterized system behavior. Reproduction and negative results are detailed in [the training recipe](TRAINING.md).

## Combine proved programs and synthesize fresh cuts

```sh
python3 forge/optimize.py forge/examples/word_ops.v word_ops "$d/choice" \
  --nangate45-2ns --approach choice --int8 --beam 12 --limit 18 --discover 80 \
  --weights forge/weights/paired-f17.safetensors \
  --scorer forge/weights/word3000.safetensors \
  --prices forge/weights/prices300.safetensors
```

This run [reduced mapped area by 28.72%](results/stage2/word-discovery.json) on the example. The [experiment report](RESULTS.md) includes the larger training runs, search and quantization controls, CPU failures and detailed routing. `--weights` selects the gate decoder. `base24` is the 24,000-update model. `cut-area` and `cut-rank` are continuations of `paired-f17` on measured implementations. `--scorer` selects a shared-word value network. `--prices` selects the 15,396-parameter graph network for mapped costs. `--discover N` requests up to N additional cut synthesis problems. The `choice` path defaults to 65% learned gate prices. Its internal programs do not receive trial technology maps. The API accepts the same options with underscores. An extra MIP research backend in `choice/extract.py` uses the optional highspy package. The optimizer uses deterministic area flow.

`--proof bdd` is an optional alternative for difficult arithmetic cones. It checks exact ordered decision diagrams over all primary inputs on the ordered source, proposal and both netlists before and after normalization. Yosys checks definedness. The separate SAT and EQY arguments in this mode cover the normalized functions. Install SBY from YosysHQ/sby revision `85dd50b92a3acf170954a06f20f49e2162ce5273` for the PDR check. [Population count replay](results/stage2/popcount.json). Construction limits and timeouts keep the source. Neither decision diagrams nor the ordinary SAT path accept unknown-valued outputs.

When `--route` is requested, the default uses OpenROAD design and timing repair. Optional `--minimal` increments drive strength only for cells with electrical violations before setup repair, with unrestricted repair if this fails. Experimental `--targeted` instead temporarily locks electrically clean cells during repair. A tool failure while reconnecting a locked sink retains the source. Both sides always use the same sizing option. Fresh extracted timing, slew, capacitance, routing, equivalence and area checks remain in force. The research parser's exception for protected inputs applies only to digest-pinned benchmark shells with no use of that input in either graph, even in dead gates or aliases. All such ports keep their original interface. Ordinary optimizer inputs containing protected ports are declined.

## Synthesize an observed signal pair

The [joint synthesis study](JOINT.md) reports increased functional recovery and substantial losses against fixed folding on one development decoder. To try the standalone int8 Transformer, use the `$d/blocks` reconstruction above.

```sh
python3 forge/optimize.py "$d/blocks/designs/riscv_decoder.v" riscv_decoder "$d/decoder" \
  --benchmark --nangate45-2ns --approach relation --beam 4 --limit 7 \
  --weights forge/weights/operand-early-int8.safetensors
```

```python
from pathlib import Path
from forge.optimize import CONTRACT, Proposer, optimize
model = Proposer("forge/weights/operand-early-int8.safetensors")
rtl, result = optimize(Path("my_logic.v").read_bytes(), "my_logic", "my_run",
                       contract=CONTRACT, weights=model, approach="relation", beam=4, limit=7)
```

The inference path generates coupled gates, tests the edits together against all outputs, and checks the emitted RTL again in the independent audit. It never needs the original training store. The `--int8` option on `operand-early.safetensors` quantizes at load time. The `-int8` export is already quantized. This is a 356,577-parameter research model.

For a larger program search with learned area guidance, run

```sh
python3 forge/optimize.py "$d/blocks/designs/mor1kx_decode.v" mor1kx_decode "$d/compose" \
  --benchmark --nangate45-2ns --approach assemble --int8 --beam 12 --limit 18 \
  --weights forge/weights/paired-f17.safetensors --scorer forge/weights/word3000.safetensors \
  --prices forge/weights/phase9.safetensors
```

Add `--paired forge/weights/rel-local.safetensors` to add simultaneous changes to the program pool. Use `--route "$d/platform" --guarded` to require both designs to pass the additional routed checks with the same experimental sizing policy. Outputs under `check` or `replay` alone do not indicate final acceptance. See `report.json` and use only `result.v`.

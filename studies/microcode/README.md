# Building arithmetic circuits one gate at a time

[Six-page paper](../../paper/ordered.pdf) · [LaTeX source](../../paper/ordered.tex) · [Optimizer](optimizer.py) · [Proof and implementation records](results/scr1) · [Synthetic order study](../weave/results/ordered.json.gz)

On one 20-bit synthetic task, the starting program has 422 AND nodes. Each of two edits raises routed area on its own. In the right order, the two edits together give **427 AND nodes and 21.37% less routed area**. The order is important. Each step re-solves the unbuilt part of the circuit.

| Training case | Fixed | Root | First edit only | Second edit only | Pair | Reverse |
|---|---:|---:|---:|---:|---:|---:|
| 39 | 479.598 | 479.598 | 528.010 | 541.576 | 499.548 | 552.482 |
| 331 | 230.622 | 243.656 | 257.222 | 268.128 | 237.006 | 264.404 |
| 346 | 350.588 | 349.790 | 369.208 | 357.770 | **275.044** | 314.146 |

These are selected training examples, in µm² of standard cells under extracted setup timing. All 34 distinct trial runs passed. On 39 the root and fixed graph coincide. We screened one trajectory per synthetic training parent on the first 1,260 parents. Of 798 qualifying multi-step paths, 124 looked worse before getting better. Thirteen survived the stricter **mapped** comparison against the root, both singletons, the reversal and a fixed constructor. The order study measures what search can find. It gives no rate of neural discovery.

[An executable derivation](../weave/example_pair.py) shows why the edits in 346 can share an inverted wire and why that particular trick cannot implement full addition. The [inverse-image solver](../weave/program.py) keeps all three signals together and allows their internal coding to vary with the instruction. The neural component predicts the cost of each possible next gate under a shared deterministic way of completing the remaining logic.

## Run the INT8 optimizer

From the repository root use the [pinned environment](../../forge/README.md), including the Nangate45 library in `LIB` and the tools for independent proof. For the recorded example reconstruct the [CPU kit](../cpu/README.md), set `inputs` to the reconstructed directory and run `python3 studies/register.py "$inputs"`. Keep those processor files outside the repository.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
make -C studies all
for d in cubes lanes invent tiles rails weave; do make -C "studies/$d"; done
run=$(mktemp -d)
id=scr1_pipe_ialu
src="$inputs/designs/$id.v"
python3 studies/microcode/optimizer.py "$src" "$id" "$run/first" --benchmark --nangate45-2ns
python3 studies/microcode/optimizer.py "$src" "$id" "$run/again" --benchmark --nangate45-2ns --replay "$run/first"
cmp "$run/first/result.v" "$run/again/result.v"
```

For user circuits omit `--benchmark`. Use `--nangate45-2ns` only for the exact documented binary combinational timing contract. For mandatory physical acceptance, pass `--route "$platform"` to both commands with the [verified routing files](../../forge/README.md). The default verifies mapped improvement. Unsupported designs, missing constraints or incomplete checks retain the input. The optimizer writes `result.v`, `report.json` and per-attempt evidence. A separate program can use `optimize(source_bytes, top, directory, contract=CONTRACT)` and `replay` from [optimizer.py](optimizer.py). Invoke them in dedicated processes because the frozen verifier uses process-wide limits and a temporary runner binding. There is no clock, reset, retiming or assumption rewrite.

## Processor development result

| SCR1 integer unit | Mapped µm² | Setup ns | Routed µm² | Extracted setup ns |
|---|---:|---:|---:|---:|
| Best feasible mapping of eight on the original | 1324.414 | +0.187527 | 1834.070 | +0.174417 |
| Greedy gate construction | 998.032 | +0.036777 | **1306.060** | +0.139877 |
| Learned gate construction | **977.550** | +0.005795 | 1386.126 | +0.189983 |

The [one-attempt run](results/scr1/optimizer.json) took 400.12 CPU seconds including 8.52 seconds for proposals. [Independent replay](results/scr1/replay.json) took 309.29 seconds. The extra paired layout check reused the repeated original layouts and reran both candidate proofs and routes twice. The learned result loses to greedy after electrical repair. Other design choices, including how we implement the shifter and carries, also changed. This is a previously examined processor block. Neither this example nor the synthetic study updates the [frozen CPU evaluation](../CPU.md).

Run `python3 studies/microcode/check_scr1.py` for a consistency check or `bash studies/microcode/reproduce_scr1.sh "$inputs" "$platform" "$run/full"` to reconstruct the selected comparison from source. The latter explicitly repeats the development screens, Yosys SAT, EQY, mapped equivalence, placement, routing and extraction. Its independent [stage audit](overhead.py) measures the reported growth during electrical repair.

## Training and evaluation

This release adds **73 compact fits** with initial, trained FP32 and INT8 exports. These networks are separate from the [sparse billion-parameter Transformer](../expert/SPARSE2.md). There is no pretrained adaptation or reinforcement learning in these fits. The inputs are finite truth tables and compiler features. The gate vocabulary and encoding are part of the source. Only original synthetic training tasks were used. The generator excludes collisions by canonical small-word signatures and separates families before producing alternatives. We reserve the transfer split. The two selection panels in the paper are development data with three shared families.

| Study | Fits | What the model must predict |
|---|---:|---|
| [Instruction and operand expressions](../invent/results) | 30 | Which interpretations can share the same gate |
| [Shared hidden functions](../tiles/results) | 6 | Consequences of changing an intermediate truth table |
| [Carry composition](../rails/results) | 10 | How to represent intervals used by later carries |
| [Backward programs](../weave/results) | 18 | The next gate and the remaining implementation cost |
| [Movement and padding](../rotation/results) | 9 | Where a switch network can discard an unused path |

The 91,781-parameter [joint checkpoint](../weave/results/val50joint) powers the CLI. It learned on 934 parents with 90 internal validation parents. Its direct mapping readout lost 2.19% in the first 96 selection cases against fixed price. The graph-only model gained 0.39% there and 0.80% on the next 128. Retraining on additional trajectories lost 0.18% in the latter panel. On the switch problem a learned INT8 correction ended 1.045% above the proxy optimum versus 0.607% for greedy. Training on physical outcomes is still experimental.

```sh
python3 studies/archive_programs.py
python3 studies/program_receipts.py
python3 studies/sequence_receipts.py
python3 studies/weave/example_pair.py
bash studies/reproduce_programs.sh "$run/training" "$platform"
```

The last command regenerates the parent manifests and examples, measures hardware alternatives, refits all 73 networks, and compares the new decisions and export bytes. It can take many CPU hours. Repeat the same command in the same trusted output directory to resume. Training uses private local optimizer state for recovery. Only portable SafeTensors and JSON files are published.

The seven mapping panels total 5,216 parent observations, including repeated parents across experiments, 35,077 decisions, 29,515 graphs after deduplication within a parent and 883 negative slacks. The reports record 14,100.20 CPU seconds for those panels and 7,985.97 for the 73 fit invocations. Resumed fits can omit earlier time. These are partial costs. Do not add studies with overlapping histories. The order audit bills 3,603.35 seconds for sampled histories, 457.48 for additional mappings and 2,724.33 for the 34 physical runs. No GPUs were used.

`program_receipts.py` prints the strategy, count identical to reference, valid count, pairwise timing-feasible count, wins, losses, mean graph saving, mean signed mapped saving on valid pairs, mean nonnegative mapped saving across all parents, and tracked proposal seconds. Zero is printed where separate proposal timing is unavailable. Graph and area percentages have different denominators. All comparisons are research measurements under the specified library and constraints.

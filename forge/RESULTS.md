# What transfers from circuit training

These experiments use a CPU host, one typical Nangate45 corner and the [fixed timing contract](README.md). All CPU blocks in these tables are **development** cases. We report circuit-level wins separately from successful completion of isolated Boolean functions. No result here measures silicon. The raw [replay records](results/stage2) include timing, process costs, digests and failed controls.

## Learning a sequence of gates

The inverse policy treats signals as observable truth columns. It scores a pair of columns and a Boolean operator. Every step changes the available columns, so a decoded sequence can implement a network absent from the input. A nominal gate budget and the exact care mask bound each problem. We verify every returned solution. For partial functions, only a recomposed and separately proved result can enter a whole circuit.

[24,000 updates](results/stage2/inverse24.jsonl) processed 3,072,000 generated examples in 7,793.58 CPU seconds and 8,421.93 elapsed seconds, including validation and restart segments. This separate checkpoint is `base24`. The smaller continuation study starts at step 3,600. On the same 1,100 development functions, across seeds 17, 42 and 93, the random-observation arms solved 998, 998 and 996. The counterexample arms solved 998, 1,000 and 995. With access to the full truth tables the counts were 1,057, 1,058 and 1,055. The [individual records](results/stage2/paired-eval.jsonl) give little reason to favor counterexample training at that observation budget. Formal checking remains mandatory.

For a second experiment, we collect several proved paths for harder cuts and measure their isolated implementations. At each partial program we retain **all** possible next gates from the observed completions and compute each gate's best witnessed continuation. This avoids penalizing interchangeable independent instructions. Unseen choices have no pairwise cost target. The [first training subset](results/stage2/cut-rank.json) has just 370 solved training tasks, yielding 2,952 states. The comparison below uses two separate mixed synthetic circuit families, 512 tasks chosen by digest, and 236 partial specifications. Cut deduplication handles signed truth columns and reordered divisors. Arbitrary permutations of primary inputs may still yield functionally related examples. This is a development diagnostic.

| Search policy | Width | Solved / 512 | States expanded | CPU seconds for decoding |
|---|---:|---:|---:|---:|
| Random initialization | 4 | 8 | 8,496 | 10.02 |
| Folding heuristic | 4 | 100 | 7,534 | 3.88 |
| Entropy heuristic | 4 | 107 | 7,551 | 2.89 |
| Frozen full-observation policy | 4 | 297 | 6,504 | 7.06 |
| Frozen full-observation policy | 8 | 306 | 12,398 | 13.84 |
| Continued with best-area choices | 4 | 312 | 6,526 | 8.12 |
| Continued with additional ranking loss | 4 | 313 | 6,529 | 6.84 |
| Same ranking policy in int8 | 4 | 313 | 6,541 | 7.84 |

The ranking policy gained 18 cases and lost two versus the width-four frozen policy. On 295 common solutions it won 14 area comparisons and lost 11, with a mean saving of only **0.04%**. The coverage difference is more convincing than the area effect. The [test record](results/stage2/cut-test.json) includes every arm, pairwise comparisons, peak RSS and total evaluation CPU time (71.7 seconds including shared measurement). Each implementation uses one isolated network inside a batch of independent functions. It omits interference from neighboring logic. Counts are successes under fixed search budgets, with no reward for a failed program.

## Learning from implementation

Mapping erases intermediate expressions. We simulate to propose correspondences between pre-map signals and cells, then prove each correspondence with a SAT solver. Any unmapped cell passes its cost forward along its fanouts. All costs sum to the cell area. A bidirectional graph network predicts those local costs and aggregate area and delay from the input graph alone. A second SAT sweep aligns equivalent nodes from multiple programs before cost-based extraction. The `choice` optimizer supports both that extraction and insertion of fresh learned programs. The [word example](results/stage2/word-discovery.json) found 66 solutions from 80 requests. Its int8 configuration mapped from 370.538 to 264.138 µm² with 0.704597 ns slack. It is a synthetic worked example.

The snapshot through seed 599 contains 2,979 unique graphs. The timed split includes 1,833 fitting, 318 validation and 711 mixed-family graphs. The following metrics use 1,284 decisive area pairs on those mixed-family graphs. Regret is the mean relative excess area of choosing one implementation versus the smallest in its group, irrespective of timing. Predictions alone never authorize a change.

| Objective | Pair accuracy | Selection regret |
|---|---:|---:|
| Node count | 61.22% | 5.29% |
| [Graph loss alone](results/stage2/no-credit.json) | 62.15% | 6.25% |
| [With local charges](results/stage2/prices600.json) | 65.97% | 5.23% |

[Removing message passing](results/stage2/no-message.json) still gives 65.58% accuracy. These results leave the role of the deeper architecture unsettled. The [separate TinyLlama experiment](results/stage2/lane-adapter.json) trained a rank-12 residual update and readout on shared control programs. Across [160 five-input problems](results/stage2/adapter-validate.json), full adaptation solved 87, a shuffled context 87, turning the update off 103 and a local model 103. It is a pretrained adaptation. No dense billion-parameter training occurred in these runs.

## When physical implementation changes the answer

The second and third columns are mapped cell area and setup slack. The last two columns use placement, port buffers, OpenROAD electrical and setup repair, detailed routing, extracted parasitics, fresh STA and a separate logical check. Each group uses a fixed floorplan, density, repair settings and library. Die sides are 72 µm for the ALUs and 64 µm for the other blocks. The labels describe different development runs and **cannot** be pooled as a single frozen policy. The compiler column entries come from an [independently written coding-agent optimizer](agent/README.md).

| Block and implementation | Mapped µm² | ns | Routed µm² | ns |
|---|---:|---:|---:|---:|
| [RISC-V ALU](results/stage2/riscv-alu.json) original | 1213.758 | 0.424 | 1607.172 | 0.577 |
| Compiler | 821.408 | 0.508 | 1037.666 | 0.529 |
| Without learned gates | 881.790 | 0.838 | 1277.066 | 0.829 |
| Full-observation gate policy | 797.202 | 0.722 | 1183.168 | 0.659 |
| [Hazard3 ALU](results/stage2/hazard-alu.json) original | 1149.652 | −0.916 | 1564.346 | 0.161 |
| Compiler | 1023.568 | 0.374 | 1317.232 | 0.601 |
| Without learned gates | 966.910 | −0.053 | 1249.668 | 0.256 |
| Step-3,600 gate policy | 986.062 | 0.278 | 1253.924 | 0.547 |
| [OpenRISC decode](results/stage2/openrisc.json) original | 213.598 | 1.413 | 406.182 | 1.377 |
| Compiler | 189.126 | 1.330 | 364.686 | 1.335 |
| Fixed gate prices | 192.318 | 1.297 | 356.706 | 1.256 |
| Learned gate prices | 184.604 | 1.349 | 369.740 | 1.367 |
| [Hazard3 shift](results/stage2/barrel.json) original | 420.812 | 1.347 | 500.080 | 1.265 |
| Fixed gate prices | 395.808 | 1.348 | 510.188 | 1.246 |
| Learned gate prices | 386.232 | 1.365 | 527.744 | 1.259 |

The RISC-V ALU loses its lead over the compiler after resizing. Hazard3's original ALU misses the mapping contract, so the optimizer retains the original and the physical experiments there are diagnostic. For the shifter, the repair pass resized 67 cells in the learned candidate and nine in the original. A routed job keeps the original. On a separate paired run, restricting initial sizing to electrically violating drivers yielded 493.962 vs 452.998 µm², an 8.29% routed saving over the original. The fixed-price route encountered an OpenROAD error while disconnecting a locked sink. This alternative flow cannot establish an advantage over fixed prices. The barrel compiler emitted the original, which contains unsupported constructs for a replacement and gets no credit. The [population count](results/stage2/popcount.json) uses a decision-diagram certificate for a case where direct proof timed out. Its 341.278 to 325.584 µm² result ties the compiler.

The [Qwen2.5-Coder 1.5B](results/stage2/control-q25.json) and [Qwen3.5 2B](results/stage2/control-q35.json) controls generate programs in a constrained language with implementation and counterexample feedback. They have three attempts each. For the RISC-V ALU, Qwen3.5 moved from 959.462 to 800.660 µm². The third proposal failed. A fixed implementation in development also achieved 796.670 µm². These are screening measurements. No superiority claim follows from picking the best run of any method.

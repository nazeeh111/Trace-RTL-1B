# Learning to build a steering network

See [new construction experiments and matched controls](CONSTRUCTION.md) for learned control permutations, hidden logic with exact correction, nonmonotone search and the combined word and gate optimizer.

The action is a change of coordinates followed by elimination of a group of selector bits across an entire vector. This can build new multiplexing networks. A reversible change in the addressing logic can expose repeated or complemented subexpressions in later layers. We emit the address logic too and charge it in the implementation. See [the constructors](routing.py), [the analytic solver](oracle.py) and [the planner](planning.py).

## Use on local RTL

Use a dedicated process and the [pinned toolchain and contract](../../forge/README.md). This research interface takes a self-contained, trusted, purely combinational two-state module. It cannot authorize silent changes of state, reset, protocol, don't-care or clock assumptions. Use a different destination on each invocation and inspect `report.json`. A missing agreement to the supported constraint set, unsupported logic, failed proof or inconclusive comparison must leave the original in place. Never deploy an intermediate proposal from the directory.

```sh
make -C studies
s=studies/steering
python3 "$s/circuit_bus.py" "$src" "$top" "$work/first" --nangate45-2ns \
  --policy "choice@$s/results/check/int8.safetensors" --benchmark
python3 "$s/circuit_bus.py" "$src" "$top" "$work/again" --nangate45-2ns \
  --replay "$work/first" --benchmark
```

Replay applies to an accepted result. Pass `--route "$platform"` **to both commands** for the additional Nangate45 physical checks. Otherwise the comparison stops at cell mapping and static timing. Use `--policy axial` for the classical solver. From Python call `circuit_bus.optimize(source_bytes, top, directory, policy=..., contract=circuit_bus.CONTRACT)` and `circuit_bus.replay(source_bytes, top, first_directory, new_directory, contract=circuit_bus.CONTRACT)` in isolated main-thread workers. Each returns the selected bytes and the receipt. The eight mapping references, whole-module SAT and EQY and independently checked winner come from the [strict wrapper](../expert/frontier_rtl.py). This local policy is an INT8 apprentice trained on generated specifications. It is separate from both the trajectory models and the [sparse Transformer](../../forge/SPARSE.md).

For one **previously examined** OpenC906 alignment block (`aq_fadd_shift_sub_h_double` in the [CPU kit](../cpu/README.md)), the choice policy and axial solver produced byte-identical graphs, reducing the subject graph from 2,998 to 808 AND nodes. The learner deserves no incremental gain here. The [independent follow-up](results/shifter) measured 601.426 µm² and +1.243994 ns routed versus 2,028.516 µm² and +1.247976 ns for the default and 2,218.440 µm² and +1.206745 ns for the alternative selected before routing. This is one routed case study, with no silicon measurements. `shifter.py` tests consistency and rejects tampering with the archived receipts. Re-run the tools with locally reconstructed RTL for new evidence.

## Does learning downstream cost improve construction?

[Specifications](tablegen.py) have disjoint families assigned before variants and cross-partition duplicate filtering. The [compressed ledger](results/measured.json.gz) holds 13,296 programs on 840 training and 140 development parents. They realize 12,893 distinct graphs within parents. 41 programs fail timing. A 38,692-parameter network exchanges messages along each partial construction sequence. It learns from actual mapping and timing consequences and differences between competing programs. It runs inside a width-two search with three completions. `recheck.py` also tests the stripped structural, static, blind, regression-only and shuffled controls. The 224 transfer parents are outside this study.

The selected INT8 predictor gives 4.28% mean regret on the measured development pools and selects an optimum for 64 of 140. It detects zero of five timing violations. Never use its predictions as acceptance evidence. The separate construction experiment spends one external implementation per method per design. The ability to choose among multiple cheap internal completions already constitutes search.

| Method | Mean saving from fixed | Proposal CPU s |
|---|---:|---:|
| Axial dynamic program | 21.86% | 2.07 |
| Recode then solve | 25.15% | 25.69 |
| Analytic search | 24.55% | 9.97 |
| Learned, reject estimated increases | 24.91% | 12.06 |
| Learned, allow increases | 25.27% | 12.45 |
| Shuffled scores | 6.83% | 17.37 |

The [paired accounting](results/paired.json) clips late or larger proposals to the original fixed construction. Size is isolated mapped area. The unrestricted learner wins 50 and loses 56 against recoding plus DP. Its 0.12 percentage point edge from the common reference has a descriptive 95% bootstrap interval of −1.57 to +1.91 points. Relative to the recoded solution itself it loses 1.90% on average. Of 23 plans crossing an estimated cost increase, 13 beat restricted search. These are increases in a provisional estimate. They do not establish a physical cost barrier. The earlier 48-case search is included separately. Both use development families with correlated instances and repeated model selection. No unseen CPU, matched CPU-time or routing advantage follows.

## Reproduction

After building, run `bash studies/steering/reproduce.sh "$scratch"` in the pinned environment. This regenerates specifications, re-emits all graphs, reconstructs the measured training ledger, replays quantized and floating predictions, recomputes plans and retrains seven models including controls. Pass `build` as the second argument in a fresh directory for new oracle, apprenticeship, intervention and measurement runs. Those runs take substantially longer. SQLite jobs resume at parent boundaries. For independent remapping of the published decisions use `python3 studies/steering/evidence.py --remap` and `python3 studies/steering/recheck.py --remap`. Validation uses exact scores in the pinned CPU environment. Timing measurements and wall times can vary. Only trusted locally generated checkpoints should be resumed.

# Independent coding-agent baseline

This is a hand-written CPU logic optimizer. It uses no weights, learned per-design parameters, network services, technology library, timing engine or trial technology maps at proposal time. The agent developed its rules on the 16 normalized modules whose source hashes appear in `results.jsonl` and on synthetic guards. Those measurements are development results. None count as blind evaluation.

## Usage

Run with Python 3 on Linux. The proposal process needs Yosys 0.33 and its `yosys-abc` on PATH and a writable working directory.

```sh
python3 rewrite.py INPUT.v TOP OUTPUT.v
python3 rewrite.py INPUT.v TOP ALT2.v --variant 2
python3 rewrite.py INPUT.v TOP ALT3.v --variant 3
```

Omitting the variant selects the primary policy. Each invocation emits one RTL proposal. Use the second and third variants only in a separate three-implementation comparison. No target feedback is used between proposals. A 25-second wall timer covers parsing, optimization and rendering. Subprocesses run serially.

The input contract is trusted, flat, standalone, two-state combinational RTL already normalized by Yosys with processes lowered, hierarchy flattened, optimization applied and undefined values resolved by the caller. The program never sets unknown inputs to zero. It preserves port order, direction, bit ordering and width. It rejects unsupported cells, including state, unhandled unknown bits and wide variable products. Unsupported inputs and tool failures return the original bytes. A successful proposal still requires independent proof, timing, mapping and fallback by the evaluator. This program does not authorize a hardware change.

## Algorithm

* `compiler.py` builds a Boolean graph using Yosys JSON for syntax and widths. It flattens eligible arithmetic trees modulo their output width, compresses equal-weight bits, schedules carries, and recodes multiplications by constants into signed digits.
* `passes.py` propagates observability backward from all outputs. Only mux branches narrow the masks. Shared resources use selectors computed on the original cone. Disjointness follows from exact truth tables over at most 14 inputs or incompatible mandatory literals. A single input bit or two-input expression may replace a complex selector when it separates the two care sets.
* For mutually exclusive addition and subtraction, the primary policy tracks a carry or borrow bit. If the operands are `a, b` and subtraction is selected by `s`, the next bit is the old carry or borrow when `a ^ b ^ s` is true, and `b` otherwise. The sum bit is `a ^ b ^ carry_or_borrow`. The same identity handles independent conditional inversion and carry-in with initial state `invert ^ cin`.
* Exclusive barrel shifters share one chain with optional input and output reversal. Parallel mux factoring merges repeated arms, shares min/max selection, and splits repeated bitwise cones into four scalar cofactors reused across the bus.
* `graph.py` handles complemented-edge hashing, AIGER exchange with checked input and output identities, and recovery of muxes and parity gates. The primary policy scores its direct graph plus three fixed, technology-independent ABC restructuring sequences. Its structural proxy adds the AND node count to twice a Boolean operator cost, charging two units for a mux or XOR and one for AND. Depth above 32 increases the score. Weak predicted changes to simple Boolean graphs may be discarded. Variants 2 and 3 use alternative carry structures and ABC sequences. The complete decision rules are in `rewrite.py`.

## Reproduction on development modules

Supply the two development directories, each with one normalized Verilog file per top and the basename equal to the top name. Set LIB to the benchmark Nangate45 liberty with matching tech and macro LEFs adjacent. The development harness additionally requires EQY and OpenROAD. It uses two independent workers. The directory names below are placeholders.

```sh
python3 guard.py
python3 dev.py fresh base,1,2,3 --eqy --dir /path/to/cpuset/designs --dir /path/to/realbench/designs
python3 summary.py fresh --dir /path/to/cpuset/designs --dir /path/to/realbench/designs
```

`guard.py` runs SAT miters for signed, mixed-width and index-order cases, resource sharing, shifts, arithmetic and control. It also checks byte-preserving rejection. The archived run passed 33 binary proofs and nine passthrough checks. An initial synthetic mux fixture had an unknown default before normalization. The regression now applies the specified normalization to supported fixtures and leaves rejection cases untouched.

`dev.py` maps each candidate separately using Yosys synthesis without its built-in ABC step, then ABC with the same liberty. OpenROAD runs pre-layout maximum-delay STA using a virtual 2 ns period, 0.1 ns input and output delays, 0.05 ns input transition and 5 fF output load. It records child CPU time for proposals, seconds of wall time for mapping, timing and proof, and any setup warnings. Source proofs use a Yosys SAT miter and a separate EQY job. The time limits for these two jobs are 18 and 24 seconds respectively. Unverified results, copies, timing misses on either design, STA warnings and non-improvements receive zero credit. `summary.py` regenerates every qualifying candidate, repeats both proofs, remeasures the original and candidate in fresh directories, and requires exact agreement. Reported gains are unweighted percentages across all 16 development cases. No routing, extracted delays, hold signoff or hardware measurements are included.

## Development measurements

Development ran on 2026-12-19 from 17:20:38 to 17:48:20 UTC through the end of replay. Early experiments compared carry schedules, ABC sequences, shared arithmetic, mux observability, bitwise cofactors and a small sparse-cube experiment. The latter expanded most graphs and was dropped. An early ABC round trip lost port labels and was rejected. The final exchange explicitly saves and checks every AIGER name. The program uses the same structural rules on all modules.

| Development module | Standard area (µm²) | Primary area (µm²) | Gain | Primary slack (ns) |
|---|---:|---:|---:|---:|
| hazard3_branchcmp | 143.640 | 118.636 | 17.41% | 1.312780 |
| riscv_alu | 1213.758 | 821.408 | 32.33% | 0.507905 |
| riscv_decoder | 94.164 | 73.682 | 21.75% | 1.454407 |

These three gains repeated after regeneration. Primary mean savings were 4.468% across all 16 modules. Six originals were copied, three encountered STA warnings, two SAT proofs timed out on gray conversion and population count, and one verified proposal increased area. The remaining case, hazard3_alu, went from 1149.652 to 1023.568 µm² and from −0.915676 to +0.374063 ns slack. It received zero credit because the original missed timing. All three variants combined reached 4.491% mean savings by additionally improving or1200_reg2mem by 0.375% in variant 3. The development sample was used to select rules, so these averages cannot establish transfer.

The primary policy used 11.10 CPU seconds in total across 16 proposals, with maxima of 1.51 CPU seconds and 2.47 wall seconds per module. The alternatives used 5.48 and 6.94 CPU seconds in total. No GPUs were used. The 64 final development jobs including the standard synthesis baselines, verification and timing took 496.42 CPU seconds and 370.08 wall seconds. Independent replay took 79.43 CPU seconds and 59.94 wall seconds. The largest reported child peak was 171808 KiB. Preliminary harness runs used an additional 898.79 child CPU seconds. The figures exclude ad hoc interactive diagnostics. See `cost.jsonl`, `guards.json`, `results.jsonl`, `results.replay.json` and `results.summary.json` for the counters, hashes and failures.

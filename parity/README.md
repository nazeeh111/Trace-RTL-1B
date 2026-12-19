# Direct synthesis of shared memory parity logic

This is the primary research release. A 4,225-parameter network chooses which XOR to create next. It sees other unresolved parity equations and can learn that the most immediately reusable pair may consume future opportunities. The model predicts the expected quality of a completion. It does not generate unrestricted Verilog. The training target is logic sharing, with area and timing checked by EDA after construction.

The frozen seed-11 model saved 17.39% mean mapped area over ordinary synthesis on eleven OpenTitan circuits. Relative to a rollout heuristic the figure is 3.38%. On five independent nonduplicate functions, it beat 2,048 random greedy restarts twice and tied three times, averaging 1.62% smaller. Both wins are A2O syndrome blocks. The full model improves on the local learned ablation by only 0.14% there. This limits the evidence for the context mechanism outside the development family.

## Use a new memory check matrix

Install the Linux tools listed in the root README, a C++17 compiler, a CPU with POPCNT, Python 3.12 and NumPy. Set LIB to the absolute path of the pinned Nangate45 cells.lib with both companion LEFs. The example uses an original 16-bit memory parity map. Each integer selects a subset of input bits. The module returns the original data in the low bits followed by the check bits in argument order.

```sh
# Start at the repository root
export OPENBLAS_NUM_THREADS=1
data=$(mktemp -d)
root=$PWD
(cd "$data" && sh "$root/fetch.sh")
export LIB="$data/cells.lib"
cd parity
sh build.sh
python3 memory.py local_memory 16 0xaaaa 0xcccc 0xf0f0 0xff00 0xace1 0x632f > "$data/input.sv"
python3 optimize_ecc.py "$data/input.sv" "$data/run" --contract binary-2ns
cat "$data/run/report.json"
python3 test_proof.py
```

The Python API is optimize_ecc.optimize(source_bytes, fresh_directory, 'binary-2ns'). It emits result.sv, report.json, an accepted trajectory, independent run directories, mapped netlists, proof coefficients and STA logs. Guard your run directory. It contains copies of your input and the technology files. Keep custom input in the exact canonical form from memory.module. This deliberately restricts the interface, syntax and assumptions. It supports 8–128 inputs and 5–12 nonempty check rows. The CLI also supports the pinned OpenTitan encoder bytes. A normalized wrapper is not a drop-in replacement for an upstream RAM, FPGA macro or processor.

Only assert the contract for two-state combinational behavior with a virtual 2 ns clock, 0.1 ns input/output delays, 0.05 ns input transition, 5 fF load and the pinned nominal library. No reset, clock, unknown state, external assumptions, user SDC, power or hold requirements can be added. The CLI checks pre-layout setup and area. It does not check routing automatically. Missing evidence or failure preserves the original. Unknown modules, including sequential logic, do not enter tool scripts.

## Formal scope

The checker reads Yosys netlists both before mapping and after expanding mapped cells with Liberty Boolean functions. Each wire is an integer coefficient vector over all inputs plus a constant bit. Defined wiring, scalar XOR, XNOR and NOT are exhaustive for the accepted fragment. Unknown constants, other cells, cycles, missing drivers, wrong ports or differing output forms fail. Each input is a distinct basis vector. XOR combines vectors by symmetric difference and inversion toggles the constant. Induction over the graph establishes all-input binary equivalence, conditional on correct elaboration and cell models. This is a specialized proof checker, not a solver certificate. The simulator also checks zero, each basis vector and 256 random patterns. A separate direct EQY pass covers the five compact files in eqy-results.json. The optimizer repeats construction, proofs, mapping, simulation and STA in a fresh directory and requires identical candidate bytes and metrics. Signoff and library qualification remain outside scope.

## Reproduction

Use a disposable checkout. The commands assume the shell above and the parity directory. Generated tables are small, with temporary per-design work deleted after evaluation. Use new output paths for new experiments because the evaluator resumes already completed file names.

```sh
python3 fetch.py "$data/ot"
mkdir "$data/ind"
(cd "$data/ind" && python3 "$root/parity/independent_sources/rebuild_ecc.py")
python3 evaluate.py "$data/ot" "$data/map"
python3 evaluate.py "$data/ot" "$data/search" agent restart8 restart256 sample8
python3 evaluate.py "$data/ot" "$data/scale" wide-11 restart2048
python3 evaluate.py "$data/ot" "$data/other" teacher arrival
python3 independent.py "$data/ind" "$data/ot" "$data/transferred"
python3 evaluate.py "$data/ind/matrices" "$data/teacher" teacher
python3 summarize.py "$data/map" "$data/search" "$data/scale" "$data/other"
python3 eqy_check.py "$data/ot/22_16.sv" "$data/ot/28_22.sv" "$data/ot/39_32.sv" "$data/ind/matrices/secded_ram8.sv" "$data/ind/matrices/secded_ram16.sv"
# Aggregate bundled per-design records
python3 results.py
# Physical experiments. Use an empty working directory for each run.
python3 fetch_rc.py "$data/rc"
python3 physical.py "$data/ot" "$data/rc" "$data/physical" 39_32 72_64
python3 physical.py "$data/ind/matrices" "$data/rc" "$data/holdout" a2o_syndrome72
```

Routing uses a fixed 64 by 64 micron die and the same core, I/O buffering, automatic pin placement, placement density, metal layers, routing settings and extraction rules. OpenROAD reports cell area rounded to square microns. The floorplan snaps to sites. The tool warns about missing one-site filler cells. Zero detailed-router violations and post-SPEF positive setup slack do not constitute fabrication signoff. There is no PDN, package, clock tree, power analysis or hardware measurement. The A2O route is a selected follow-up after mapped results. Physical numbers for its five variants, including the post-route affine checks, were reproduced in a clean clone. Timing is read in a fresh process from final Verilog and SPEF.

## Training

```sh
sh reproduce.sh "$data/labels"
sh scale.sh "$data/larger"
```

The C++ teacher uses seeded synthetic incidence matrices, no downloaded RTL. Four random streams yield 12,000 decision states each. The first three train the scorers and the last supplies validation. Each decision has 12 competing continuations evaluated with three randomized greedy rollouts. At most ten sequential decisions come from one synthetic matrix. They are correlated samples. An exact byte check found one repeated ordered 12-action feature array within training and none between training and validation. An equal feature array does not necessarily imply the same circuit. The generator is shared across those streams. OpenTitan and the independent repositories are evaluation-only. Transfer checks row and column permutations, with equivalent files retained in the raw logs but excluded from the five-case comparison.

Each model has signed INT8 and float32 exports. The machine-local .state files checkpoint Adam moments and parameters atomically each epoch. To reproduce the recovery test start with no local state, run learn.py with arguments "$data/labels" full 11 6, then repeat with 12 epochs. Resuming yielded exactly equal float arrays and quantized exports. The larger model uses 72,000 training and 24,000 validation decisions with wider inputs and different density. It underperforms the smaller one. No pretrained adaptation or reinforcement learning is used. Arrays and checkpoint logs are generated under models/. Keep each data stream and model name paired when resuming.

## Evidence and controls

* mapped, scaled, search, teacher_eval and arrival record eleven circuits per comparison. The network, local-only control, linear control, deterministic containment rule and agent each produce a single candidate. The agent independently wrote coding_baseline.py from the input/output contract without access to trained scores or benchmark files. Only the input size guard was widened for the 8-bit independent circuit. Its development cost is excluded. It is one coding-agent implementation, not a survey of commercial agents.
* The teacher chooses among up to 12 moves by three greedy rollouts per move. The restart control ranks 2,048 full constructions by XOR count. Both receive one final technology mapping, as does each other policy. This matches implementation calls, not CPU time. The wall times reflect concurrent processes. Eight noisy network samples produced the same mapped means as one pass. A separate exploratory depth penalty raised the minimum OpenTitan slack from 0.502 to 1.385 ns with mean savings of 17.24%. It was added after inspecting timing and is not the primary policy.
* transfer, independent_teacher and independent_sources describe all seven external wrappers. VeeR EH1 and RAMB36E2 matched OpenTitan up to permutations. Timing of the native RAMB36E2 control was inconclusive, so no native gain is credited. The wrappers measure the check equations only. Native structure and canonical equations can produce different synthesis baselines.
* intervention.json measures a synthetic intervention on context. Both candidate pairs have the same overlap and support sizes. Holding the operands fixed and resampling their neighbors tests sensitivity to future sharing. The gap is measured in expected gates under rollouts, not realized physical area.
* Training logs include process peak RSS and CPU seconds. Labels for the primary experiments took about 24 child CPU seconds, full-11 training 10.91 CPU seconds, and the first seven-method OpenTitan table 164.26 child CPU seconds. The 7-source transfer run used 145.15 child CPU seconds. The larger retraining used 41.16 CPU seconds excluding labels. The receipts folder separates runs and physical logs. No paid accelerators or GPU hours were used.

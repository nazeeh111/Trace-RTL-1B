# Model card for Trace-RTL-1B

## V4 optimizer

V4 continues the 1,000,525,006-parameter sparse V3 checkpoint. One of 1,216 experts and the shared network participate in a decision, activating 1,309,006 parameters. [Training and export](studies/outcomes/README.md) cover 90,209 synthetic fitting records and updates to 484 experts. The other 732 retain V3 values. [V4 archives](studies/outcomes/results/archives.json) contain signed INT8 low-rank parameter differences and require the V3 parent. This is a continuation of the from-scratch circuit model. The model consumes numeric local circuit states. It cannot read arbitrary HDL or chat prompts.

The [local optimizer](studies/transfer/REGISTRATION.md#local-use) combines V4 with separate arithmetic, logic construction and cost predictors. Its better results cannot be assigned to V4 alone. On 2,778 internal validation states with varied observed costs, the joint update ranked a cheapest observed decision first 2,059 times, compared with 2,036 for its parent. These are conditional predictions. They neither prove smaller designs nor establish superiority over classical optimization. [Processor screening](studies/transfer/ENROLLMENT.md) and [registered ablations](studies/transfer/REGISTRATION.md#evidence-for-learning) address different questions.

Only the documented binary combinational contract is supported. Explicitly select mapped or routed verification. Keep the original on failure, timeout, missing evidence or an interrupted invocation. A mapped acceptance gives no assurance about placement, electrical repair or routed timing. These experiments do not assess silicon, power, process corners beyond the fixed library, arbitrary environmental constraints, reset behavior or clock-domain safety. The optimizer is experimental. Use a dedicated workspace and review the proof and implementation reports before integration.

## Trace-RTL-1B V3

The [V3 model](studies/liveness/README.md) jointly predicts a Boolean gate and the inputs to retain for future use. This is a continuation of the scratch-trained sparse line. The model contains 486,606 shared parameters and 1,216 feed-forward paths with 822,400 parameters each. One path participates in a local decision. All 38 verified shards plus the shared weights and index are needed to reproduce the full model. [Installation and inference](studies/liveness/README.md#try-it) work on CPU. Compressed path differences and INT8 linear layers still require floating-point operations.

Training used 181,342 numeric fitting states from synthetic logic and 12,877 internal validation states. Only 541 paths received further training. The [complete comparison with V2](studies/liveness/results/v3/ledger.json.gz) includes inherited paths and performance before and after these updates with the new shared network. Validation hits rose 1.25 percentage points. They measure actions in an internal distribution. No superiority on unseen processors follows from that result.

The surrounding [optimizer](studies/holdout/dispatch.py) uses other learned predictors, compilers and external tools. Some circuits bypass the sparse path. Inspect per-attempt records before attributing an improvement to the model. The [frozen protocol](studies/holdout/PROTOCOL.md) includes ablations of expert weights and implementation feedback. Use this release only on trusted combinational designs within the supported binary contract. Check `result.v` and independently replay the evidence. An inconclusive result retains the input. The timing and area results apply only to the requested flow and are unsuitable for signoff. Keep confidential RTL and local reports private.

## Trace-RTL-1B V2

The [V2 weights and instructions](studies/expert/SPARSE2.md) continue the scratch model with a support-conditioned shared Transformer and longer-horizon program supervision. Of 1,000,509,889 learned parameters, each decision uses 471,489 shared and 822,400 path-specific values. [Individual training records](studies/expert/results/sparse2/ledger.json.gz) cover all 1,216 experts. The final representation uses 38 shards of signed 8-bit residuals and the matching base. The learned action score estimates the usefulness of a gate inside a local program. An analytic fallback handles inputs beyond 12 live wires or 256 rows. Report its use separately. The optimizer must verify the full result.

Improved development action selection is insufficient evidence for a post-route advantage. V2 uses synthetic tasks, a fixed router and a restricted binary cost grammar. It inherits V1's generalization risks. Never rely on these models for sequential equivalence, clock or reset changes, hold checks, multi-corner timing, fabrication sign-off or proprietary library calibration. Both generations are separate from the pretrained language-model adaptation.

## Trace-RTL-1B V1

The [sparse model](forge/SPARSE.md) generates AND and XOR instructions to satisfy a two-output relation over binary signals. A supervised router selects one path across the four Transformer blocks. There are 1,216 paths, 464,721 shared parameters and 822,400 learned parameters per path. The total is 1,000,503,121 neural parameters. Inference activates 1,287,121 per state. It is a circuit policy and has no natural language interface. We trained the [base](forge/weights/wide-scratch-327.safetensors) from scratch and specialized its feed-forward layers on synthetic training problems. [Training logs](forge/results/stage4/training/switch-1b.json) cover all experts.

Use the [index](forge/weights/switch-1b.safetensors), all 38 verified expert shards and the matching base. Expert matrices are quantized as int8 differences from the base. Reconstruct one path at a time for CPU inference. Only the outer optimizer can read supported RTL and enforce the original interface, equivalence, timing and improvement gates. The model cannot certify changes. The number of fitting examples per expert ranges from 24 to 211. Rare structures, larger supports and tasks outside the grammar may have unreliable scores. Review the actual checks, avoid confidential inputs in public artifacts and perform system-level validation before integration.

## Other models and controls

The [extended study](forge/EXTENSION.md) adds 96- and 160-wide scratch Transformers, seed controls, alternative structural objectives, a learned factorizer and a 16-expert conditional pilot. The pilot combines a frozen scratch checkpoint with independently trained feed-forward layers, one route per state. It has 13,623,121 total parameters and 1,287,121 active. Its byte-identical recovery and successful RTL verification do not demonstrate a quality benefit. The `s-set-` and `rel-deep-` experiments depend on a separately downloaded pretrained TinyLlama. They are adaptations. The input for all these optimizers is a binary combinational specification. They make no system-level, sequential, power, hold or multi-corner guarantee.

[Operand attention](forge/JOINT.md) adds a 356,577-parameter Transformer trained from scratch to generate joint Boolean programs. The early model uses epoch two. It takes exact or sampled relations over binary signals and produces action probabilities. It can propose an incorrect edit on incomplete observations. External verification remains mandatory. A separate signed cell-demand model guides recombination across proved programs. The released weights include initial tensors, early or validation-selected snapshots, training controls and a portable int8 matrix export. No sampling, learning or adaptation occurs on end-user designs beyond local search and proof.

The current [program synthesis release](forge/README.md) includes compact networks trained from random initialization. The gate model has 80,645 parameters and scores pairs of signals and operators. The word model has 30,241 parameters and guides the construction of a shared datapath with synthesized control predicates. An optional 15,396-parameter graph network predicts the area contribution of each signal. It learns from technology mapping and SAT-proved correspondences. [Experiments](forge/RESULTS.md) include a second rank-12 TinyLlama adaptation on control logic and adverse routed outcomes. The [recipe](forge/TRAINING.md) covers training data, quantization, model selection, seeds, resources, negative results and replay.

The experimental lora-313 checkpoint trains a rank-12 update to the last feed-forward layer of a separately downloaded TinyLlama 1.1B Chat v1.0 and a circuit-conditioned readout. The frozen transformer is required for that configuration. It performed worse on held-out synthetic program recovery than source supervision. The compact release, the adaptation and the 1B training budget estimate are separate results. No full dense pretraining claim is made. See the [weight licenses](forge/weights/NOTICE).

The [input contract](forge/README.md#run-the-optimizer) permits continuous assignments and a restricted combinational wildcard process. Wide processes require an independent driver translation and a formal check. All clocks, resets, assumptions and unsupported designs must remain intact. The supported application is research on trusted standalone two-state combinational modules under one standard-cell library and virtual timing constraint. All external CPU examples in the program synthesis development tables influenced method development. They cannot establish test-set leadership. Claims about sequential equivalence, silicon behavior, hold, power, or alternate constraints would require further verification.

## Earlier cut mapper

The CPU cut mapper uses a 132-parameter network with 10 features and 12 ReLU units. It scores phase-specific sharing costs. It consumes graphs, with no text tokenizer. The zero-readout starting policy is equivalent to all zeros. The three final exports and signed eight-bit quantization of seed 42 are under cover/. A scalar exponent and deterministic recovery are controls. Training consumes procedural synthetic circuits only. The nominal technology and supported subset are fixed. Use the [guarded optimizer](cover/README.md). A separate [prefix predictor](prefix/README.md) has 2,410 trained parameters and a 36-coefficient ridge control. The studies do not demonstrate gains on full processors or across technologies. The small improvement over analytic mapping on nine blocks was absent for two of three seeds.

## Memory-check construction

The parity model, parity/models/full-11-q8.npz, is a 4,225-parameter neural scorer for pairs of live wires in binary memory parity logic. It is trained from scratch with listwise rollout targets. It accepts 32 engineered graph features and uses two tanh layers, with 64 and 32 units. Quantized weights are stored as signed int8, with per-tensor scales. Arithmetic during scoring is floating point. The tokenizer for this task is a parser for memory parity equations. It does not consume natural language. This model needs the custom CLI, not a general language-model loader.

Training uses seeded synthetic matrices. Benchmark sources are evaluation-only. The primary model was fixed before the independent evaluation. The main evidence for better performance than strong nonlearned search on those additional circuits comes from two configurations of the same A2O syndrome block. More parameters and more data did not show an advantage in the tested larger configuration. The published exports include all seeds, ablations and the larger run. See parity/README.md and paper/sharing.tex for assumptions, costs, failures and reproduction. The graph decomposition models in decomposition/ are separate experimental candidate generators. Use only the checked workflow for accepting replacements.

The parity weights are a separate compact experiment. No tapeout or silicon measurement is claimed for any model. Original code and weights are MIT licensed. Upstream evaluation materials retain their own licenses.

## Earlier experiments

The original CPU experiments start from random parameters.

## Optimizer

The exported NumPy ranker has 35,136 parameters. Byte IDs are unsigned 0–255, left padded with 0 (absent in the grammar), truncated to the last 32. Eight-dimensional embeddings feed a 64-unit tanh hidden layer and 256 logits. ASCII 49–51 index the actions. The supervised targets always favor the first slot. The width often falls outside the window. This is an intentionally weak test of whether further feedback can add value after a perfect demonstration. A fixed rule ties the learned result.

Weights named by seed contain step-100 SGD state (no momentum, batch RNG indexed by step), base next-byte weights, final combined-label weights and signed INT8 exports for each arm. The default CLI uses seed 11 combined. Quantization compresses storage and expands into float32 for scoring. The three fixed actions and accepted grammar are defined in flow.py. Search never incorporates user RTL into the model.

## Separate decoder smoke test

The two-block 137,856-parameter decoder trains on the same eight original arithmetic records. It has four heads, width 64, a 96-position learned table and a byte vocabulary. No decoder result contributes to optimizer gains. The step-20 checkpoint includes AdamW state. The step-40 pilot state is unquantized. Running scale.py also generates and reloads a dynamically quantized TorchScript file locally. Its debug records can include local paths so it is excluded from distribution. Agreement is measured on training prefixes only. The large configuration uses PyTorch meta tensors solely to count parameters.

## Intended use and limitations

Use the optimizer on standalone teaching fixtures with the explicit contract in README. Treat all files from outside the grammar as unsupported. No four-state, sequential, PVT, routed, hold, system integration, safety-critical or production signoff claim. The experiments cannot establish transfer to real projects. No public benchmark enters training. The test sources are synthetic and share generator code with training. External model training contamination is unknown.

## Resynthesis selector

The later 320-weight selector uses separate synthetic data and an explicit two-action budget. Its method, negative comparison to fixed LUT and all 126 external outcomes are described in TRANSFER.md. Results for the original byte ranker and demo are unchanged. The Hub snapshot contains the byte ranker and selector exports. The separate Transformer smoke-test states are available only in the full Git package.

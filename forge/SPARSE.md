# Trace-RTL-1B · sparse Boolean program synthesis

[Setup and limits](README.md) · [Scratch model](JOINT.md) · [Training recipe](extension.sh) · [Model card](../MODEL.md) · [Experiments](EXTENSION.md)

This is a conditional Transformer for local logic synthesis. It proposes instructions for a pair of Boolean functions. An outer optimizer finds candidate sites, calls the model, restores signal names and runs independent equivalence, area and timing checks. A model score alone can never change the returned RTL.

## What a billion parameters means here

One forward decision uses **1,287,121 parameters**. Of these, 464,721 are shared across all sites. The other 822,400 comprise the two linear layers in each of four feed-forward blocks on one path. The learned tree has 1,216 destinations, each with its own independent parameters for those layers. We count each learned neural parameter once, including biases.

$$
P_{\mathrm{total}}=464{,}721+1{,}216(822{,}400)=1{,}000{,}503{,}121.
$$

The count excludes routing thresholds, quantization scales, normalization statistics, optimizer state, auxiliary synthesis models and the extra reference copy of the dense feed-forward layers needed to decompress the experts. Only about 0.129% of neural parameters are active at a time. This is very different in compute and learning capacity per example from a dense 1B language model. Neither model size nor the presence of a sparse checkpoint establishes better optimization.

The [base](weights/wide-scratch-327.safetensors) started from random initialization on original synthetic circuits. Its attention, embeddings, normalizations and readout are held fixed while fitting each path. We use sparse upcycling from this base, with a single route for all four blocks. There are no third-party pretrained weights in this model. The TinyLlama experiments used a pretrained language model and are reported separately.

## Representation and training objective

A decision has $n$ live signals. Both polarities of each signal form $2n$ literal tokens. Each unordered pair admits four signed ANDs and one XOR. The tokenizer computes [action descriptors](relation/prior.py) from logic columns and legal output codes, then [selects 40 features](relation/operand.py) independent of the earlier binary policy. These include [exact compatibility tests](relation/contract.cpp) on groups of input assignments. The model uses incident action embeddings to initialize literal tokens, exchanges information by self-attention and scores potential instructions from their two endpoints. Applying an instruction changes the vocabulary. An output phase can be inverted for free in this grammar.

Let $A$ be the set of next instructions exposed by a training witness and $p$ the base action distribution. For each state the [router](relation/switch_router.py) obtains a residual target

$$
g=\sum_{a\in A}\frac{p_a}{p(A)}x_a-\sum_a p_a x_a.
$$

This is the gradient of the log probability of the exposed set with respect to a linear correction on action features $x_a$. We fit balanced feature splits to separate distinct directions of improvement. Routing at inference uses only the mean, maximum, minimum and second moment of action features. The [runtime tree](relation/switch_live.py) does not receive the witness or an implementation result.

The [expert loss](relation/switch_fit.py) at predicted probabilities $q$ is

$$
\mathcal L=-0.78\log q(A)+0.22\,D_{\rm KL}(\mathrm{Uniform}(A)\Vert q).
$$

The second term rewards coverage of multiple viable first gates. An exposed instruction need not minimize mapped area. Each expert receives a small training set, making overfitting a significant risk. We train for three epochs with batches of at most 32 states, AdamW, a peak learning rate of 0.00045, gradient clipping and no weight decay. Only the fitting split updates the router or experts. The [split limitations](JOINT.md) apply. No reinforcement learning was used.

## Local inference

Follow [the setup](README.md) through `make -C forge check` and export `LIB`. Install the 38 expert shards from the model repository or use `--source github`. The installer checks the scratch base, available storage and every SHA-256 against the Git index. The expert files require about 1.03 GB of disk. The CLI works offline after installation. Keep the model index and its neighboring directory together.

```sh
python3 forge/weights/fetch.py
python3 forge/weights/fetch.py --check
python3 forge/optimize.py forge/examples/word_ops.v word_ops "$d/sparse" \
  --approach relation --weights forge/weights/switch-1b.safetensors \
  --nangate45-2ns --int8 --beam 4 --limit 7 --discover 32
```

Only supply the contract flag for isolated binary combinational designs under the stated virtual clock, I/O constraints and technology. Use a fresh output directory. Use `result.v` and read `report.json`. The directory may contain rejected proposals and sensitive source code. The optimizer returns the original on unsupported semantics, missing constraints, unsuccessful proofs, missing timing evidence or lack of a verified strict improvement.

```python
from pathlib import Path
from forge.optimize import CONTRACT, Proposer, optimize

policy = Proposer("forge/weights/switch-1b.safetensors", int8=True)
rtl, receipt = optimize(Path("forge/examples/word_ops.v").read_bytes(),
                        "word_ops", "fresh-sparse", contract=CONTRACT,
                        weights=policy, approach="relation", beam=4,
                        limit=7, discover=32)
print(receipt["accepted"], receipt["reason"])
```

Every expert matrix is stored as a signed eight-bit delta with a floating-point scale for each output channel. Bias deltas remain floating point. By default the loader reconstructs a selected expert in float32. The `--int8` flag additionally runs linear layers with dynamic quantization. Activations depend on batch composition. A small LRU cache limits resident decoded experts. The report counts actual model decisions. A source with no applicable sites may never call a specialist.

## Reproduce and audit

The [recipe](extension.sh) stages `generate`, `standalone`, `scale`, `sparse-pilot`, `sparse` and `sparse-test` assume the [training prerequisites](TRAINING.md). Use a new scratch directory outside the checkout. The pilot is a separate 16-expert model with 13,623,121 parameters. Its interrupted and direct runs are compared byte for byte. The full trainer checkpoints the active expert and optimizer every 200 updates and verifies all completed shards on recovery. Resume with the same command and directory. Never load a recovery file from an untrusted source.

```sh
python3 forge/relation/audit_sparsity.py \
  forge/weights/switch-1b.safetensors forge/weights/wide-scratch-327.safetensors \
  forge/results/stage4/training/switch-1b.json "$d/audit.json"
```

This streams the full export and checks that each path has distinct effective weights and nonzero updates consistent with its log. Add `--data "$d/train/switch.sqlite"` after reconstruction to replay routing on every fitting, development and transfer state. The receipt is a consistency check. Reproducing training requires the recipe and the pinned data generation process.

## What was trained

The [fit report](results/stage4/training/switch-1b.json) records 123,191 states, 1,484,650 literal tokens and 10,243,290 possible instructions per epoch. Across three epochs the trainer executed 13,347 updates at 385 literal tokens per elapsed second. Fitting the experts took 3,208.56 CPU seconds and 11,580.68 elapsed seconds, with peak resident memory of 1,620,300 KiB. See [measured stages and the dense projection](../CAPACITY.md) for the base and router costs and the impact of memory pressure.

The [export audit](results/stage4/training/audit1b.json) decoded all 38 shards independently using NumPy, identified 1,216 distinct sets of effective weights and measured 998,301,453 changed values out of 1,000,038,400 expert parameters relative to the trunk. Each path had between 810,612 and 822,010 changes. The audit took 40.39 CPU seconds and 305,404 KiB peak resident memory. It matched all fitting assignments to the training histogram. For route probabilities $p_i$ the effective count is $\exp(-\sum_i p_i\log p_i)$.

| Panel | Decisions | Distinct routes | Effective routes |
|---|---:|---:|---:|
| Fitting | 123,191 | 1,216 | 1,182.0 |
| Development | 6,104 | 1,196 | 1,043.8 |
| Mixed families | 16,353 | 1,160 | 727.3 |

The lower effective count on the mixed panel reflects a change in input distribution. Weight changes and route use do not measure solution quality.

On the [development next-action test](results/stage4/transfer/sparse-dev.json), the sparse model hit the target set 5,222 times out of 6,104, versus 5,206 for the unchanged base. Mean negative log probability fell from 0.4518 to 0.4247 nats. The sparse path took 47.97 CPU seconds versus 8.76, excluding load. These labels come from witnesses. The result measures imitation, and the small difference in hit counts need not transfer to synthesis.

## First full-model implementation check

On a known RISC-V decoder, the [dynamic int8 run](results/stage4/development/cli-switch1b.json) and [reconstructed float run](results/stage4/development/cli-switch1b-fp.json) produced different programs. Both passed the direct proof, mapped equivalence, maximum-delay check and independent replay on the same 94.164 µm² baseline. These are pre-layout measurements at Nangate45 typical under the 2 ns contract.

| Inference | Decisions / routes | Area (µm²) | Slack (ns) | Check + replay (CPU s) | Total CPU s |
|---|---:|---:|---:|---:|---:|
| Dynamic int8 | 296 / 32 | 88.046 | +1.492688 | 7.362 + 8.638 | 33.39 |
| Reconstructed float | 283 / 28 | 93.632 | +1.403838 | 6.832 + 8.823 | 24.60 |

The [16-path pilot](results/stage4/development/cli-switchdry.json) also reached 88.046 µm². This is a functional check on a development input. It cannot establish that the larger model is better, that int8 is usually better or that these changes survive routing.

Reconstruct `riscv_decoder.v` following the [processor source instructions](../blocks/README.md) and use the normalized input under the benchmark contract. Omit `--int8` for the second run, with a new destination.

```sh
python3 forge/optimize.py "$d/dev/riscv_decoder.v" riscv_decoder "$d/cli-switch1b" \
  --approach relation --benchmark --nangate45-2ns \
  --weights forge/weights/switch-1b.safetensors --int8 --beam 4 --limit 7 --discover 32
```

# Capacity and scaling assumptions

## Measured sparse training

We trained [Trace-RTL-1B](forge/SPARSE.md) on CPU. One of 1,216 independent sets of feed-forward layers is active for each state. The base is a 1,287,121-parameter Transformer pretrained from scratch. This architecture learns from literal pairs and relation tables, so its work per token is much smaller than that of a dense 1B decoder.

| Stage | CPU seconds | Elapsed seconds |
|---|---:|---:|
| [Base training](forge/results/stage4/training/wide-scratch-327.json) | 910.38 | 5,334.90 |
| Router feature pass | 170.57 | 571.22 |
| Router construction | 6.59 | 15.39 |
| Expert preparation | 20.22 | 65.72 |
| [Expert fitting](forge/results/stage4/training/switch-1b.json) | 3,208.56 | 11,580.68 |

The rows describe individual stages. The sum of their CPU measurements is about 1.20 CPU hours. It excludes data generation, other experiments and evaluation. No GPU time or paid job was used. Host load varied sharply. [Shard 2](forge/results/stage4/logs/switchfit.txt) took 6,248 seconds of wall time during severe memory pressure, more than half of the fitting time. The peak fitting process used 1,620,300 KiB of resident memory. The index references 1,027,378,688 bytes of compressed paths. The fit checked available RAM and storage before starting. Repeating this measurement on a shared machine requires a fresh capacity check.

## Earlier dense text model projection

The host exposed 12 logical CPUs, 47 GiB RAM (41 GiB available at inspection), about 294 GiB free storage and zero NVIDIA devices. No paid compute was allocated. The two external Q4 files total about 2.24 GB. The original byte-token recovery exercise used just 632 source bytes. Repetition is useful for a recovery test only.

The scale.py large shape has 20 decoder blocks of width 2048, 16 heads, 2048 positions, 4x MLP and 256 byte tokens. It counts 1,012,043,776 parameters on meta. A hypothetical 20 billion byte-token run needs about 1.214e20 FLOP at 6ND, excluding attention overhead, validation and retries. A 16-byte/parameter optimizer-state budget including parameters and gradients is about 16.2 GB before activations, with another checkpoint copy needed for atomic recovery. RAM alone does not establish capacity.

Five local 2048-square FP32 multiplications after warmup (OPENBLAS_NUM_THREADS=6 python3 capacity.py) measured 117.21, 114.61, 116.64, 102.90 and 136.41 GFLOP/s. At 10–50% of that observed range a single host would take roughly 56–374 years. This is a sensitivity calculation, not a measured large-model training speed. The pilot itself trained 24,960 Transformer targets in 3.10 s. Do not extrapolate its tokens/s directly.

At assumed sustained 50–200 TFLOP/s per accelerator, the compute alone corresponds to 169–675 accelerator hours, all unavailable locally. At hypothetical rates of $2–$5 per hour that is about $338–$3,375 before storage, engineering and failed trials. These are scenarios, not vendor quotes. The data gap is nearly the entire 20B budget if unique tokens are required. No large text corpus, distributed training, paid jobs or GPU runs were launched.

For a future full run, first curate and audit licensed originals, assign canonical family and upstream repository IDs, run split.py, quarantine benchmark relatives, and inspect near duplicates. Tokenize train-only records. Use independent validation, packed causal windows, sharded AdamW and periodic atomic checkpoints of model, optimizer, RNG and data cursor. Confirm throughput, checkpoint replay, costs and authorization on the target hardware. The original byte trainer only executes the pilot. The large shape and run plan remain untested at scale.

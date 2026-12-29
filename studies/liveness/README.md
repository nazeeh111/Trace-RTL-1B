# Trace-RTL-1B V3

[Model card](../../MODEL.md) · [Weights](https://huggingface.co/nazeeh111/Trace-RTL-1B/tree/main/studies/liveness/results/v3) · [GitHub assets](https://github.com/nazeeh111/Trace-RTL-1B/releases/tag/trace-sparse-v3) · [Training evidence](results/v3) · [Processor test](../holdout/PROTOCOL.md)

## Can this wire disappear?

Suppose a circuit still needs two output functions. Computing a cheap intermediate and retiring its inputs may leave the other output impossible to build. Keeping every input makes the following decisions expensive. V3 predicts a Boolean gate **and which inputs to keep**. Its compiler tries to reuse the same gates at multiple outputs. The generated RTL is a proposal until the independent tools finish.

V3 is continued training of the scratch [V2](../expert/SPARSE2.md) lineage. It has 1,000,525,006 neural parameters in the gate model. A decision uses 486,606 shared parameters and one of 1,216 paths with 822,400 parameters each. This is a sparse, domain-specific network with 1,309,006 parameters on a path. The count excludes auxiliary predictors, the address tree and external tools. The [first language-model experiment](../../CAPACITY.md) was separate.

## Try it

Start at the repository root. Follow the [Linux toolchain and technology setup](../../forge/README.md#run-the-optimizer) through setting `LIB`. Use the pinned versions, a CPU with POPCNT, a trusted local design and a new output directory. The external tools execute locally. Inference is offline after installing the shards. The download is about 1.03 GB. Check free space first. For an installation without the sparse files, omit the two download commands and pass `--arm smallresponse` for the explicit shared-network control.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for folder in . schedule transducer cubes lanes invent tiles rails weave latent \
              microcode fabric rewiring grafts readout arrival cascade; do
    make -C "studies/$folder" || exit 1
done
python3 studies/liveness/fetch_v3.py --source github
python3 studies/liveness/fetch_v3.py --check
python3 studies/liveness/policy.py
python3 studies/holdout/test_contract.py
out=$(mktemp -d)
python3 studies/holdout/dispatch.py studies/holdout/example.v ArithmeticExample \
    "$out/run" --nangate45-2ns
python3 studies/holdout/dispatch.py studies/holdout/example.v ArithmeticExample \
    "$out/recheck" --nangate45-2ns --replay "$out/run"
```

For a **physical** acceptance decision, first run `python3 parity/fetch_rc.py "$out/platform"` and add `--route "$out/platform"` to both commands above, using fresh output directories. Replay requires exactly the original mode. Never treat an unverified mapped estimate as an extracted result. Use `--source hf` for Hugging Face or `--local /path/to/policy` to install already downloaded parts. The shared weights, expert index and the five small [implementation and proposal networks](../whole/results/weights) are already in Git.

Inspect `report.json` and use only `result.v`. Compare input and output hashes. The tool starts with the original bytes. Missing contract, unsupported semantics, incomplete baseline checks, proof failures, missed timing and unverified area improvement all leave the original in place when no fully verified submission succeeds. Validate a completed report before using it. Each attempt is retained locally and may contain failed RTL.

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path("studies/holdout").resolve()))
from dispatch import CONTRACT, optimize, replay

source = Path("studies/holdout/example.v").read_bytes()
text, report = optimize(source, "ArithmeticExample", Path("my-run"), contract=CONTRACT)
print(report["accepted"], report["reason"])
if report["accepted"]:
    check, audit = replay(source, "ArithmeticExample", Path("my-run"),
                          Path("my-check"), contract=CONTRACT)
    assert audit["accepted"] and text == check
```

Use the API in a dedicated main process. It patches the existing runner for the call. Use only a single combinational top within the supported dialect. Require the explicit Nangate45 typical virtual clock and I/O contract. The tool cannot preserve state by changing a clock, reset, assumption or interface. Such designs must be retained. Hold, power, fabrication rules, alternative corners and chip operating frequency are outside the contract.

## Learn the program

1. The [training archive](lessons.jsonl.gz) contains 209,697 numeric states. Each row holds the available wires, a four-mask output relation, axes, step, remaining length, charge and the set of legal next actions in a verified trajectory. The [witness interpreter](../microcode/lesson.py) prunes unused gates and recomputes last use. It does not certify that a witness is shortest. This network consumes numeric relations and signed literals. The older text tokenizer has no role in this model.
2. Keep parent families together. The [preprocessor](routing_data.py) takes fitting and internal validation prefixes ending at parent positions 1,024 and 1,216. It removes 15,465 blocked cofactor matches and 13 duplicate states. The remaining 181,342 fit and 12,877 validation states use the frozen router. Validation is internal to this continued-training distribution.
3. Start the [new heads](decision.py) on the V2 base. Keep feed-forward parameters fixed for six epochs, update shared attention and predict gate, retention pattern, cost and length. The objective places probability mass on all witness-compatible next actions and includes a uniform term to prevent concentrating on one arbitrary ordering. Select using validation joint hits plus 0.2 times the starting-state hit rate.
4. [Continue](adapt.py) the individual residuals. Scale the learning rate by the square root of `n/(n+128)` for path support `n`. Fit each reached path for three epochs, requantize its residuals and evaluate it after compression. No reinforcement learning is used. A path without fitting support inherits V2 exactly.
5. The [runtime](policy.py) keeps expert residuals in compressed form. The INT8 mode uses symmetric row quantization and per-vector activation scales for linear products with int32 accumulation. Normalization, attention, scoring and verification still use other arithmetic. The [implementation feedback loop](../response/dialogue.py) constructs whole-word candidates and lets measurement residuals change the next proposal. The [decoder](../decoders/joint_program.py) handles small control blocks. Other supported cases can reach the local search path.

| Gate model measurement | Value |
|---|---:|
| Adapted paths / inherited paths | 541 / 675 |
| Changed feed-forward values after decoding | 444,722,950 |
| Joint hits before / after expert continuation | 8,719 / 8,880 of 12,877 |
| Starting-state hits before / after | 1,323 / 1,387 of 2,527 |
| CPU seconds in shared epochs / expert fits | 3,356.54 / 1,858.59 |
| Peak single training process | 719,520 KiB |

Both columns in the hit comparison use the same updated shared model. The [expert ledger](results/v3/ledger.json.gz) records updates, measurements and inheritance per path. These are internal action scores. They do not establish an advantage after synthesis. CPU figures exclude earlier training, generating examples, feature preparation, verification and fitting the smaller components. There was no GPU use for this continuation.

## Reproduce the continuation

Run these commands after setup. Install the V2 residuals as the initialization. The second command independently compares all V3 paths to V2. The last reconstructs training data from numeric JSON, exercises checkpoint recovery in two stages, retrains and checks all exported identities. Reserve at least 2 GB of additional scratch space after both model downloads. Keep each recovery directory private and dedicated to this run. The same command resumes it.

```sh
python3 studies/expert/fetch_v2.py --source github
python3 studies/liveness/inspect_v3.py --parts studies/liveness/results/v3/policy
python3 studies/liveness/archive.py
bash studies/liveness/retrain.sh "$(mktemp -d)"
```

See [training history](results/v3/metrics.json), [coverage](results/v3/coverage.json) and the [processor protocol](../holdout/PROTOCOL.md). The initial shared checkpoint includes newly initialized parameters and V2 weights. The final shared export and expert index must match. The index alone cannot run the full policy.

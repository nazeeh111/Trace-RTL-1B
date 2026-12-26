# Trace-RTL-1B V2

[Weights and training records](results/sparse2) · [GitHub shards](https://github.com/nazeeh111/Trace-RTL-1B/releases/tag/trace-sparse-v2) · [Hugging Face](https://huggingface.co/nazeeh111/Trace-RTL-1B/tree/main/studies/expert/results/sparse2)

This is a second sparse circuit policy trained by continuing [V1](../../forge/SPARSE.md). The network emits instructions over live signed literals. Decoding can synthesize a joint implementation of two outputs from a relation with several legal codes per input. The inputs are binary truth tables, with no text prompt or source identifiers. The optimizer supplies local relations, combines programs and enforces separate whole-module checks.

## Use

Start with the [pinned toolchain and contract](../../forge/README.md#run-the-optimizer) and an empty output location. The V2 index and shared base are in Git. Installation verifies all 38 residual shards and requires about 1.03 GB of additional storage. A Hugging Face snapshot with those files already installed needs only the check. The `--tensors` comparison further below also requires V1.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
make -C studies
r=studies/expert
m=$r/results/sparse2
python3 "$r/fetch_v2.py" --source github
python3 "$r/fetch_v2.py" --check
python3 "$r/sparse_audit.py"
work=$(mktemp -d)
spec="quantized@$m/base.safetensors@$m/policy.safetensors"
python3 "$r/frontier_rtl.py" forge/examples/word_ops.v word_ops "$work/result" \
  --nangate45-2ns --attempts 1 --sites 32 --beam 3 --limit 7 --host analytic --policy "$spec"
cat "$work/result/report.json"
```

The equivalent [Python API](frontier_rtl.py) is `optimize(source_bytes, top, fresh_directory, contract=CONTRACT, policy=spec, host='analytic', attempts=1, sites=32, beam=3, limit=7)`. Use a dedicated main process. The function returns RTL bytes and a receipt. The contract is for combinational Nangate45 at 2 ns. Do not use it for a different library, clock, reset, environment or set of exceptions. Decline unsupported inputs and retain the original. Keep only a verified acceptance. A fresh invocation with the same input and contract and `--replay "$work/result"` in a new directory rechecks an acceptance. Add `--route` with a prepared platform on both invocations for a physical comparison. Default results use mapped cells and setup estimates. There is no silicon measurement.

`conditional` uses decompressed weights. `quantized` additionally enables quantized inference. `permuted` disrupts expert assignment and `disabled` removes the trained updates. Both use the same base and index. A missing or corrupted shard is an error. `conditioned@$m/base.safetensors` uses the updated shared model by itself. None of these switches changes the formal or implementation standard.

## What was learned

The [shared model](fusion.py) incorporates support information before self-attention. For a set of wires, intersect the allowed output codes of all rows that agree on the wires. If any intersection is empty those wires cannot determine a valid implementation. The new features summarize how a candidate changes support sufficiency. This gives the model information about future possibilities without exposing a teacher's action. The shared stage trains 471,489 parameters and keeps the original feed-forward basis fixed. Its [selected checkpoint](results/sparse2/shared.json) is epoch three after 5,130 updates and 1,754.91 CPU seconds.

The second stage updates **all 1,216** feed-forward paths. Each path has 822,400 parameters across four layers of the Transformer. Exactly one path is used at a decision. The total is **1,000,509,889** learned neural parameters and **1,293,889** active. This count excludes the fixed routing tree, compiler, optimizer state, labels, inference cache and all duplicated representations of a tensor. Each export stores signed 8-bit differences from a common feed-forward basis with scales. The basis supports reconstruction and is not an additional expert.

[Lifetime search](lifetime.py) considers when signals can be discarded, under a seven-instruction limit and a transition cap. The [overlay](horizon.py) joins new targets only after matching the observed state. Completed searches give a set of cheapest first actions among shortest programs in a small binary grammar. The cost includes phase choices and shared inversions. The grammar omits many legal cells and has no physical timing information. Unfinished searches do not certify a lower bound beyond their completed horizon.

The synthetic fit partition has 61,976 problems. An independent decoder counted 528,015 cached states. Excluding 50,139 off-policy states with no usable target left 477,876. The two passes covered 955,752 examples, 13,614,784 signed literal tokens and 119,754,670 candidate actions in 27,853 updates. Expert training used 5,440.66 process CPU seconds and zero GPU seconds. The [audit](results/sparse2/audit.json) counted 1,000,022,285 changed path values after decompression relative to V1. Individual paths saw 37 to 13,740 training examples per pass. The largest worker used 2.12 GiB peak RSS. Aggregate throughput was 2,502 signed literals per process CPU second. Worker durations sum to 30,542 seconds and overlap in time. The logs exclude target generation, V1 pretraining and evaluation from this stage.

| Development target | Evaluated | Starting paths | Continued paths |
|---|---:|---:|---:|
| Any cheapest action | 13,207 | 12,757 | 12,814 |
| At the starting state | 2,507 | 2,213 | 2,252 |
| At least six instructions | 401 | 346 | 356 |
| Witness agreement | 22,128 | 18,501 | 18,724 |

Both columns use the updated shared model and identical routes on 26,889 states from 3,072 development problems. Columns differ in the expert tensors. The rows overlap. These are development diagnostics after model selection. Paired instruction hits do not establish improvements to complete programs, a causal gain in routed area or transfer to new processors. The fixed [public comparison](../PUBLIC.md) evaluated the earlier policy.

## Reconstruct and audit

Install V1 and build the complete `targets.sqlite` and `support.sqlite` following [Reconstruct the examples](README.md#reconstruct-the-examples), retaining `work`, `d` and `r` from that section. Use the same tool versions and one thread. Use fresh paths for each ablation. The specialist trainer checkpoints progress within each shard. Repeating the same invocation resumes a stopped job.

```sh
python3 "$r/condition.py" "$d/targets.sqlite" "$d/support.sqlite" "$work/shared"
python3 "$r/exhaust.py" "$d/relation1200.sqlite" "$work/lifetime.sqlite"
python3 "$r/horizon.py" "$d/relation1200.sqlite" "$work/lifetime.sqlite" "$work/horizon.sqlite"
python3 "$r/specialize.py" "$d/targets.sqlite" "$d/support.sqlite" \
  "$work/shared/best.safetensors" "$work/v2" --overlay "$work/horizon.sqlite" --lifetime --scale 1
python3 "$r/sparse_coverage.py" "$d/targets.sqlite" "$work/v2/coverage.json"
cmp "$work/v2/coverage.json" "$r/results/sparse2/coverage.json"
cmp "$work/shared/best.safetensors" "$r/results/sparse2/base.safetensors"
cmp "$work/v2/policy.safetensors" "$r/results/sparse2/policy.safetensors"
python3 "$r/sparse_audit.py" --tensors --output "$r/results/sparse2/audit.json"
python3 "$r/fast_policy.py" "$d/relation1200.sqlite" \
  "conditional@$work/shared/best.safetensors@$work/v2/policy.safetensors" \
  "permuted@$work/shared/best.safetensors@$work/v2/policy.safetensors" \
  "quantized@$work/shared/best.safetensors@$work/v2/policy.safetensors"
```

For parallel execution give each worker a disjoint subset using `--lanes 4 --lane i` with integers 0 through 3. Follow with a single `--merge` call using the same other flags. Worker timings vary. The [per-shard log](results/sparse2/ledger.json.gz) preserves the training records. The [auditor](sparse_audit.py) checks coverage against the separate parser, verifies all shard hashes for both generations with `--tensors`, compares the routing tensors, reconstructs every path and counts changed values. [Cached inference](fast_policy.py) can be checked against reference logits in both traversal orders, including cache evictions.

## Does the routing matter on the arithmetic example?

The [INT8 proposal](results/word_ops/quantized.json) for `word_ops` under the command above uses a single external attempt. Standard ABC reports 370.538 µm² with +1.107793 ns slack. The strongest of the eight mapping references reports 356.972 µm². The new circuit measures 218.918 µm² with +1.038218 ns slack, a 38.67% decrease from the stronger comparator. Proposal generation took 18.059 CPU seconds of a 133.499 second run. The [independent replay](results/word_ops/replay.json) returns the same result hash. These are development measurements before placement and routing.

Repeat with `conditional`, `permuted` or `disabled` in place of `quantized`, or pass just `--policy contract` for the analytic policy. Use a fresh output location each time. The [ordinary scores](results/word_ops/conditional.json) and [permuted paths](results/word_ops/permuted.json) emit the same RTL bytes as INT8. [Disabling the paths](results/word_ops/disabled.json) and [analytic scoring](results/word_ops/contract.json) each give 223.706 µm² and +1.048957 ns slack. The experiment shows sensitivity to the gate policy. It does not establish an advantage from the learned assignment of experts.


# A routed RV32I arithmetic unit

The second V3 proposal reduced routed cell area by **39.89%** relative to the best timing-feasible mapping of the original. The first proposal left the input unchanged. We tested [OnMason’s RV32I ALU](https://github.com/OnMason/RV32I-Pipelined-Processor) under the binary combinational 2 ns contract. The [enrollment](../../subjects.json) pins the revision and path.

| Design | Mapped area (µm²) | Mapped slack (ns) | Routed area (µm²) | Routed slack (ns) |
| --- | ---: | ---: | ---: | ---: |
| Original, ABC | 1,256.318 | +0.444312 | 1,676.864 | +0.474308 |
| Original, best feasible of eight mappings | 1,229.186 | +0.454265 | 1,638.294 | +0.487897 |
| V3, second proposal | 828.058 | +0.208213 | 984.732 | +0.225582 |

The smaller design used more of its timing budget. All routed versions passed timing, equivalence, electrical checks and detailed-route checks on the same 72 µm square with target density 0.40. The 1,117.200 µm² mapping of the original missed setup by 0.240859 ns and was ineligible. The eight-way comparison selects by **mapped** area before routing. Only the selected reference and standard ABC were routed against the candidate.

This is a follow-up on a previously used design. OpenROAD performed electrical repair with native sizing for all three implementations. The original registered study used a different sizing recipe. The result measures simulated implementation quality for this block. It gives no estimate of silicon performance, cross-family gains, or the effect of the learned decisions in isolation.

## Check the record

The [numeric record](native.json) includes the contract, reference outcomes, candidate and proof digests, raw SPEF hashes, timestamp-independent extraction hashes and costs. The two executions each included a pair of independent implementations. Their mapped netlists, routed Verilog, DEF, extracted networks, area and slack agreed. The replay included SAT, EQY, a 4,096-vector simulation check, and mapped and routed equivalence. The two executions used 1,788.38 and 1,539.52 CPU seconds respectively. No GPU was used.

From the checkout root, replay the numeric decision without a toolchain.

```sh
h=studies/holdout
python3 -S "$h/native_evidence.py" core01_1 "$h/results/core01_1/native.json"
```

For a fresh proof follow the [setup and enrollment instructions](../../ENROLLMENT.md#reconstruct-and-rerun) through enrollment. Use the prescribed V3 and V2 locations and a new directory. Keep the source and derived netlists local.

```sh
python3 parity/fetch_rc.py "$work/platform"
run_native_alu() {
    dest=$1
    shift
    python3 "$h/native.py" "$work/data" core01_1 "$dest" --enrolled \
        --platform "$work/platform" --nangate45-2ns "$@"
}
run_native_alu "$work/first"
run_native_alu "$work/second" --replay "$work/first"
cmp "$work/first/result.v" "$work/second/result.v"
python3 -S "$h/native_evidence.py" core01_1 "$work/replay.json" \
    --create "$work/first" "$work/second"
python3 -S - "$h/results/core01_1/native.json" "$work/replay.json" <<'PY'
import json, sys
a, b = [json.load(open(f)) for f in sys.argv[1:]]
if a["common"] != b["common"]:
    raise SystemExit("The physical or formal record changed")
PY
```

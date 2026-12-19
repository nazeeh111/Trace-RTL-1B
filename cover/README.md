# Frozen CPU cut mapper

This is a combinational research tool. It proposes Boolean equations and a cell binding. Only the verified, resynthesized equations can replace the input RTL. Expect a byte-identical original whenever verification, constraints or strict area improvement fail. Operate on trusted files only. There is no sandbox around the synthesis tools.

## Run locally

Use Python 3.12, NumPy 2.5.5, GNU C++17, Yosys 0.33 (2584903a060) with ABC, EQY tag yosys-0.33, GNU Make and OpenROAD v2.0-17598-ga008522d8. Start in the project root. The fetch scripts retrieve separately licensed inputs. See [reconstruction](kit/README.md) for their scope.

```sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}" OPENBLAS_NUM_THREADS=1
root=$PWD
data=$(mktemp -d)
(cd "$data" && sh "$root/fetch.sh" && python3 "$root/cover/kit/rebuild.py")
export LIB="$data/cells.lib"
g++ -O3 -shared -std=c++17 -fPIC cover/core.cpp -o cover/core.so
sha256sum -c cover/frozen.sha256
python3 cover/smoke.py
top=hazard3_branchcmp
python3 cover/optimize.py "$data/designs/$top.v" "$top" "$data/decision" \
  --nangate45-2ns --bundle "$data/designs"
cat "$data/decision/decision.json"
python3 cover/summary.py
```

For your own flat unsigned continuous-assignment module omit `--bundle`. The Python entry point in cover/optimize.py accepts source bytes, fresh destination, top name and keyword `nangate45_2ns=True` with cover and the project root on the Python path. Only opt in for binary, combinational behavior with zero-based descending ports, no state, clock or asynchronous semantics, no external assumptions, no hold requirement, 2 ns virtual clock, 0.1 ns input and output delays, 0.05 ns input transition and 5 fF load. Every input is free, including reset-named data pins. Unsupported source syntax, timing violations and proof failures retain the source. The default method is q8. Methods 42 and flow select floating-point weights and zero weights.

The decision directory contains result.v, decision.json, source-level proof on acceptance, search logs and replay evidence including EQY, ABC CEC, Yosys scripts, OpenROAD setup checks and mapped implementations. A result of false says nothing about whether the original is safe. The optimizer never edits the input. Use result.v only with this contract. There is no sequential optimization, signoff or power guarantee.

## Evidence

[Clean replay](clean.json) records SHA-256 values, proof receipts and timing with and without the pinned graph. Reconstructing an AIG after exporting Verilog can change logic order. The standalone path keeps the OR1200 store original and produces a decoder of 343.406 µm². The pinned graph path yields 70.756 and 339.948 respectively. Both paths produce a 139.650 µm² branch comparator. The pinned bundle accepts only exact digests for all three files. The nine blocks and all mapping attempts are in [results](results.json), second passes in [replay](replay.json), and three selected routing comparisons in [routes](routes.json). The earlier [carry study](../prefix/README.md) is separate.

| Frozen policy | Mean RTL saving vs default | Mean vs best verified ABC control |
|---|---:|---:|
| Analytic flow | 0.906% | 0.366% |
| Tuned exponent | 0.124% | 0.124% |
| Seed 17 | 0.906% | 0.366% |
| Seed 42 | 1.127% | 0.580% |
| Seed 93 | 0.906% | 0.366% |
| Quantized 42 | 1.127% | 0.580% |

A row is one proposed cover per circuit. Scoring uses the five ABC runs as a hurdle, followed by independent replay. Every unresolved case counts zero. The scalar audit skipped two blocks already excluded by baseline timing. Exact duplicate quantized equations share replay rows, with separate clean checks of all three quantized wins. The first trial rejected endpoint warnings. Inspection found only literal constants on ctrl, id and serv_rf_if. Repeated trials require every such pin and its exact value to match both mapped netlists. Timing violations on ex and the ALU remain disqualifying. The earlier area and slack rows for these failures come directly from Yosys and OpenROAD logs. Some rows share frontend cost. Recorded screening rows used 384.877 CPU seconds and selected routes 284.98, excluding retries and replay. Three training jobs used about 195 CPU seconds. No GPU or external training service was used.

## Train and evaluate

The synthetic generator draws once per circuit. Training and internal validation come from the same family. The independent CPU repositories are reserved for evaluation. Training starts from random hidden weights with zero readout and optimizes physical cell area before routing. The full seed logs record iteration, population mean loss and validation ratio. Training writes each improved checkpoint. Repeating the short deterministic run reconstructs the population trajectory. There is no on-test fitting, policy gradient or counterexample training here.

```sh
for seed in 17 42 93; do
  python3 cover/train.py "$data/policy$seed.json" "$seed"
  cmp "$data/policy$seed.json" "cover/policy$seed.json"
done
python3 cover/ablate.py
python3 cover/quantize.py
for f in "$data"/designs/*.v; do
  t=$(basename "$f" .v)
  python3 cover/experiment.py "$data/designs" "$data/$t" "$t"
  for m in flow scalar 17 42 93 q8; do
    python3 cover/check.py "$data/$t" "$data/$t-$m" "$t" "$m"
  done
done
python3 parity/fetch_rc.py "$data/rc"
for t in or1200_reg2mem hazard3_branchcmp hazard3_shift_barrel; do
  for m in abc flow 42; do
    python3 cover/route.py "$data/$t" "$data/route-$t-$m" "$t" "$m" "$data/rc"
  done
done
```

Routing used the fixed 64 µm square floorplan in parity/route.tcl. The initial OR1200 baseline failed on dangling constant nets. We removed unused named wires with clean -purge for all store and comparator runs, verifying the cleaned netlist before routing. Original shifter runs preceded that cleanup. Routed areas include port buffers and are rounded to integral square micrometers. They measure the direct cell covers. The portable result.v goes through another synthesis pass and can differ. The program does not automatically accept any routing result. See the [paper](../paper/cpu.pdf).

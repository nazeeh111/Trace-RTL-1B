# Frozen public benchmark results

The strongest measured RTL-OPT result among 34 registered search methods came from the **compact early operand Transformer**. The 1B conditional system beat several baselines on this screen, but the differences from the unchanged trunk and shuffled experts were small. The experiment gives no persuasive evidence that routing improves implementation area.

[Protocol](../forge/evaluation/PROTOCOL.md) · [Commitment](../forge/evaluation/freeze.json) · [Input reconstruction](README.md#previously-screened-public-benchmarks) · [Compressed receipts](receipts/public-mapped.json.gz) · [Verifier](scorecards.py)

## RTL-OPT

Use the original public source list and default interface. All 40 designs stay in the denominator. **Seven qualified** for this combinational flow. Among 33 rejected instances, 15 failed the process safety check, 11 had a process form outside the supported wildcard subset, six used unsupported syntax or assumptions and one failed the process port check. Rejections count as zero improvement. There is no claim about untouched input distributions, new repositories or the full RTL-OPT task. This project previously screened these sources. The separately registered default elaborations cannot replace failures on this list.

Each program has three ordered generation opportunities and up to 180 CPU seconds per eligible design. First and search columns give the mean mapped area reduction in percent relative to default synthesis, after the first and up to three attempts respectively. The signed comparison with the best of eight synthesis flows uses their best timing-valid area as its denominator on each design. The W/L/T column counts wins, losses and ties against that reference on the seven eligible designs. It shows losses even when an optimizer legitimately beats default synthesis. A deployment requiring a verified portfolio improvement must retain the original on those losses and ties.

| Program | First % | Search % | vs eight % | W/L/T | Min slack ns | Generation CPU s | Verification CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sparse Trace | 2.422 | 2.828 | 0.537 | 4/2/1 | 0.758 | 91.8 | 173.0 |
| Sparse INT8 | 1.687 | 2.985 | 0.719 | 4/2/1 | 0.757 | 185.5 | 177.2 |
| Unchanged trunk | 2.080 | 2.799 | 0.504 | 4/2/1 | 0.759 | 57.9 | 161.3 |
| Experts disabled | 2.080 | 2.799 | 0.504 | 4/2/1 | 0.759 | 56.8 | 168.2 |
| Experts shuffled | 2.239 | 2.814 | 0.529 | 4/2/1 | 0.758 | 96.4 | 167.9 |
| Compact coverage | 2.113 | 3.172 | 0.953 | 4/2/1 | 0.754 | 49.0 | 170.5 |
| Compact early operand | 2.422 | 3.272 | 1.068 | 4/2/1 | 0.757 | 48.2 | 167.9 |
| Fixed decisions | 2.190 | 2.611 | 0.251 | 4/3/0 | 0.757 | 34.9 | 191.6 |
| General Qwen3.5-2B editor | 0.382 | 0.382 | −2.345 | 1/6/0 | 1.126 | 650.7 | 76.7 |
| Qwen2.5-Coder-1.5B constrained | 0.701 | 0.701 | −1.883 | 0/7/0 | 1.127 | 474.5 | 46.2 |
| Qwen3.5-2B constrained | 1.054 | 1.311 | −1.241 | 2/5/0 | 1.127 | 551.5 | 121.5 |

The eight-flow synthesis portfolio alone averaged 2.277% against default ABC and cost 297.8 CPU seconds. The candidate systems share its technology, virtual 2 ns constraint and validation flow. The comparison between generation methods uses a common ceiling, so actual costs differ. Verification time in the table charges each proposal for its proof even when another arm supplied a reusable identical receipt. Minimum slack includes retained valid originals. Method totals in the machine-readable output also include the actual incremental verification charge, status counts, solution hashes and first-attempt details. There was no GPU use.

Sparse INT8 wins twice and loses once head-to-head against the early operand checkpoint. Those three area differences have different magnitudes. A single repository with seven eligible designs cannot resolve generalization, and choosing the largest of 34 means on this screen is descriptive. The measurements use mapped cell area and setup timing. They establish neither post-route gains nor hardware performance.

## Additional RTL-OPT default configurations

We evaluated [11 additional configurations](parameter-cases.json) after proving the [fixed default elaborations](elaboration.json). This is a separate analysis of the same repository. Nine of the 11 had a valid standard reference. RTL-OPT 019 missed timing and the reference for 026 timed out. Both contribute zero improvement. Apply the same area, proof, timing and search definitions as above.

| Program | First % | Search % | vs eight % | W/L/T | Min slack ns | Generation CPU s | Verification CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sparse Trace | 8.879 | 9.546 | -2.426 | 3/6/0 | 0.618 | 105.6 | 231.4 |
| Sparse INT8 | 9.229 | 9.471 | -2.445 | 3/6/0 | 0.618 | 187.4 | 231.0 |
| Unchanged trunk | 9.107 | 9.409 | -2.613 | 3/6/0 | 0.618 | 74.3 | 232.9 |
| Experts disabled | 9.107 | 9.409 | -2.613 | 3/6/0 | 0.618 | 77.4 | 232.9 |
| Experts shuffled | 9.199 | 9.546 | -2.426 | 3/6/0 | 0.618 | 105.5 | 228.3 |
| Compact coverage | 8.739 | 8.935 | -3.113 | 2/7/0 | 0.618 | 66.1 | 229.9 |
| Sparse with neural cells | 9.153 | 10.131 | -1.755 | 3/5/1 | 0.619 | 138.4 | 253.8 |
| Fixed cell control | 9.351 | 9.351 | -2.634 | 3/6/0 | 0.618 | 84.4 | 198.7 |
| Fixed decisions | 9.260 | 9.260 | -2.758 | 3/6/0 | 0.618 | 51.1 | 200.0 |
| General Qwen3.5-2B editor | 6.578 | 6.578 | -6.232 | 1/8/0 | 0.618 | 932.1 | 144.1 |
| Qwen2.5-Coder-1.5B constrained | 7.674 | 7.674 | -4.738 | 1/8/0 | 0.618 | 667.8 | 72.7 |
| Qwen3.5-2B constrained | 8.117 | 8.437 | -3.772 | 2/6/1 | 0.618 | 758.5 | 233.0 |

The eight synthesis flows averaged 11.961% savings against default at 1602.3 CPU seconds. The strongest of the 34 proposed methods on this panel was the neural cell variant. It won three comparisons with the portfolio and trailed by 1.755 percentage points on the signed metric. The standard sparse method matched the shuffled routing mean. A deployment that kept only the standard sparse wins over all eight flows would achieve a mean further reduction of 1.791%, at the additional cost of computing both. These are mapped estimates. The trial did not isolate a robust routing benefit.

The [compressed receipts](receipts/parameters-mapped.json.gz) contain 1,395 records from four sessions. The sessions logged 8,614.67 CPU seconds, with zero GPU use. The independent accounting dry run verifies all 34 arms, restores unresolved trials to the source and rejects six tampered records. Regenerate with the [default-configuration recipe](README.md#previously-screened-public-benchmarks) and compare to the recorded runs with the verifier below.

## Yosys simple

One of 86 designs qualified. Default area was 18.620 µm² and both sparse policies returned 18.088 µm², matching the best synthesis reference. The corresponding mean over all 86 inputs is 0.0332% against default, with zero gain against the portfolio. The limited source coverage dominates this result.

## Repeated OpenROAD measurements

We followed the final mapped selection of nine frozen methods through placement, detailed routing, extraction and timing. The comparator uses the smallest timing-valid mapped result of eight, fixed before routing. A win requires a mapped gain and two successful implementation runs against **both** this comparator and default ABC. No other candidate can replace one that failed. Unverified trials receive zero. The same die, 2 ns timing contract, Nangate45 library, repair settings and tools apply to both sides. These are design-tool measurements. No fabrication or power measurements took place.

The table reports means over all 40 raw RTL-OPT designs. Route attempts were triggered by verified mapped improvements against default ABC. The ABC column requires a repeatable routed win against default. The strict column additionally requires the portfolio checks. Fallback explains why these numbers cannot be subtracted directly from the signed mapped comparison. The model names refer to the original frozen protocol. The later V2 continuation was outside this experiment.

| Method | Routed candidates | Strict wins | ABC % | Strict % |
| --- | ---: | ---: | ---: | ---: |
| Sparse Trace | 6 | 3 | 2.053 | 0.8115 |
| Sparse INT8 | 6 | 3 | 2.170 | 0.919 |
| Fixed decisions | 6 | 4 | 1.958 | 0.784 |
| Compact coverage model | 6 | 3 | 2.303 | 1.097 |
| Experts disabled | 6 | 3 | 2.031 | 0.788 |
| Experts shuffled | 6 | 3 | 2.039 | 0.800 |
| General Qwen3.5-2B editor | 2 | 1 | 0.296 | 0.237 |
| Qwen2.5-Coder-1.5B constrained | 3 | 0 | 0.494 | 0.000 |
| Qwen3.5-2B constrained | 4 | 2 | 0.975 | 0.383 |

All four of the first methods tie at 139.650 µm² on `rtlopt-001`, against 173.698 µm². On `rtlopt-012` the compact model reaches 24.206 µm² with +1.507899 ns slack. Sparse Trace reaches 27.398 µm² with +1.563511 ns against 27.930 µm². These two comparisons explain why a large percentage on a single design is weak evidence for expert specialization. On Yosys simple all nine methods receive zero strict credit over 86 inputs.

Across both groups the follow-up spent 2,255.61 CPU seconds including 1,596.57 seconds in 90 distinct layout executions and zero GPU seconds. Sharing requires identical proof-bound mapped inputs. The two independent reruns always have distinct execution indices. [The result table](receipts/public-routed.json) links back to [proof and route receipts](receipts/public-routed.json.gz). The [checker](audits/layout_panel.py) recomputes decisions from these and the original mapped receipts. It rejects changed selection indices, missing EQY, altered timing, shared execution indices and inconsistent cost accounting.

Use the [public reconstruction commands](README.md#previously-screened-public-benchmarks) first. Give `platform` the pinned OpenROAD platform directory. For receipt verification alone only the final command is needed.

```sh
python3 forge/evaluation/route_panel.py "$d/public" "$d/public/cases.json" \
  "$d/public-results" "$platform" "$d/public-routes" --nangate45-2ns \
  --arms trace int8 fixed compact off shuffle editor q25 q35
python3 studies/audits/layout_panel.py public --test
```

## Audit and reconstruction

Run from the repository root with Python and NumPy. Verification loads the existing evaluator using a read-only in-memory collection. Six negative tests change formal flags, source bindings, definedness or implementation evidence and require rejection.

```sh
python3 studies/scorecards.py public --test --output public-results.json
python3 studies/scorecards.py parameters --test --output default-results.json
```

For a full replay first reconstruct the [pinned benchmark cases](README.md#previously-screened-public-benchmarks) and run the frozen panel. Use a disposable checkout to rebuild the bundled receipt file.

```sh
python3 studies/scorecards.py public --build "$d/public-results" "$d/public/cases.json" \
  --test --output "$d/replay.json"
```

The archive contains 5,297 data records across both source lists. The export omits design text, model completions and solver work directories, and replaces interfaces and constant maps with content hashes. Before writing, the verifier compares the complete recomputed report against evaluation of the unredacted local receipts. It checks the frozen recipe, program order, timing, independent proof metadata, cap and output choice. Receipt validation cannot replace running the proof tools again. Tool time and proposal availability under the CPU ceiling can vary on replay. The original seven sessions recorded 7,215.3 CPU seconds of execution plus 52.9 seconds of setup. These are summed process costs for both panels.

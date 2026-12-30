# Local inference

[alu_choices.py](alu_choices.py) accepts a synthetic training specification or an already canonicalized, binary combinational processor ALU. It does not download sources, read an evaluation ledger or train on the supplied case. All generated processor RTL stays in the caller's output directory. Use the surrounding repository's pinned tools, Nangate45 library, Python dependencies and processor input contract.

## Shell invocation

From the repository root, set `RUN` to a new writable scratch directory and `BANK` to the synthetic training bank path. The following commands prepare the local estimator and run three independent methods on the same example.

```bash
S=studies/challenger
make -C studies/tiles _basis.so
make -C studies/weave
make -C studies/arrival
bash "$S/reproduce.sh" "$BANK" "$RUN" bank
bash "$S/reproduce.sh" "$BANK" "$RUN" build
export TMPDIR="$RUN" TRACE_APPROX="$RUN/_approx.so"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for method in linear hardware blend; do
    python3 "$S/alu_choices.py" "$BANK" "$RUN/synthetic-$method" \
        --index 3974 --policy "$method" || exit 1
done
```

For a local processor file, omit `--index`. Set `SOURCE` to the authorized source. If the processor extraction does not support the input, the invocation fails and records no selected candidate. The tool has no command that enumerates processor datasets.

```bash
for method in linear hardware blend; do
    python3 "$S/alu_choices.py" "$SOURCE" "$RUN/local-$method" --policy "$method" || exit 1
done
```

The first slot of each adaptive policy equals its static first slot. Use one of the following modes to measure a batch or activate feedback.

| Flow | Observations |
| --- | --- |
| `--flow none` | Default. Emit three graph-checked RTL candidates with no optimization measurements. |
| `--flow isolated` | Map each submitted AIG and use isolated timing. This is the synthetic study's first flow. |
| `--flow rtl` | Resynthesize the RTL. Check the emitted and mapped logic and run timing. This is a new implementation flow when used on synthetic cases. |

```bash
python3 "$S/alu_choices.py" "$BANK" "$RUN/adaptive" \
    --index 3974 --policy linear_adapt --flow isolated
```

Each run creates a fresh folder with `trace.json` and up to three separate `choice-1.v`, `choice-2.v`, `choice-3.v` files. Use only one module version in a composition. A measured run reports a one-based `winner` for the smallest timing-clean submission. This is a nomination. It omits comparison to the external fallback and any source-level SAT, EQY or routing audit. The program exits with status 3 if no candidate was emitted or no measured proposal met timing. Missing outputs and failed timing consume the allocated attempts. Preserve these cases in any evaluation denominator.

## Controls and weights

Each run constructs at most 60 complete graphs including aliases. The synthetic mode uses the original panel. The processor default is the hybrid panel, which adds signed rows and dynamically solved Boolean bases. The optional `--panel travel` needs a recognized shift operator. The `--auxiliary linear` option is for a separately detected independent adder. Set these options identically across all compared methods.

* `hardware` takes the three smallest AIGs. `small` uses a size adjustment and different carry equations. `prior` reproduces the historical three. None require a checkpoint.
* `size`, `cover` and `blend` are analytical methods. Their adaptive forms use the same overlap update as the ridge estimators.
* `fixed` and `per_width` use the fitted triples stored in [fixed.json](results/fixed.json). These always reconstruct the original panel.
* `linear` is the 17,992-byte all-feature ridge checkpoint. `statistics` is the 5,304-byte compact ridge. `kernel` uses 7,950,864 bytes because it retains training basis vectors.
* `joint` is the primary neural model. Its three checkpoints total 220,208 bytes. `scramble` uses the same nominal seeds with permuted labels. Label shuffling advanced the random stream before initialization. A [separate diagnostic](ASSIGNMENT.md) matches initialization exactly and stays outside the deployment. `policy`, `ensemble`, `affine`, `aig`, `cuts` and `shuffle` are available too.

Add `_adapt` to an analytical or learned predictor for causal updates. The weight directory defaults to `studies/challenger/results/weights`. With `--weights` the only required model files are those for the chosen estimator. Pass `--fixed FILE` when using a fitted triple from a custom location. [The bundle verifier](bundle.py) checks checkpoint identities. The inference trace reports the identities actually loaded.

For prospective evaluation, [stage the inference assets](freeze_inference.py) separately. This copies sixteen estimator checkpoints, the frozen triple table and a manifest. The manifest identifies the local inference scripts and the training and tuning fingerprints. It contains no source code from processors, case list, outcome ledger or experimental report. The inputs total 9,586,562 bytes before the manifest. Keep the surrounding project checkout and tool versions fixed as well.

```bash
python3 "$S/freeze_inference.py" stage "$S/results/weights" \
    "$S/results/fixed.json" "$RUN/adapter"
python3 "$S/freeze_inference.py" verify "$RUN/adapter"
python3 "$S/alu_choices.py" "$SOURCE" "$RUN/frozen-output" \
    --weights "$RUN/adapter/weights" --policy aig
```

## Python integration

Put `studies/challenger` on `PYTHONPATH`. The interface accepts a recovered source in the same format as the repository's existing whole-word constructor.

```python
from alu_choices import library, processor, propose

lib = library()
rec, taps, proof = processor(source_bytes)
items = propose(rec, taps, proof, lib, policy="linear")
for rtl_bytes, trace in items:
    if rtl_bytes is not None:
        consume(rtl_bytes, trace)
```

For adaptive use, supply a callback with signature `report(rtl_bytes, trace)`. Return a dictionary with `area` in µm² and `slack` in ns under the standard 2 ns constraint, or return `None` on failure. If an explicit `cec` field is present, it must indicate success. The callback receives a copy of the current trace after the graph check. Each invocation spends one attempt. The model cannot request another candidate after the third slot.

```python
items = propose(rec, taps, proof, lib, policy="linear_adapt", report=measure_one)
```

For batch use, cache a `Constructor(policy, weights)` and call its `submit(site, lib, report=...)` method on each `Site.recovered(rec, taps)` or `Site.synthetic(row)`. Only static model weights and configuration persist. Each invocation starts with an empty measurement history.

With a staged directory, `freeze_inference.load(directory, policy)` verifies the manifest and returns this cached constructor. Call `submit` separately per method and source. A reporting wrapper may cache identical verified graph results across methods. Return a cached result only if that method has already selected the graph. Do not combine submissions from different methods into a single three-attempt score.

## Source and checkpoint allowlist

[The dependency list](allowlist.json) pins project sources and the frozen estimator files by SHA-256. It includes the sources the repository reads when computing code identities. The staging command starts from a complete project checkout and creates a separate directory containing only these inputs and the list itself. It copies no library, compiled binary, processor module, design list, synthetic example, training bank, report or saved trajectory. Use the same external Python and synthesis environment as the repository. In particular, set `LIB` to the pinned Nangate45 Liberty file. Use a fresh interpreter to avoid previously imported project modules with short names.

The list contains 172 project source and build files. The 18 asset files are 16 fitted checkpoints, the fixed-portfolio table and the deployment manifest. The dependency trace covers Python imports, source files read by the code identity routines, the native libraries loaded by the constructors and their build instructions. The separate no-learning basis rule is included. This checkout supports inference. A full retraining or processor audit uses the surrounding project.

```bash
python3 "$S/stage_sources.py" stage "$RUN/adapter" "$RUN/isolated"
cd "$RUN/isolated"
make -C studies/tiles _basis.so
make -C studies/weave
make -C studies/arrival
make -C studies/challenger
export TRACE_APPROX="$PWD/studies/challenger/_approx.so" ADAPTER="$PWD/inference"
export PYTHONPATH="$PWD/studies/challenger:$PWD/studies/whole:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 studies/challenger/stage_sources.py verify "$ADAPTER"
```

Keep any external Python dependencies on `PYTHONPATH` and remove earlier project-specific paths. With `source_bytes` set to a complete, supported canonical ALU module, the following snippet runs the three-seed independent neural ensemble. For pinned alternatives replace `policy` with `joint`, `linear`, `kernel`, `scramble`, `cover`, `blend` or `hardware`, and keep the same panel and proof protocol. The constructor and library can be initialized once per process.

```python
import os
import torch
from freeze_inference import load
from alu_choices import Site, library, processor

torch.set_num_threads(1)
lib = library()
chooser = load(os.environ["ADAPTER"], "policy")
rec, taps, proof = processor(source_bytes)
items = chooser.submit(Site.recovered(rec, taps), lib,
                       normalizations=proof.get("rewrites", 0))
```

The default processor panel consists of 60 implementation slots. It can contain aliases. For an adaptive run, instantiate `load(os.environ["ADAPTER"], "joint_adapt")` and pass `report=measure_one` to `submit`. A graph failure occupies its slot and yields `None` in place of the RTL. The caller must handle any source recovery failure and independently verify the selected result against the original source, including every externally visible flag.

For a no-learning processor control, import `BasisFirst` from [basis_control.py](basis_control.py) and set `chooser = BasisFirst()` in the same snippet. This additional rule selects the first orientation, generate carry and top-ranked Boolean basis under three carry topologies. The hybrid panel slots are 36, 38 and 40, numbered from zero. We chose this rule after the Amber results, where it contains the best neural submission. The rule is available separately for subsequent comparisons. It requires the same constructor code and uses no checkpoint.

## Replay the API

The following check reproduces the exact three graph identities for fifteen methods on the lowest-digest synthetic example. It does not invoke new maps. Optional arguments `--source "$AMBER" --receipt "$S/results/development/amber-numeric.json"` repeat the processor comparison for the exposed source. An input digest mismatch terminates the check.

```bash
python3 "$S/interface_check.py" --bank "$BANK" --ledger "$S/results/ledger.json.gz" \
    --weights "$S/results/weights" --fixed "$S/results/fixed.json"
```


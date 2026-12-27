# Additional evaluation roster

[Read the independent CPU results and audit the routed evidence](RESULTS.md)

This [candidate list](roster.json) is an evaluation-only partition. We chose it from public repository metadata and file names before reading the candidate RTL, measuring implementations or running any optimizer on it. We selected by circuit role, availability of Verilog or SystemVerilog, and project diversity. This is a convenience sample. We did not draw a random sample of industrial designs. No data from the listed repositories may train, tune, calibrate or select the tested methods. We cannot audit the pretraining overlap of third-party baselines.

* CPU covers 16 units from five additional repositories. These span arithmetic, control, decoding and shifting, including vector-processor logic.
* Floating point covers seven units from two projects.
* The public [EPFL suite](https://www.epfl.ch/labs/lsi/page-102566-en-html/benchmarks/) contributes all ten arithmetic circuits and all ten random or control circuits. Treat these as standard benchmarks. Verilog names, file sizes and commits come from the [upstream distribution](https://github.com/lsils/benchmarks).

Keep these groups separate from each other and from the frozen primary 25 CPU blocks. The first manifest fixes every group denominator. Publish source licensing, availability, configuration and eligibility for every entry. Never backfill a failure. Unsupported modules, incomplete proofs, timing failures and unresolved baselines get zero improvement. Use the repository as the clustering unit on CPU. Two floating-point repositories cannot establish generalization to other projects.

## Boundary before collection

1. Review the license of each chosen file and its dependencies. Fetch only evaluation inputs, required support and license files at their pinned revision. Do not include upstream RTL, translations, generated candidates or formal work directories in a release. The public artifact contains instructions and measurement receipts.
2. Reject a raw unit larger than 1,000,000 bytes, the source limit used by the optimizer. Six EPFL files exceed it at registration. Never split a unit into more favorable fragments.
3. Use the declared top and default configuration. Resolve includes and packages from the same checkout. For SystemVerilog record translation by the pinned sv2v used for the first CPU evaluation. Treat the translated RTL as the front-end proof boundary. Require an unrestricted defined-input SAT proof of the fixed instance against any normalized exported shell, with no ignored unknown outputs. Preserve ordered port directions, widths, signedness and indices. Exclude stateful logic. Do not tie off any input, specialize legal input cases or simplify under a clock, reset or environmental assumption.
4. Check structural and simulation fingerprints against the earlier panels and within this roster. Preserve a duplicate as an exclusion. Report limitations of this screen. Do not call these previously unseen when a verified overlap exists.
5. Publish the new method choices, weight identities and comparison budgets before access to the RTL. Any algorithm change informed by the new inputs requires a separately labeled exploratory outcome. Retain the original inputs whenever evidence is missing. Report first proposals and bounded search separately. Prices of internal cell programs are diagnostic until the full external implementation and proof gates pass.

The list establishes a pre-measurement commitment only. It is not a result table.

## Reconstruct the held-out inputs

The [50-arm plan](PROTOCOL.md) was [published before fetching the RTL](https://github.com/nazeeh111/Trace-RTL-1B/commit/a9851d39048c57055467b299f4a89db4a3887085). Use the recorded [versions, paths and license checks](sources.json) together with the [pinned revisions](roster.json) and [specializations](units.json). The 43-entry roster includes 22 exclusions. Two CPU blocks use state, one has undefined outputs, six EPFL sources exceed the limit and 13 EPFL blocks have unsupported interfaces. The [screen](eligibility.json) retains these rows. We obtained 13 CPU, seven floating-point and one EPFL [combinational cases](cases.json). In particular, we can make no suite-wide efficiency claim from the single eligible EPFL case.

Follow the [CPU toolchain recipe](../cpu/README.md) to set `SV2V` and the [evaluation instructions](../README.md) through the fixed RTL-OPT instances in `$d/parameters`. Use a separate private scratch directory outside this checkout, set `compact` to the directory of local agent models and `platform` to the [routing platform](../../forge/README.md). Rebuild the [continuation weights and native libraries](../continuation/README.md#reproduction). Run these commands from the repository root.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
i=studies/independent
b="$d/additional"
python3 "$i/methods.py" --compact "$compact" --verify
python3 "$i/qualification.py"
python3 "$i/rebuild_panel.py" "$b" --fetch --sv2v "$SV2V" --params "$d/parameters" --summarize
python3 "$i/enroll.py" "$b"
python3 "$i/boundary.py" "$b"
python3 "$i/methods.py" --input "$b" --cases "$b/cases.json" --out "$d/extra" \
  --compact "$compact" --nangate45-2ns --references-only
python3 "$i/methods.py" --input "$b" --cases "$b/cases.json" --out "$d/extra" \
  --compact "$compact" --nangate45-2ns --existing
python3 "$i/paired.py" "$b" "$d/extra" --out "$d/layouts" --platform "$platform" \
  --nangate45-2ns --only extra04_rvx_core_branch
```

Pass one or more case identifiers to `--only` for routing. Use one worker per design for layouts. Pass `--only` and optionally `--arms` to `methods.py` to split evaluation into disjoint assignments. For failed defaults, `paired.py --fallback` records the same original-file decisions for all arms without initializing 50 proposers. Each process checks the plan and input hashes. Keep raw inputs, generated RTL and tool working directories private. A tool timeout or missing comparator can suppress a gain on a busy host. The front-end proof hashes in [the runtime log](front-costs.json) identify this execution. Proof logs can contain process-specific resource and time fields.

The first pass runs the conversion twice. The second [proof](boundary.py) also removes synthesis hints and checks that ordered cases agree with the proof specification under every binary input. It binds the interface and output hash to the first pass. Changes after registration covered single-threaded sv2v execution with a heap limit and a fingerprint export retry for an internal unknown bit in the RVX decoder. The retry uses the default ABC pass and a separate equivalence check only to obtain a duplicate signature. It leaves the exported source and optimization procedure intact. Fingerprints help detect duplicates but cannot establish independence from all previous designs. As with the primary corpus, translated SystemVerilog and the selected parameters define the semantic boundary. Never replace a parameterized or sequential parent with these modules.

## Diagnostic for AIGER export failures

During initial evaluation Yosys 0.33 refused to serialize some specifications despite proof that their outputs were defined. We specified this **after** observing verifier failures. The affected designs keep zero credit in the registered study. For a separate sensitivity analysis, [the adapter](aiger_adapter.py) retries only a specific internal X/Z serialization error on the specification, retains the unrestricted definedness check and requires a SAT proof after reading back the exact binary graph, restoring ports by name. A failed check rejects the implementation. The candidate and mapped checks remain in force. No input is tied off. Neither the plans nor any weights are refitted.

```sh
python3 "$i/aiger_adapter.py"
python3 "$i/sensitivity.py" --compact "$compact" --verify
case_id=extra03_rvx_core_alu
python3 "$i/sensitivity.py" --primary "$d/extra" --input "$b" --cases "$b/cases.json" \
  --out "$d/diagnostic" --compact "$compact" --only "$case_id" --nangate45-2ns --references-only
python3 "$i/sensitivity.py" --primary "$d/extra" --input "$b" --cases "$b/cases.json" \
  --out "$d/diagnostic" --compact "$compact" --only "$case_id" --nangate45-2ns --existing
python3 "$i/paired.py" "$b" "$d/diagnostic" --sensitivity --out "$d/diagnostic-layouts" \
  --platform "$platform" --nangate45-2ns --only "$case_id"
```

Run only on a failed default with the indicated error. The [derived plan](sensitivity.json) checks the original byte commitment and every selected optimizer configuration. Its distinct identity also binds the additional proof logic. Fresh mapped and routed rechecks use the corresponding verifier throughout.

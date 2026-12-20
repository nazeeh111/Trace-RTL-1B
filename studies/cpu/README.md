# Locked combinational CPU challenge

The evaluation unit is a complete combinational module at one fixed configuration. The lock contains 25 units from eight upstream repositories. The 40 candidates are a curated sample from nine public projects, including upstream candidates that failed eligibility. Treat results within each project as correlated. Report all locked units and group by repository. No implementation measurements, learned scoring or model outputs entered selection.

## Rebuild

Use a fresh scratch directory on Linux x86-64 with Python 3.10+, Yosys 0.33 (git 2584903a060), curl and unzip. Set KIT to this kit's absolute path. The following commands fetch [sv2v v0.0.13](https://github.com/zachjs/sv2v/releases/tag/v0.0.13), verify its archive, retrieve only pinned project files and rebuild. The program also checks the executable hash.

```sh
set -eu
(cd "$KIT" && sha256sum -c SHA256SUMS)
curl -fLsS https://github.com/zachjs/sv2v/releases/download/v0.0.13/sv2v-Linux.zip -o sv2v.zip
echo '552799a1d76cd177b9b4cc63a3e77823a3d2a6eb4ec006569288abeff28e1ff8  sv2v.zip' | sha256sum -c -
unzip -q sv2v.zip
export SV2V="$PWD/sv2v-Linux/sv2v"
python3 "$KIT/rebuild.py" --fetch-only --jobs 2
python3 "$KIT/rebuild.py" --offline --jobs 2
```

Keep raw, translated and normalized RTL, network representations and third-party binaries local. The kit contains reconstruction recipes, metadata, hashes and solver receipts only. Consult each upstream license before redistribution. The [source manifest](sources.json) records the canonical GitHub owner, commit and tree, repository visibility and fork flag at acquisition, license for the selected paths, and SHA-256 of every fetched file including LICENSE. For example, the license for ao486 specifically covers its rtl subtree. All files come from the repository's own source tree. No vendor directories or prior cover, blocks, parity or RTL-OPT projects were used as candidates.

Use only `designs/` after a successful run. It contains .v, .json, binary .aig and ASCII .aag with the same basename as the top. `front/<name>.ys` reads the corresponding upstream configuration and selects its top, before process lowering or optimization. Run from the scratch root, appending a newline and your native synthesis commands. `build/` also contains rejected units and is excluded from evaluation. A timeout, tool error or changed hash fails the rebuild instead of changing the cohort.

## Preparation and proof boundary

The unit lists, includes and configuration names are pinned in candidates.json. Plain Verilog uses the Yosys frontend directly. SystemVerilog uses sv2v with SYNTHESIS defined, SCR1 uses its RV32IC base configuration, and RSD uses its design compiler synthesis defines. Wally requires an explicit configuration argument. The recipe imports the project's configuration and parameter definitions into a local package and supplies its P or LLEN value as a parameter default. The integer ALU uses rv64i. Other Wally units use rv64gc. No primary inputs are tied or constrained. Names are disambiguated at the top level.

The canonical export uses Yosys proc -norom, flatten, opt, setundef -zero and opt_clean, retaining word-level operations in JSON and Verilog. Symbolized AIGs follow synth -noabc, aigmap and clean. A separate elaboration of the input before opt and setundef is checked against the exported Verilog using a flattened miter, SAT with undef propagation, all defined binary input vectors and no ignored reference X values. An observable mismatch or reachable X excludes the unit. SAT covers the source as interpreted by this frontend. It does not validate the SystemVerilog translator, ISA compliance, sequential processor behavior or a later optimization. Independently prove each rewrite and recheck implementation constraints.

## Fixed filters and duplicate screening

Require no state, ordinary zero-based unsigned scalar or vector ports, complete AIGER symbols, a bus of at least 16 input bits, at most 1,024 bits per direction and 128 to 24,000 AIG AND nodes inclusive. No clocked, cryptographic or security units were selected. lock.json records every rejection and the accepted file hashes. Nested source units are excluded when their parent qualifies. Remaining candidates are processed in lexicographic order. Reject repeated raw file hashes or matching circuit signatures against the prior snapshot or earlier retained entries.

The simulation signature uses 4,096 deterministic binary patterns per input, then sorts the output traces with complement canonicalization. The second signature recursively hashes AND fanins in sorted order with polarity preserved and all input identities erased. The resulting output tree hashes are sorted. These checks can conservatively reject distinct circuits and can miss equivalent designs with different structures or input permutations. They are duplicate screens, not equivalence proofs or a guarantee against undocumented common ancestry.

The fixed prior.json snapshot covers the 16 earlier blocks and cover graphs plus 80 RTL-OPT files (originals and references) at [25e4bbe](https://github.com/hkust-zhiyao/RTL-OPT/tree/25e4bbe052f02fde7f34eb8c3e37a7656e7dce20/benchmark). RTL-OPT entries have source hashes. The 58 files accepted by the combinational AIG frontend also have signatures. The remaining 22 were sequential or unsupported by that frontend. The parity suite is excluded by family and upstream provenance. Synthetic task families and independently written CPU implementations may still share common arithmetic primitives.

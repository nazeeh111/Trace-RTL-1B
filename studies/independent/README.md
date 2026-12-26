# Additional evaluation roster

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

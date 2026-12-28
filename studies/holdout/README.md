# Processor transfer study

What survives when a synthesizer meets a processor family its training loop has never seen?

The [subject list](subjects.json) fixes 42 files in 27 repositories, including one primary datapath per repository. It was assembled from public repository metadata, file names and sizes before downloading source for this study. Its SHA-256 is `d1129da1062955ab108f051eef9328d47da9791ebb278ecc438f8684bb6236b1`. The sample is purposive. It includes educational processors, larger SystemVerilog projects, a cache controller and GPU logic. A file is a candidate block. It can fail to qualify.

## Order of operations

1. Register this list. Freeze the programs, weights, tool contract and budgets in a subsequent public revision before source acquisition. Keep model training, checkpoint selection and prompt development separate from these designs.
2. Check licensing at the pinned revision, including any applicable file-level terms and dependencies. `license_hint` is a repository label. Use only permitted source. Record reconstruction inputs, hashes, top, translation and exclusions. Do not publish upstream RTL in this study.
3. Identify related projects and compare source and normalized logic fingerprints against training, earlier development panels and this roster. Keep the earliest eligible item in a duplicate group for distinct-design results. Group related processor families for uncertainty estimates. Retain an explicit row even for an excluded item. An unseen repository does not establish that an architecture, Boolean function or pretrained model's source is unseen.
4. Evaluate every program on the same qualified interfaces. Keep full behavior for every binary input. Reject unsupported state, clock, reset, test controls, unresolved assumptions, ambiguous translation or unverified outputs. Never add an opcode restriction to make an edit work.
5. Repeat the successful implementations independently. Preserve failed runs and describe any repair separately from the frozen run. A missing check retains the submitted design.

## What counts

Keep a primary 27-datapath table and a 42-entry deployment table. Show signed paired differences, first attempts, search, exclusions, ties, failures and CPU or accelerator costs. Count abstentions and failures as zero saving in deployment means. Give timing recovery its own column when the original misses the constraint. A group of variants of one source supplies one comparison per method.

Report mapped estimates separately from repeated extracted timing and area after detailed routing. A physical result needs the same library, constraints, floorplan, placement and routing recipe on both sides, equivalence through the routed netlist, clean implementation checks and nonnegative timing slack. Preserve the worst slack across repeats. These are EDA results. There are no silicon measurements.

The comparisons of interest are against the strongest complete classical baseline and against interventions on the learned part of the same pipeline. Present the general coding agent and compact baselines under matched limits. Show any stronger unlimited search separately. Include the absolute difference, uncertainty clustered by family and sensitivity to leaving out each family. Do not infer a learning advantage solely from a gain versus ordinary synthesis.

This first registration establishes the sample and reporting convention. It contains no benchmark scores.

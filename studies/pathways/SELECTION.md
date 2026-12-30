# Can a model predict useful wires before it knows how to build them?

[Prospective processor sample](subjects.json) · [Verify selection](withheld.py) · [Earlier experiment](../transfer/REGISTRATION.md)

A useful signal may increase the area of a partial circuit. Standard local scores can discard it before another gate has a chance to use it. We will test whether predicting internal Boolean functions from the required behavior helps a constructor survive those decisions. Each predicted function is an intermediate goal. The constructor still has to find a legal computation and the verifier has to check the whole result.

## What is fixed here

This commit fixes the 18 primary files and 21 supplemental files, the denominator and the order of work. Selection used public repository metadata, filenames, sizes and license hints. No target RTL was requested for this study at selection time. The researchers can still develop the method using prior designs, including the earlier 34-processor experiment.

The sample is purposive. We sought independently maintained processors across architectures, including non-RISC-V designs. We preferred a named execution-stage ALU, arithmetic or multiply unit and used a single primary file per repository. Supplemental files cover decoding, issue, control, shifts and arithmetic. We excluded repositories and owners on the recorded project inventory, along with likely derivatives identifiable by name. A shared ISA does not establish a common implementation. Further lineage and duplicate checks are necessary. The sample includes educational projects. It cannot measure prevalence across commercial processors or rule out prior exposure by external pretrained models.

## Before scoring

1. Publish a separate lock for the methods, checkpoints, constraints, implementation flow, controls, search limits and analysis **before fetching the selected RTL**. Do not train on any of these projects or their variants. License hints require review against pinned sources and individual files.
2. Establish the original interface, assumptions and behavior. Check the previous processor inventories and the new sample for shared content and circuit structure. Record dependency, license, duplication, proof and other exclusions. No replacements.
3. Report all 18 primary rows with every rejection, unsupported case and unverified gain scored as zero. Keep eligible-only estimates and supplemental blocks separate. Group related projects by family in uncertainty estimates. Keep first submissions and search distinct.
4. Include strong synthesis and coding baselines, the frozen predecessor and interventions on the learned signals under comparable budgets. Record actual costs. Distinguish mapping from repeated physical implementation and check equivalence and timing independently. Report negative results. A better aggregate over standard synthesis alone cannot attribute the gain to learning.

Run `python3 studies/pathways/withheld.py` from the repository root to verify the selection and prior-owner check. This check uses metadata only.

# Can learned circuit construction beat synthesis on new processors?

[Frozen methods and local use](REGISTRATION.md) · [Execution settings](frozen.json) · [Verification](deploy.py)

The [sample](subjects.json) fixes a primary datapath from each of 34 processor repositories. Its 31 additional processor blocks include branch and decoder logic. A GPU and three CPUs with possible links to prior processor families are separate diagnostics. The first selection uses repository metadata, paths, sizes and license labels. No selected RTL was downloaded for this study when this list was recorded.

Run `python3 studies/transfer/roster.py` to check the exact manifest, revision consistency, selection order and repository separation. [Earlier projects](previous.txt) and the [first processor panel](../holdout/subjects.json) are outside this sample. An unfamiliar project can still contain familiar code. Before enrollment we will check dependencies, ancestry, permission to use each file, source hashes and normalized circuit fingerprints, including overlaps with the earlier panel. Preserve the first representative of a duplicate in manifest order. Document exclusions and connected families. Keep upstream RTL local.

## Experiment order

1. Publish this list. Freeze eligible methods, interfaces, weights, resource limits, technology, implementation flow and endpoints in a subsequent commit before acquiring RTL. Use only synthetic training and earlier development circuitry to choose methods. Treat the earlier panel as prior exposure in this new study.
2. Rebuild each subject at its pinned revision, with independent translation and equivalence checks. Keep the original for any unverified dependency, changed interface, state element, undefined output, unverified assumption or other unsupported behavior. Count excluded and failed primary subjects in the full denominator. Also report eligible subjects separately. No substitution.
3. Score the first submission and equal-budget search separately. Compare with the original under multiple synthesis recipes, strong construction heuristics, compact policies, frozen controls and general coding models. Include direct changes to learned decisions under the same proposal budget. Compare complete arms only and mark unfinished work as pending.
4. Require two independent implementations, including routed equivalence and passing timing and electrical checks, before claiming a physical win. Distinguish mapped area, post-route cell area and silicon measurements. Report both the complete sample and the grouped family estimates. A win over baseline synthesis alone cannot establish the value of learning.

This is a purposive sample of independently maintained projects, including educational processors. A candidate file can be sequential, incomplete or otherwise ineligible. Public availability also prevents any guarantee of novelty to a pretrained external model.

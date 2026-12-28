# Temporary training note

[Fit-only examples and replay](https://github.com/nazeeh111/TraceForge/blob/fec57696e5b38b05babba8ec6bd5e2347fcd2ead/docs/trajectories.md) give 263 proved word rewrites from 243 parents. Run `python3 scripts/check_feedback.py`. Keep each parent together, preserve its legal rows and translate word actions before gate training. Exclude all evaluation data.

Try sampling among actual failing rows. In this five-bit bank the [first mismatch](https://github.com/nazeeh111/TraceForge/blob/26c146a32713e9155d4d2e3b3f8ba6cf55b4977e/results/feedback-diagnostic.json) left 1,286 wrong choices uncontradicted. [Uniform disagreements](https://github.com/nazeeh111/TraceForge/blob/75be1210f67c0fef2b180a2522024581f51de0e1/followup/results/mask-audit.json) left one. Check downstream gains separately. A row refutes completed candidates that fail it. It says little about individual gate prefixes.

Delete this branch after review. No merge needed.

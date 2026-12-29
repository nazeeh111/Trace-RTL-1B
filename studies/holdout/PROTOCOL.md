# Processor transfer, frozen experiment

[First registration](https://github.com/nazeeh111/Trace-RTL-1B/commit/9d454d237798dc8cf99a616755262f8be6485a57) · [Sample](subjects.json) · [Programs](frozen.json) · [Execution](panel.py)

## The bet

A gate program can add an intermediate that pays for itself across outputs. A full word may need a different construction near its slowest bits. **Can a network choose useful intermediates and adapt its next construction to the first implementation report?**

The primary method is `respond`. Evaluate its first submitted design and the result of three submissions, including failures. A successful search can come from a compiler, a learned proposal, the score model or extra trials. Measure those effects separately. No fitting, policy selection, prompt editing, calibration or retries with new settings on these processors.

## Population

The primary population consists of the 27 rows marked `datapath`. Also report deployment over all 42 roster entries and performance conditional on qualification. A repository contributes one primary design even when additional modules qualify. Preserve every exclusion. Disclose educational and production provenance when known, the number with recoverable arithmetic profiles and which earlier corpora were compared. Cluster known derivatives of the same processor in one family before scoring.

Screen against earlier source, AIG structure and 4,096-vector signature inventories and within the roster. Use [the previous design profiles](previous.json). Compare recognizable bus signatures against the two synthetic corpora including the projections onto arithmetic and logic alone. Repeated opcodes, widths, secondary flags or changed shifts may hide related circuits. A matching projection causes conservative exclusion. Missing recognition remains visible. An unmatched fingerprint cannot establish that two designs are unrelated. The source history of general coding models is unknown.

Evaluate at default parameters with reviewed dependencies. Reject unresolved assumptions, state, protected signals in use, undefined outputs and unproved elaborations. Run the translator and interface checks twice. Prove that ordered-case semantics of the translated source agree with the exact unrestricted specification used to check candidates. Reprove that boundary at enrollment. SystemVerilog translation itself must be trusted where needed.

## Endpoints

For each design let `A` denote the minimum area of the timing-feasible reference mappings. Require that all eight references verified, the default meets timing and the winning candidate is fully checked. For candidate area `B` with nonnegative slack, credit `100 × (1 − B/A)` only for a strict improvement. Otherwise give zero credit and keep the original. This mapped endpoint is separate from the ordinary ABC-only comparison. An internal `accepted` flag on an individual proposal in the evaluation ledger refers only to ABC. It cannot authorize delivery.

The primary physical endpoint uses the winning three-slot submission as fixed by mapping. Route that submission, the default and the best feasible mapped reference twice with the same floorplan, library, toolchain, port policy, repair procedure and constraints. A valid result needs independent agreement including extracted interconnect, routed equivalence, zero physical and electrical violations, nonnegative slacks and a strict area win against both. Use the same fractional reduction relative to the routed implementation of the best mapped reference. Report minimum slack across repetitions. The best mapped recipe may differ from the recipe minimizing routed area. Report broader route sweeps separately.

Failures receive zero deployment credit even where a proxy looked better. Distinguish outstanding work from completed failures. Show paired differences on a common set and count missing rows explicitly. Do not rank partial methods as complete. Report timing rescue on a verified but late default in a disjoint diagnostic under the same proposal budget. A timing repair is never installed. A routed win in that diagnostic requires that the default itself pass both physical runs.

## Competitors and attribution

| Question | Comparisons to `respond` |
|---|---|
| Does the billion-parameter branch pay for itself? | `smallresponse` disables the residual experts. `parentresponse` uses V2 residuals with the same shared V3 network. `flipresponse` changes the expert address. `searchresponse` substitutes explicit search. |
| Can conventional circuits do as well? | `fastresponse` keeps learned feedback with conventional starting cells. `strongword` submits fixed linear, parallel and mixed carry constructions chosen on earlier development work. `nolearn` uses a structural cost. `strongsearch` uses explicit enumeration. |
| Do verified reports change a decision? | `blindresponse` retains the writer with measurements masked. `rankresponse` can rescore with reports but cannot change the proposals using them. Compare first-slot agreement and later choices. |
| What survives open-loop search? | `whole` and its `dense`, `redirect`, `frozenff` and price interventions. Compare `construct` and its gate and readout interventions. |
| How strong are earlier pipelines? | `compiler`, `structural`, `fixed`, `classic`, `unchanged`, `compact`, `int8v2`, `plan8` and the remaining registered controls. |
| Can a general coding model do this? | `q25`, `q35` and `editor` use the sealed local Qwen-based synthesis and editing interfaces. Report their feedback, program restrictions, timeouts and failures. These are constrained agents. |

The main classical comparison is to the strongest complete single method by population mean among `strongword`, `nolearn`, `strongsearch`, `compiler`, `structural`, `classic` and `fixed`. Include all individual comparisons. Also give the design-wise maximum over this set as a more expensive oracle. A head-to-head claim requires beating the complete contenders. Winning against ordinary synthesis alone does not show an advantage from learning.

Show paired wins, ties and losses, arithmetic mean over designs, family means, leave-one-family-out range, and 95% family-resampling intervals (20,000 draws, seed 3159). Resample whole families with replacement. Report paired sign-flip results on family-level differences, exact up to 20 families and otherwise 100,000 draws at the same seed. Treat comparisons across controls as exploratory. Do not infer independence from repeated tool executions or from more than one design in a family.

## Resources

One thread per proposal process, three implementation submissions and 180 cumulative CPU seconds including descendants. The same maximum applies to every method. No fourth proposal after a failure. The neural response policy may query up to 60 internal graph features per constructed dialogue. Regenerating the prior in subsequent rounds consumes proposal time. Report training, setup, proposal CPU, verification CPU, physical implementation and reuse separately. Share verification only for identical requests. Replays remain distinct. Budget equality at the cap does not imply identical CPU use.

Use the [fixed tool contract](../../forge/README.md), Nangate45 typical cells, 2 ns virtual clock, 0.1 ns input/output delay, 0.05 ns transition, 5 fF load and the same synthesis configurations for each submitted RTL. Simulation is supplementary to SAT, definedness, mapped checks and EQY. OpenROAD estimates apply to this flow and are distinct from measured silicon.

Prioritize the full reference screen, the primary comparison and its writer, feedback and agent controls, then repeated layouts of strict winners. Run remaining interventions, subset diagnostics and previous development workloads as capacity permits. Preserve method and source identities at every checkpoint. Publish deviations and technical fixes separately, with the affected runs identified.

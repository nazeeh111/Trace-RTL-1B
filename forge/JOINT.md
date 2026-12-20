# Learning to change two parts of a circuit together

[Local use](README.md) · [Training commands](joint.sh) · [Weights](weights) · [Machine-readable results](results/stage3) · [Previous experiments](RESULTS.md)

A replacement can change a pair of internal signals even if **neither change would work alone**. In a decoder, for example, an output may use the disjunction of two predicates. For one input, moving from `10` to `01` keeps that output high. Changing only the first predicate would drop the output. Reasoning about each predicate in isolation rules out some valid programs. Conversely, two individually valid changes may fail together.

## What was measured

The early Transformer solved **420 of 512** held-out two-output synthesis problems. In 97 solutions, at least one output could not have been replaced with its partner fixed. The wider frozen search solved 284. The extra completions did not yield the largest mapped savings. These are synthetic transfer diagnostics on two excluded families. We used aggregate results to guide development.

| Policy on identical requests | Solved | Lower nominal cost | Mapped wins / losses | Area saved after fallback |
|---|---:|---:|---:|---:|
| Original inverse policy, width 4 | 245 | 66 | 21 / 14 | 0.636% |
| Original inverse policy, width 12 | 284 | 79 | 28 / 19 | 0.751% |
| Learned projection residual, width 4 | 340 | 80 | 25 / 20 | 0.697% |
| Operand attention, width 4 | 420 | 94 | 32 / 24 | 0.651% |
| Same model, int8 | 420 | 91 | 33 / 23 | 0.697% |
| Suppress attention context | 73 | 32 | 13 / 2 | 0.337% |

[Programs](results/stage3/cuts/early-operand.json), [residuals](results/stage3/cuts/utility.json), [frozen search](results/stage3/cuts/utility-search.json), [joint remap](results/stage3/cuts/early-operand-area.json). The float model spent 16.43 CPU seconds in search, versus 26.64 for the projection residual and 32.99 for the larger search. Equal width need not imply equal states, cost or CPU time. A successful solution satisfies every row of the relation. An unsolved case retains the incumbent. The nominal charge is 10 per AND and 17 per XOR. Search permits seven instructions and at most the original instruction count. The cost table uses a single joint mapping experiment to avoid comparing different batch contexts.

For local cost, reconstruct each changed subgraph including the part observing the two signals. Require complete truth-table identity at the observed boundary. Combine disjoint copies of the subgraphs for mapping, verify the map with ABC, reconcile each cell to one subgraph and the total with Yosys, then check each retained endpoint in OpenSTA. Skip credit unless both original and result meet setup. Savings equal one minus retained total area divided by original total area across **all** requests. The 512 problems used 1,946 distinct subgraphs and 31.24 CPU seconds of tool measurements. Every timed comparison had nonnegative slack. Occasional ABC batching differences change local estimates. A cut-level win cannot authorize a full design rewrite.

## Does implementation feedback help?

A [search teacher](relation/coach.py) collected lower nominal cost programs on the fitting split. Of 2,015 such [measured alternatives](results/stage3/cuts/training-cost.json), 214 were smaller, 121 larger and 1,680 tied. We continued the same residual network with seeds 101, 404 and 607. On the 512 problems above, mean retained-area savings were 0.562% for source imitation, 0.851% for nominally cheaper programs and 0.866% for technology cost labels. The small last difference is insufficient evidence that mapping feedback beats nominal costs. This comparison uses supervised losses with regularization to the initial scores. There is no reinforcement learning.

A separate [1,024-problem remap](results/stage3/cuts/remap.json) on earlier roots gave 0.894% for the compact graph-conditioned projection model, 0.890% when trained without a graph context and 0.812% for double-width frozen search. The [joint network](results/stage3/cuts/joint.json) solved fewer cases than its individual-change control. [Single-output controls](results/stage3/cuts/single.json) are separate from these experiments. Two control and cost processes overlapped following a lost terminal session on the preliminary 512-problem run. The shared mapping completed with identical summaries. CPU times per invocation exclude duplicate work. The joint remap above was a fresh run.

## Processor development cases

These normalized circuits were used while developing the methods. They are **development results**, measured at typical Nangate45 with a 2 ns virtual clock before placement. The Yosys and OpenROAD acceptance path includes a second implementation, EQY, equivalence of the mapped logic and independent Icarus simulation. A fixed synthesis strategy is eligible only after its second implementation agrees and passes an additional SAT check. All slacks below are in ns. Area is in µm².

| RISC-V decoder, one candidate each | Area | Setup slack |
|---|---:|---:|
| Original under default ABC | 94.164 | 1.374 |
| Best of eight reference maps, twice | 84.056 | 1.470 |
| Random initial policy | 87.514 | 1.400 |
| Frozen predecessor | 82.194 | 1.483 |
| Compatibility heuristic | 81.396 | 1.460 |
| Fixed folding | **68.096** | 1.306 |
| Operand attention, float | 85.120 | 1.464 |
| Operand attention, int8 | 76.608 | 1.442 |
| Int8, suppress context | 83.524 | 1.428 |
| Int8, random patterns instead of counterexamples | 84.854 | 1.450 |
| Int8, allow only changes valid individually too | 73.682 | 1.486 |
| Int8, local reasoning only | 90.706 | 1.452 |

[All ten interventions and eight references](results/stage3/development/decodermatch.json). The int8 generator saved 18 AIG gates in the intervention step versus nine for folding, yet folding mapped better. Small score changes from quantization can produce a different program. The [int8 CLI](results/stage3/development/int8-scratch.json) spent 3.54 CPU seconds generating RTL and 14.68 in the two audits. The replay simulated 3,129 inputs. The [portable export](results/stage3/development/portable.json) gave the same bytes. The formal query checked defined outputs for every binary input. Replacing independent edits by a coupled search and replacing random patterns by SAT witnesses are distinct interventions. No single row justifies choosing a winning policy on a test circuit.

On [mor1kx_decode](results/stage3/development/devmatch.json), signed learned cost and iterative extraction reached 185.934 with +1.324 ns on the first attempt. Attempts two and three used 196.574 and 186.998. The independently written compiler reached 189.126. The first development run of Qwen2.5-Coder and Qwen3.5 reached 208.012 and 192.318 at best over three proposals, including one invalid Qwen2.5-Coder edit. These coding models used a bounded synthesis language. A coding agent wrote the fixed compiler. The live agent controls were the two local Qwen models. An additional [int8 assembly](results/stage3/development/int8-assembly.json) obtained 184.072 with +1.342 ns. Earlier diagnosis, subsequent quantization and extra synthesis references are outside the first three-proposal comparison.

[Assembly screens](results/stage3/development/assembly.json) are development probes with a cheaper check and no eligibility to release RTL. [Routed mor1kx](results/stage3/development/morroute.json) and [shifter](results/stage3/development/shiftroute.json) use the indicated earlier program hashes. Those results cannot be attributed to the new Transformer. Nothing here measures hardware.

## How the generator works

1. [Enumerate](relation/windows.py) a removable cone and a forward region observing two roots. For each boundary input assignment, test all four forced output codes at the roots. Save the set preserving every observed downstream signal. This relation may have non-Cartesian rows.
2. [Encode](relation/prior.py) signed gate proposals using observable frequencies of the two roots, their parity, correlations and whether dropping operands would merge rows with incompatible allowed sets. For each equivalence class the intersection must be nonempty. Checking only pairs can give the wrong answer.
3. [Attend](relation/operand.py) over both polarities of each live signal. Pool candidate edge embeddings at literals, attend across literals and score each action using both endpoint embeddings. There is no text tokenizer. The action vocabulary comprises four signed ANDs and XOR over unordered pairs. The scratch policy removes all 13 features that depend on the auxiliary frozen decoder. Permuting operand indices permutes action scores.
4. [Train](relation/train_operand.py) on verified witness programs by maximizing the combined probability of every available next instruction, allowing several valid topological orders. [Decode](relation/shrink.py) using a beam of live divisors. A terminal solver tests both outputs. The [offline continuation experiments](relation/teach.py) hold the initial checkpoint fixed and vary observations or action targets.
5. [Check](relation/observe.py) relaxed programs against all primary outputs with incremental SAT. A failed proposal supplies a primary input to all pending tasks. Accept no unknown result. Check the combined edits again since independently proved replacements can interfere. The final RTL still requires the complete external audit.
6. A second architecture [prices both polarities](phase/charge.py) of the gates with a learned cell cover and [assembles](phase/assemble.py) a new graph across SAT-aligned alternatives. Its [pairwise comparison model](phase/duel.py) shares weights in both directions. The [tests](phase/check_fields.py) check antisymmetry, cost conservation, permutation behavior and independence from the external decoder in scratch mode.

## Reproduce from source

Use the [toolchain and pinned library](README.md) first. Set `d` to a scratch directory with at least a few GB of space. The shell recipe expects Bash. Run only the stages needed. Reuse an output directory to resume identical settings. Stage `generate` prepares the SQLite databases. All learning inputs come from the repository's synthetic generator. The [data inventory](results/stage3/data) includes parent counts, fit, development and mixed-family folds, and generation CPU seconds. Roots are deduplicated and assigned before variant generation. After proof, graph duplicates are discarded. For joint cuts a second pass removes repeated relations under swaps and inversions of the two outputs with fixed leaf order. This is not a complete quotient over all input permutations. Third-party processors are used exclusively for evaluation.

```sh
bash forge/joint.sh "$d" generate
bash forge/joint.sh "$d" operand
bash forge/joint.sh "$d" wider
bash forge/joint.sh "$d" charge
bash forge/joint.sh "$d" supervised
bash forge/joint.sh "$d" teacher
bash forge/joint.sh "$d" transfer
bash forge/joint.sh "$d" early
```

The evaluation commands use the released weights. To compare a retrained model, substitute its validation-selected checkpoint in the corresponding command in [joint.sh](joint.sh). Exact byte reproduction can depend on CPU, math library and batch boundaries. Match the recommended environment, compare manifests, then compare decisions. Additional experiments use `refute` for partial observations and `rollout` for mapping feedback. The optional `adaptation` stage requires a [separate pretrained download](TRAINING.md). It updates low-rank weights and a conditional head. It is separate from scratch pretraining. Single-output variants use the earlier [mining recipe](TRAINING.md) with `--stop 38 --epochs 6 --teachers area first length rank` for tuning.

The [early scratch log](results/stage3/logs/operand560.txt) records random initialization, interruption after update three, checkpoint recovery and the first two epochs of a 12-epoch schedule. The early export corresponds to update 390, with 356,577 parameters, 24,493 training states, 290,770 literal tokens and 1,984,550 legal action scores per epoch. This interval consumed 113.49 CPU seconds, 333.84 elapsed seconds and a peak process RSS of 920,360 KiB. Cumulative throughput through validation was about 1,742 literal tokens/second. No GPU was used. The int8 file stores matrix bytes and scale factors, with other parameters retained at floating precision. [Portable parity test](results/stage3/logs/q8scratch.txt).

The [same architecture](relation/operand.py) has a 1,007,427,145-parameter configuration. `python3 forge/relation/train_operand.py "$d/bank.sqlite" "$d/large" --dense --plan` instantiates shapes without allocating their storage. At batch 128 the planning calculation requested 38.00 GB of memory and 42.31 GB of disk. Free host memory at the first check was 18.89 GB. This is a conservative estimate for the implemented AdamW trainer. Lower batches, sharding, optimizer choice and sequence length change it. Free disk did not imply sufficient compute. There is no dense billion-parameter checkpoint in this release. See [capacity measurements](../CAPACITY.md) for the separate original text-model budget.

To replay processor comparisons, use the [hash-pinned source reconstruction](../blocks/README.md) into `$d/blocks`. In archived development configurations the local names `scratch2`, `scratchzero` and `phase8` denote `operand-early`, `operand-early-initial` and `phase9`. The last file contains epoch **nine**. The recorded tensor hashes identify these snapshots. The executable plans store these local names to preserve the original experiment identifiers.

```sh
f=forge/results/stage3/development
mkdir -p "$d/aliases"
cp forge/weights/operand-early.safetensors "$d/aliases/scratch2.safetensors"
cp forge/weights/operand-early-initial.safetensors "$d/aliases/scratchzero.safetensors"
cp forge/weights/phase9.safetensors "$d/aliases/phase8.safetensors"
python3 forge/evaluation/match.py "$d/blocks/designs" "$f/manifest.json" "$d/intervene" \
  --nangate45-2ns --development "$f/ablation.json" --extra "$d/aliases" --only rv --store-rtl
python3 forge/evaluation/match.py "$d/blocks/designs" "$f/manifest.json" "$d/compare" \
  --nangate45-2ns --development "$f/controls.json" --extra "$d/aliases" --only mor \
  --arms neural compiler --store-rtl
```

Add the two [comparison models](TRAINING.md) with `--compact "$d/compact"` and include `q25 q35` in the arm list to run their current feedback loop. The first archived development run used generic failure feedback and five references. The revised implementation gives the model a concrete failing motif assignment and includes three additional ABC recipes. In the [revised comparison](results/stage3/development/devmatch2.json) Qwen2.5-Coder repeated the refuted motif despite the feedback. Qwen3.5 again reached 192.318. The best eligible reference was 189.126. Turn count, maximum cumulative proposal CPU, proof checks and library are shared by the proposal methods. The optimizer must retain the original if a constraint or verification check is missing.

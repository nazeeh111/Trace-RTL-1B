# Can one failed input teach a reusable circuit edit?

A programming bit can redirect a gate input, an output, or every use of a wire. We want a new operation when the bit is on and every old operation unchanged when it is off. [The generator](intervention.py) simulates flipping the old signal once. It exposes how the two outputs respond to that flip. Given this information, can a learner find which wire to connect without seeing the result of each proposed edit?

The [student](edge_net.py) reads eight bits per assignment. They encode the current result and next state, their two Boolean differences, the old and proposed signals, and the desired result and next state. A shared network with two 48-unit SiLU layers has 2,833 parameters. For each candidate we sum local log probabilities over the eight input assignments and maximize over the possible control words and state orientations. An independent interpreter executes the selected edits. These compact experimental models are separate from the billion-parameter optimizer.

## What would count as evidence?

The [locked plan](results/audit.json) fixes the 24 quantized models, the dataset, first-choice accuracy and additional top-three, top-eight and reciprocal-rank measurements. Its canonical JSON SHA-256 is `47042169cb47f675247051fbeacf8de4a6c488068cb727123c42f3163ca292cc` before the trailing newline. The lock was made locally before running the evaluation. This is an exploratory study of **repairable** queries. It cannot measure the rate of finding a solution on arbitrary requests.

We derive the cells from [generated training programs](../foundry/README.md). The [splitter](patch_data.py) assigns parent topologies and target function families independently before retaining edits. It erases wire phases and operand names for the topology test. Target families include operand swaps, input phases, result phase and state recoding. We exclude known operation families. Among 810 parents and 264,713 candidate edits, 994,996 of 2,143,597 edit and target pairs survived the split.

| Partition | Parents | Topologies | Function families | Repairable requests |
|---|---:|---:|---:|---:|
| Train | 611 | 252 | 302 | 178,041 |
| Development | 111 | 35 | 92 | 11,904 |
| Reserved | 88 | 33 | 102 | 11,590 |

Each of three seeds receives 800 updates. The program loss rewards probability mass on all correct edits. The witness variant also rewards valid control assignments. The formal variant adds one concrete failing assignment per failed witness and positive rows from successful witnesses. Other variants hide the differences, hide the targets, replace the network with a nine-parameter linear model, shuffle the auxiliary inputs, or reverse the auxiliary labels. The 192 requests in each training log are development data. The [held-out audit](edge_audit.py) checks all 11,590 reserved requests.

The strongest control here is exact. For each observed bit, XOR its current value with the AND of its Boolean difference and the change in source value. Compare both resulting bits with their targets. [The independent check](local_law.py) enumerates all 256 local inputs, including unreachable combinations. Getting all of these right would recover a known rule. A proof on this relation alone gives no evidence of smaller layouts, processor transfer or superiority to the rule.

## Reproduce from the repository root

Use the [training environment](../outcomes/README.md#reproduce). The [models](results/models) contain deterministic initial weights, FP32 and INT8 final weights, training records and development choices. The [logs](results/log) cover generation, training and the lock. The data and edits here are project-generated under the repository license.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
make -C studies/stitch
make -C studies/duplex
d=studies/semantic
t=$(mktemp -d)
python3 "$d/release_check.py"
cp "$d/results/audit.json" "$t/"
python3 "$d/edge_audit.py" "$d/results/edits.npz" "$d/results/models" "$t"
```

To rebuild the corpus and retrain, continue in the same shell. The training command resumes an interrupted run in place. Use a fresh output directory for each independent replay.

```sh
python3 "$d/domains.py" studies/foundry/results/foundry/curr91.npz \
  studies/microcode/banks52.json.gz "$t/domains.npz"
python3 "$d/patch_data.py" "$t/domains.npz" "$t/edits.npz"
cmp "$t/domains.npz" "$d/results/domains.npz"
cmp "$t/edits.npz" "$d/results/edits.npz"
python3 "$d/edge_train.py" "$t/edits.npz" "$t/models" \
  --seeds 11939 20393 34061 --steps 800 --n 192
python3 "$d/edge_audit.py" "$t/edits.npz" "$t/models" "$t/retrained" --lock
cmp "$t/retrained/audit.json" "$d/results/audit.json"
```

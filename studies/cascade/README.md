# Can a circuit improve only after two costly edits?

Yes for one selected synthetic program and these two particular edits. We reproduced that effect after routing. A second example demonstrates how the same conclusion can disappear when the implementation flow changes. The evidence for learning which edits to make is much weaker.

## Four implementations per parent

[Generate](fabric.py) an acyclic Boolean function and partition its truth relation into a shared graph of alternative implementations. [The code generator](codes.py) can realize a cut with a collection of overlapping implicants or a change of basis over $\mathbb F_2$. One predicate may serve multiple consumers. [The accounting code](recourse.cpp) charges each reached predicate once. The training, selection and transfer generator families are disjoint. The [manifest](results/parents.json.gz) has 1,511 training parents, 138 selection parents and 42 transfer parents, with functional deduplication before generating implementation alternatives. All published results in this directory use training or selection parents.

Take two distinct edits $A$ and $B$ in a locally improved program. The four complete graphs have areas $y,a,b,c$ in the order neither, $A$, $B$, both. Record the interaction $c-a-b+y$. A strict result here requires $a>y$, $b>y$ and $c<y$. It rules out both monotone orders for this pair. Another path through the search space might still be monotone.

| Parent and flow | Neither | A | B | Both |
|---|---:|---:|---:|---:|
| Training 153, AIG through ABC | 54.264 | 56.392 | 55.328 | 53.732 |
| Training 153, RTL through Yosys and ABC | 54.264 | 56.392 | 55.328 | 53.732 |
| Training 153, OpenROAD after routing | 68.628 | 70.756 | 69.692 | 68.096 |
| Selection 99, AIG through ABC | 40.964 | 41.230 | 41.230 | 40.432 |
| Selection 99, RTL through Yosys and ABC | 42.826 | 41.496 | 40.432 | 40.698 |
| Selection 99, OpenROAD after routing | 60.382 | 59.052 | 57.988 | 58.254 |

All areas are µm² in the Nangate45 research platform. Each row compares the same four programs. We selected these cases after examining the fast mapping results. [Classical enumeration](future.py) discovered the interventions. No neural policy gets credit for them.

* [Training receipt](results/train.json) records a routed interaction of −3.724 µm². Worst max-delay slack goes from +1.122534 ns to +1.191836 ns under the fixed 2 ns constraint. Wire length falls from 395 to 385 µm and vias from 379 to 349. The best routed original among eight mapping recipes is 81.662 µm². Most of the gap from the original arises before the two edits.
* [Selection receipt](results/selection.json) shows both singletons improve the routed design. Edit B alone beats the pair and the best routed original is smaller still at 53.466 µm². A deployment comparing to this portfolio must retain the original.

The [source check](witness.py) uses a full-port SAT miter, EQY, defined-output checks and 4,096 simulation vectors per implementation. EQY hides internal temporary names so two independently numbered internal signals cannot become matching points just because their names coincide. All visible outputs remain obligations. ABC checks the mapped and routed circuits. [Two clean layout passes](routes.py) must agree, including DEF, SPEF and netlist hashes, and pass the geometry, electrical and slack checks. We also routed [each original recipe twice](other_maps.py). These are extracted implementation estimates. We have no fabricated hardware measurements.

## How often does this happen?

The [selection scan](results/rise.json) kept 137 of 138 parents with a rising pair under the bounded structural proposal rule. Eight showed an initially worse measured implementation followed by a gain. Five of those could avoid the increase by using the other edit alone. Only one satisfied the strict test after direct ABC remapping, the selection case above. A [control scan](results/flat.json) found zero strict cases among 125 pairs without an initial estimated increase. Those scans shared 1,268 measured graph labels and took 196.15 CPU seconds to map.

## Does training help?

[Predict a cost](potential.py) for each alternative and its interactions with other reached nodes. Fit on the first 384 training parents, with usable labels for 381. The model sees 2,803 program measurements in 621 groups. For comparison, [a direct policy](negotiation.py) trained on 256 parents is further supervised on paired outcomes. Immediate rewards use $y-a$ and $y-b$. The future target for the first action is $\min(y,b)-\min(a,c)$, with the symmetric expression for the second. The [ablation](returns.py) uses the same starting weights, examples and optimizer schedule. No policy gradient is used.

The [comparison](results/study.json) includes 39 methods and 5,382 proposals across all 138 selection parents. The model proposes one final circuit after its internal search. The maximum for bounded search is 4,096 internal evaluations, with detailed usage in the [archive](results/programs.json.gz). Recover the original for a larger, late or invalid result. The score is the mean over parents of the nonnegative area reduction against the generated source after **direct ABC mapping**. The raw column includes losses. Times in the last column cover proposals. CPU use differs despite the common submission limit. These diagnostic comparisons do not have the portfolio or routed acceptance guarantees of the local optimizer.

| Policy | Mean with fallback | Raw mean | Proposal CPU s |
|---|---:|---:|---:|
| Single-edit local search | 3.3241% | −1.2610% | 13.59 |
| Integer program for the structural objective | 3.4317% | −0.9349% | 149.25 |
| Fixed prices with joint moves | 3.6228% | −0.7262% | 13.73 |
| Untrained prices with joint moves | 3.9216% | 0.8789% | 14.40 |
| Structural training with joint moves | 3.8764% | 0.5516% | 14.39 |
| Mapped-cost training with joint moves | 3.5127% | −2.6704% | 14.72 |
| Mapped-cost training, INT8 | 3.3942% | −2.8313% | 15.11 |
| Direct policy before feedback | 3.6694% | −0.9314% | 15.65 |
| Direct policy with future targets | 3.7582% | −0.5920% | 15.87 |
| Direct policy with shuffled measurements | 3.5955% | −0.8353% | 15.59 |

The cost network loses to its untrained control on every selection family. Its sign accuracy on paired responses drops from 60.43% to 52.76%. Future supervision of the direct generator gains 0.089 percentage points against the unchanged generator, with a family sign-flip probability of 0.75. Three selection families, model selection and the gaps to simple controls prevent a credible transfer claim. We measured 1,805 distinct mapped implementations across parents in 288.29 CPU seconds. The 24 [training and control checkpoints](weights) include random initialization, direct generation and learned costs. The latter two have 24,664 and 12,674 parameters respectively. See the individual `scores.json` files for memory, CPU and wall costs. No GPU was used.

## Replay

Run from a checkout with the [toolchain](../../forge/README.md) and [training environment](../../forge/TRAINING.md). Also install `highspy==1.11.0` for the integer baseline. The environment variable `LIB` points at the exact Nangate45 liberty and `PLATFORM` at the associated routing directory. Each run below uses a fresh location. The first block verifies the receipts, restores the models, rebuilds the 522 records used for training and validation and checks the 5,382 proposed implementations against their digests. It does not run an external layout.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=studies/cascade
w=$(mktemp -d)
make -C "$d" check
python3 "$d/fabric.py" "$w/parents.gz"
python3 "$d/receipts.py" --weights
python3 "$d/bundle.py" "$w/snapshot" --graphs
cmp "$d/results/parents.json.gz" "$w/parents.gz"
```

For fresh layout evidence, run both examples without any saved map or route inputs. This includes the negative example. Each command fails on missing evidence. The witnesses contain program edit coordinates, equivalence results, the two routed records at every vertex and their measurements.

```sh
python3 "$d/witness.py" "$w/parents.gz" "$PLATFORM" "$w/w1" --part train --index 153
python3 "$d/witness.py" "$w/parents.gz" "$PLATFORM" "$w/w2" --part selection --index 99
python3 "$d/other_maps.py" "$w/parents.gz" "$w/w1/witness.json" "$PLATFORM" "$w/reference1"
python3 "$d/other_maps.py" "$w/parents.gz" "$w/w2/witness.json" "$PLATFORM" "$w/reference2"
```

For training, reconstruct the candidate graphs first. To use the published measurements set `y="$w/snapshot/labels.sqlite"` and omit the two invocations of `interventions.py`. Those invocations otherwise regenerate the data and run equivalence and timing checks. Retain the same output paths to resume interrupted training or measurement. Local tensor checkpoints for resuming optimization are excluded from the public package. The released weights are in safetensors.

```sh
b="$w/parents.gz"
z="$w/states.sqlite"
y="$w/labels.sqlite"
f="$w/features.sqlite"
python3 "$d/encode.py" "$b" "$z" --parts selection train
python3 "$d/interventions.py" "$b" "$z" "$y" --parts selection --limit 138
python3 "$d/interventions.py" "$b" "$z" "$y" --parts train --limit 384
python3 "$d/squares.py" "$b" "$y" --part selection --limit 138 --complete --out "$w/rise.json"
python3 "$d/squares.py" "$b" "$y" --part selection --limit 138 --complete --label flat --out "$w/flat.json"
python3 "$d/channels.py" "$b" "$z" "$f"
python3 "$d/train.py" "$b" "$z" "$w/joint" --limit 256 --epochs 12 --loss joint
python3 "$d/consequences.py" "$b" "$z" "$f" "$y" "$w/mapped" --limit 384 --loss full
python3 "$d/consequences.py" "$b" "$z" "$f" "$y" "$w/independent" --limit 384 --independent
python3 "$d/consequences.py" "$b" "$z" "$f" "$y" "$w/proxy" --limit 384 --loss proxy
for method in supervised future now proxy average shuffled
do
    python3 "$d/returns.py" "$b" "$z" "$y" "$w/joint/best.safetensors" "$w/tune-$method" --mode "$method"
done
```

For a fresh comparison using the released weights, run the following. To use freshly trained parameters instead, substitute `m="$w"`. The integer optimizer has a wall-time bound and can terminate at different incumbents. Report status and realized costs when comparing runs.

```sh
m="$d/weights"
python3 "$d/tournament.py" "$w/parents.gz" "$w/new.sqlite" \
  --model mapped="$m/mapped/last.safetensors" cold="$m/mapped/initial.safetensors" \
  proxy="$m/proxy/last.safetensors" q8="$m/mapped/int8.safetensors" \
  path="$m/joint/best.safetensors" future="$m/tune-future/last.safetensors" \
  shuffled="$m/tune-shuffled/last.safetensors" \
  --strategies tree reprice greedy repeated pair joint \
  --baselines dp discounted shortest local lookahead mip
python3 "$d/panel.py" "$w/parents.gz" "$w/new.sqlite" --out "$w/scores.json" \
  --compare mapped.joint,cold.joint mapped.joint,fixed.joint mapped.joint,proxy.joint \
  future,path future,shuffled mapped.joint,mip
```


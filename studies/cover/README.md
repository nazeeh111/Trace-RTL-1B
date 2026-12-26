# Neural generation of standard-cell programs

These small networks write an implementation for every signal in parallel. Each instruction identifies a cell, its polarity and its inputs. A separate traversal charges only logic reachable from the outputs, including at most one shared inverter per missing polarity. This is a development study of an additional optimization stage. For the one-billion-parameter conditional model see [the sparse Transformer](../../forge/SPARSE.md).

## Run locally

Use the [pinned toolchain](../../forge/README.md#run-the-optimizer), including the documented Nangate45 library in `LIB`. Only use trusted, defined, combinational input in the supported continuous-assignment subset. Supply a fresh output directory each time. `--nangate45-2ns` explicitly requests this experiment's virtual clock, I/O loading and delay model. Omit it if that contract does not apply. Then the optimizer keeps the original. There is no sequential rewrite, automatic SDC conversion, reset relaxation, input tying or assumption inference.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m pip install highspy==1.11.0
make -C studies all
python3 studies/cover/artifacts.py
work=$(mktemp -d)
PYTHONPATH=forge python3 -c 'from synthetic import Task; print(Task(2).render(0),end="")' > "$work/spec.v"
python3 studies/cover/deploy.py "$work/spec.v" top "$work/run" --nangate45-2ns --policy cleanup
python3 studies/cover/deploy.py "$work/spec.v" top "$work/recheck" --nangate45-2ns --replay "$work/run"
cmp "$work/run/result.v" "$work/recheck/result.v"
make -C studies check
```

The default checkpoint is [a 32,552-parameter graph network with INT8 linear layers](weights/price643-int8.safetensors). For a Python client, put `studies/cover` first on the import path in a fresh process and call `deploy.optimize(source_bytes, top, fresh_directory, contract=deploy.CONTRACT, policy="cleanup")`. It returns RTL bytes and the report. Both commands store `result.v`, `report.json`, synthesis references and evidence when available. Read the acceptance flag, reason, result hash and comparator in both reports. File equality alone can also indicate two fallbacks.

* The quick example uses default ABC as reference. For deployment comparisons pass `--best-of-eight` to require a complete portfolio and improve on the best timing-feasible area. Apply the same flag to its replay. `--paired` makes three independent mappings available to the generator. Replay takes the prior bytes and uses no network.
* By default area and slack are mapped estimates. Pass `--route PATH` to both runs with the pinned OpenROAD platform from the [physical flow](../../forge/README.md). This additionally requires repeated, successful physical improvement. Even detailed routing in this research platform does not establish silicon performance.
* The checker rebuilds both designs twice. The final pass requires simulation, Yosys SAT, EQY, defined outputs, cell equivalence, the same interface, positive area reduction and nonnegative slack. A failed proposal, missing measurement or disagreement retains the input. The external replay recomputes the proofs and measurements in a fresh directory. A matching digest cannot establish equivalence.
* The [synthetic example](results/delivery/deploy12a.json) gives 81.928 to 81.396 µm² with +1.279 ns mapped slack. Its [independent replay](results/delivery/deploy12a-replay.json) returned identical bytes. A [separate cell-retention experiment](results/delivery/retain12.json) saved 1.46% before routing but used 143.374 versus 134.330 µm² after sizing and routing. It received zero physical credit.

## What the model contributes

[Signed cuts](actions.py) offer alternative implementations of both phases of a Boolean function. [Exact repricing](reprice.cpp) computes the change to the reachable graph under each local edit. [Message passing](generative.py) lets consumers and candidate producers exchange demand across shared signals. The network emits a joint program, with optional deterministic local improvement or search. [Multi-map training](multiple.py) combines verified equivalent signals from several mappings. [New decompositions](invent.py) can add a previously absent intermediate. The additional interfaces for experimental proposals in [discover.py](../discover.py) and [supply.py](supply.py) require a proved equality at any reused boundary.

The following values come from the 119 synthetic validation graphs in the blend family. They sum internal cell charges in units of 0.266 µm². Each CPU-limited run charges inference inside 4 ms plus 12 µs per legal choice. Completed steps vary with host load. Each row compares a fresh control measured in the same evaluation. The seed controls learning. The graph sample repeats across rows.

| Seed | Area flow | Learned | Without exact price | Wins / losses vs flow | Pooled reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| [643](results/evaluation/compare643.json.gz) | 196426 | 196167 | 195924 | 85 / 28 | 0.132% |
| [379](results/evaluation/compare379.json.gz) | 196455 | 195669 | 195741 | 92 / 20 | 0.400% |
| [71](results/evaluation/compare71.json.gz) | 196483 | 196079 | 196463 | 83 / 30 | 0.206% |

Removing price information helps in one seed. On 94 tuning graphs with three input mappings and [16 trials](results/evaluation/multifit14.json.gz), the plain learned proposal using seed 379 wins 22 and loses 6 against its analytic control. Its mean reduction is 0.530%. Under the [equal CPU cap](results/evaluation/multicpu14.json.gz) this changes to 18 wins, 34 losses and **−0.333%**. The neural pass reduces the number of completed trials. We report all graphs in each comparison and keep first emissions separate from search. These experiments do not establish a CPU-design advantage. Neither synthetic price nor a selected example is evidence of a routed win across a benchmark.

## Reconstruct and train

The original synthetic generator hashes roots and assigns groups before variants. The [manifest](results/lineage.json.gz) fixes the 1,178 original parents, their split decisions and up to three verified peer graphs per parent. Reconstruction checks those hashes and discards additional successful retries. A second structural screen and eligibility checks leave 765 training-family graphs, 119 validation graphs and 120 transfer graphs. Within the training families 671 fit and 94 tune the primary model. The transfer family does not enter model selection.

```sh
python3 forge/collect.py "$work/raw.sqlite" --start 0 --stop 1200 --variants 6 --workers 2
c=studies/cover
python3 "$c/lineage.py" "$work/raw.sqlite" "$c/results/lineage.json.gz" --output "$work/registered.sqlite"
python3 "$c/lessons.py" "$work/registered.sqlite" "$work/lessons.sqlite"
python3 "$c/multiple.py" "$work/registered.sqlite" "$work/lessons.sqlite" "$work/combined.sqlite"
make -C studies check-training LESSONS="$work/lessons.sqlite"
for seed in 643 379 71
do
  for pair in price-graph uncost-no-cost cheap-independent
  do
    python3 "$c/fit.py" "$work/lessons.sqlite" "$work/${pair%%-*}$seed" --model "${pair#*-}" --seed "$seed"
  done
  python3 "$c/compare.py" "$work/lessons.sqlite" "$work/compare$seed" --split validation \
    --model "init-price$seed=$work/price$seed/initial.safetensors" \
    --model "price$seed=$work/price$seed/best.safetensors" \
    --model "uncost$seed=$work/uncost$seed/best.safetensors" \
    --model "cheap$seed=$work/cheap$seed/best.safetensors" \
    --budget flow "price$seed" "uncost$seed" "cheap$seed"
done
python3 "$c/portable.py" "$work/price643/best.safetensors" "$work/price643-int8.safetensors"
python3 "$c/paths.py" "$work/lessons.sqlite" "$work/path643"
python3 "$c/regret.py" "$work/lessons.sqlite" "$work/reg643"
python3 "$c/contest.py" "$work/combined.sqlite" "$work/replay" --model "price379=$work/price379/best.safetensors"
```

The [training records](results/training) contain schedules, source digests, initial, validation-selected and final hashes, costs and per-epoch measurements. Rerun a trainer with identical arguments in its own directory to resume a trusted local checkpoint. The [recovery test](results/training/initial.json) used `--stop 240 --width 24 --steps 2 --epochs 6 --pause 2` and resumed without `--pause`. Only safe tensor files are published. Verify the archive with `(cd studies/cover && sha256sum -c CHECKSUMS)`. Record exact package versions and solver timeouts when comparing results.

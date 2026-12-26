# Learning which wires to keep

A two-output program chooses both the next gate and which operands it will need later. This experiment asks how much that second prediction matters and whether charging for cell phase can justify longer programs.

## What improved

In 3,072 generated development problems the priced writer produced a valid program every time with a four-path beam and a ten-instruction limit. A replay checks all required truth-table rows for each completed program, including any gates that were pruned. The decoder charged for those gates during generation. The [complete traces and models](results/retention) include 14 policies × three budgets. This split has 118 parent groups and was used in development.

| Decoder | One path, limit ten, solved | Beam four, solved | Charge saved with fallback | Signed charge saved | Beam proposal CPU s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed contraction score | 2,742 | 2,918 | 5,189 | 2,506 | 14.60 |
| Witness imitation | 2,804 | 2,953 | 5,764 | 4,076 | 14.30 |
| Gate prediction with retention disabled | 2,898 | 3,046 | 6,364 | 5,511 | 16.30 |
| Same checkpoint with retention | 3,019 | 3,070 | 6,798 | 6,519 | 17.30 |
| Length-first teacher | 3,017 | 3,069 | 7,362 | 7,093 | 17.40 |
| Charge-first teacher | 3,049 | 3,072 | 7,437 | 7,203 | 17.62 |

Times are rounded. The original programs cost 60,963 units. One unit represents 0.266 µm² in a restricted library model with no wire, loading or timing costs. For states with no completed layer the teacher keeps its prior witness. A failed decoding attempt contributes zero. The fallback column also zeros regressions. The signed column counts them. The charge-first beam returned 141 more expensive programs and 1,769 cheaper ones. [Full counts, timings and intervals](results/retention/programs28.json)

At this beam budget, activating the last-use head raised fallback savings by 0.712 percentage points with a paired 95% bootstrap interval of [0.507, 0.929]. Switching from the length-first to the charge-first teacher raised them by 0.123 [0.040, 0.209] points. The larger 2.744 [2.334, 3.150] point difference from witness imitation also changes the architecture and supervision. These descriptive intervals resample whole parent groups 10,000 times. They omit selection uncertainty, variation across training seeds and multiple comparisons. Budgets match beam width and maximum length. Wall time and process time differ.

## Mechanism and bounds

The [network](retirement.py) aggregates messages over candidate gates for each pair, pairs sharing a wire, and the full live set. It scores the next instruction and four ways to retain its two inputs. The [labeler](cost_frontier.py) runs [bounded enumeration](dominance.cpp) with shared input inversions, prunes by lower bounds, and collects tied first actions over completed layers. Learned choices can be wrong. Exact intersection of output constraints and terminal truth-table replay remain mandatory.

In a separate [expanded fit audit](results/retention/master28.json), 37,584 deduplicated states gave 33,364 solutions and 32,142 certified results through length seven. Of these, 536 had a cheaper longer program. Exhausting a search cap can leave an uncertified witness. This run used 435.98 CPU seconds. The table above used the [smaller teacher](results/retention/dominant26b.json). The certificate applies only within the specified grammar, bounds and pricing convention.

## Does it survive remapping?

Transfer was weak on [1,142 previously opened CPU windows](results/retention/regionall28.json) across 22 blocks in eight repositories. With a seven-instruction limit the charge-trained beam solved 1,098. After separate remapping it saved area on 70 and regressed on 77. The aggregate saving was 0.672% with fallback and 0.039% signed. The action-only reference reached 0.807% with fallback. A larger search recipe reached 0.892%. Tests include multiple development rounds on these windows. This is exploratory evidence. Local area changes cannot certify whole-design gains.

A [separate ranking test](results/retention/rankall28.json) on 3,011 generated validation windows found 219 with any useful candidate. An oracle restricted to the pool could save only 623 of 72,239 units. That ceiling motivates changing what the model can construct.

## Replay

Use the [pinned environment](../../forge/README.md) and `LIB` at the repository root. The audit checks stored observations and accounting. Remapping requires rebuilding source circuits. No CPU source or gate-level netlists are included.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
make -C studies all
r=studies/expert
weights="$r/results/retention"
python3 "$r/live.py"
python3 "$r/dominance.py"
python3 "$r/program_audit.py" "$weights/programs28.json.gz" "$weights/programs28.json"
python3 "$r/regions.py" "$weights/regionall28.json.gz" --test \
  --reference frontier/action-beam4 --filter comparison/
python3 "$r/rank_report.py" "$weights/rankall28.json.gz"
```

To regenerate the 14-arm program trials, use a fresh `work` directory and the [same source recipe](DEPTH.md#reproduce). Use `weights` as above, or set it to the fresh training directory below.

```sh
bash forge/extension.sh "$work" generate
src="$work/train/relation1200.sqlite"
d="$work/retention"
mkdir -p "$d"
python3 studies/expert/trajectories.py "$src" "$d/decoded" proposal=joint@"$weights/joint25/best.safetensors" disabled=gate@"$weights/joint25/best.safetensors" compressed=joint@"$weights/joint25/int8.safetensors" action=gate@"$weights/action25/best.safetensors" init=joint@"$weights/joint25/initial.safetensors" \
  --count 3072
python3 studies/expert/trajectories.py "$src" "$d/decoded" formula=contract lex=ordered price=cofactor@"$weights/co12k32/best.safetensors" imitation=cofactor@"$weights/co12kwit/best.safetensors" \
  --count 3072
python3 studies/expert/trajectories.py "$src" "$d/decoded" wide=joint@"$weights/joint25full/best.safetensors" local=joint@"$weights/local25/best.safetensors" short=joint@"$weights/targetshort26b/best.safetensors" cells=joint@"$weights/targetcost26b/best.safetensors" hybrid=cofactor@"$weights/co12k32/best.safetensors"+joint@"$weights/joint25/best.safetensors"+0.5 \
  --count 3072
python3 "$r/program_audit.py" "$d/traces.json.gz" "$d/summary.json" --build "$d/decoded"
```

### Training

The raw source is the same for all arms. Allow the solver to finish before fitting on its results. Resume the same commands to recover interrupted ledger generation. The new models use random initialization. Training needs no external model or GPU.

```sh
python3 "$r/exhaust.py" "$src" "$d/lifetime.sqlite"
python3 "$r/survival.py" "$src" "$d/lifetime.sqlite" "$d/survival.sqlite"
python3 "$r/cost_frontier.py" "$d/survival.sqlite" "$d/teacher.sqlite"
python3 "$r/cost_frontier.py" "$d/survival.sqlite" "$d/master.sqlite" \
  --limit 61976 --depth 7 --budget 1500000 --extra 1200000
python3 "$r/colearn.py" "$src" "$d/lifetime.sqlite" "$d/co12k32" --limit 11520 --epochs 12 --width 32 --label cells
python3 "$r/colearn.py" "$src" "$d/lifetime.sqlite" "$d/co12kwit" --limit 11520 --epochs 12 --width 32 --label witness
python3 "$r/follow.py" "$d/survival.sqlite" "$d/joint25" --limit 11520 --epochs 10
python3 "$r/follow.py" "$d/survival.sqlite" "$d/local25" --limit 11520 --epochs 10 --mode local
python3 "$r/follow.py" "$d/survival.sqlite" "$d/action25" --limit 11520 --epochs 10 --retirement 0
python3 "$r/follow.py" "$d/survival.sqlite" "$d/joint25full" --limit 30720 --epochs 12 --width 48
for teacher in cost short witness complete; do
  python3 "$r/learn_cost.py" "$d/survival.sqlite" "$d/teacher.sqlite" \
    "$d/target${teacher}26b" --teacher "$teacher"
done
```

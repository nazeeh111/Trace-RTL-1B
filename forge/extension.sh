#!/usr/bin/env bash
# Run at the Git root. Keep scratch outside the checkout.
set -euo pipefail
p=$(realpath -m "$1")
mkdir -p "$p/train" "$p/ckpt"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$2" in
  generate)
bash forge/joint.sh "$p/train" generate
python3 forge/collect.py "$p/train/labels.sqlite" --stop 1200 --variants 6 --workers 2
t="$p/train";python3 - "$t" <<'PY'
from pathlib import Path
import sqlite3,sys
p=Path(sys.argv[1])
for n in ['charge','relation','bank']:
 new=p/(n+'1200.sqlite')
 if new.exists():continue
 a=sqlite3.connect(f'file:{p}/{n}.sqlite?mode=ro',uri=True)
 b=sqlite3.connect(str(new)+'.initial')
 a.backup(b)
 if b.execute('pragma quick_check').fetchone()!=('ok',):raise ArithmeticError()
 a.close();b.close()
 Path(str(new)+'.initial').replace(new)
PY
python3 forge/credit/ledger.py "$t/labels.sqlite" "$t/charge1200.sqlite" --stop 1200
python3 forge/relation/corpus.py "$t/charge1200.sqlite" "$t/relation1200.sqlite" --stop 1200
python3 forge/relation/bank.py "$t/relation1200.sqlite" forge/weights/paired-f17.safetensors "$t/bank1200.sqlite" --stop 1198
  ;;
  standalone)
bash forge/joint.sh "$p/train" operand
bash forge/joint.sh "$p/train" wider
  ;;
  scale)
python3 forge/relation/continuation.py "$p/train/relation1200.sqlite" "$p/train/bank1200.sqlite" forge/weights/operand-early.safetensors "$p/ckpt/comp1190" --sweep early forge/weights/operand-early.safetensors --sweep final "$p/train/operand/scratch-327/best.safetensors" --count 256
c=(python3 forge/relation/continuation.py "$p/train/relation1200.sqlite" "$p/train/bank1200.sqlite" forge/weights/operand-early.safetensors "$p/ckpt/comp1190" --modes coverage marginal)
"${c[@]}" --modes coverage --until 25
"${c[@]}"
m="$p/ckpt"
w0=forge/weights
D="$w0/paired-f17.safetensors"
source="$p/train/relation1200.sqlite"
b=(--start 600 --stop 1190 --count 1536)
opt=()
for n in scratch edge prior;do opt+=(--arm "$n" "$p/train/operand/$n-327/best.safetensors" operand);done
opt+=(--arm early "$w0/operand-early.safetensors" operand --arm mask "$w0/operand-early.safetensors" operand-disabled --arm int8 "$w0/operand-early.safetensors" operand-int8)
opt+=(--arm large "$p/train/wider/scratch-327/best.safetensors" operand)
python3 forge/relation/profiled.py "$source" "$D" "$p/fullscale" "${b[@]}" "${opt[@]}"
python3 forge/relation/trial.py "$source" "$p/fullfixed" "${b[@]}" --arm original c1+base:"$D" 4 joint --arm triple c1+base:"$D" 12 joint --arm contract c1+contract 4 joint --arm fold c1+fold 4 joint
m="$p/ckpt/comp1190"
D=forge/weights/paired-f17.safetensors
source="$p/train/relation1200.sqlite"
b=(--start 600 --stop 1190 --count 1536)
opt=()
for n in marginal coverage;do opt+=(--arm "$n" "$m/$n-222/best.safetensors" operand --arm "$n-final" "$m/$n-222/final.safetensors" operand);done
python3 forge/relation/profiled.py "$source" "$D" "$p/fullcomp" "${b[@]}" "${opt[@]}"
python3 forge/relation/measured.py "$source" "$p/train/charge1200.sqlite" "$p/fullmap" "$p/fullscale" "$p/fullfixed" "$p/fullcomp"
  ;;
  context)
bash forge/joint.sh "$p/train" supervised
D=forge/weights/paired-f17.safetensors
arms=(--arm old "$p/train/plain/local-911/best.safetensors" normal)
for i in 911 173 229;do
 for m in local off;do arms+=(--arm "$m-$i" "$p/train/scaled/$m-$i/best.safetensors" normal);done
done
arms+=(--arm shuffle "$p/train/scaled/local-911/best.safetensors" shuffle --arm disabled "$p/train/scaled/local-911/best.safetensors" off)
python3 forge/relation/profiled.py "$p/train/relation.sqlite" "$D" "$p/transfer560" --count 1024 --start 400 --stop 590 "${arms[@]}"
python3 forge/relation/trial.py "$p/train/relation.sqlite" "$p/transfercontrol" --count 1024 --start 400 --stop 590 --arm original c1+base:"$D" 4 joint --arm triple c1+base:"$D" 12 joint --arm contract c1+contract 4 joint
python3 forge/relation/measured.py "$p/train/relation.sqlite" "$p/train/charge.sqlite" "$p/transmeasure" "$p/transfer560" "$p/transfercontrol"
  ;;
  feedback)
python3 forge/relation/refute.py "$p/train/relation.sqlite" forge/weights/operand-early.safetensors "$p/refute"
c=(python3 forge/relation/teach.py refute "$p/train/relation.sqlite" "$p/refute" forge/weights/operand-early.safetensors "$p/ckpt/instruct-refute")
"${c[@]}" --seeds 101
"${c[@]}" --seeds 404 607
program=(python3 forge/relation/panel.py "$p/train/relation.sqlite" "$p/panelctl" --count 512)
base=forge/weights/paired-f17.safetensors
init=forge/weights/operand-early.safetensors
"${program[@]}" early "$init"
"${program[@]}" frozen "c1+base:$base" --mode fixed
"${program[@]}" contract c1+contract --mode fixed
"${program[@]}" fold c1+fold --mode fixed
"${program[@]}" wide "c1+base:$base" --mode fixed --beam 12
"${program[@]}" int8 "$init" --mode int8
d="$p/train/operand"
o="$d/scratch-327/best.safetensors"
c=(python3 forge/relation/panel.py "$p/train/relation.sqlite" "$p/panelscale" --count 512)
"${c[@]}" final "$o"
"${c[@]}" edge "$d/edge-327/best.safetensors"
"${c[@]}" finalq "$o" --mode int8
"${c[@]}" mask "$o" --mode mask
python3 forge/relation/measured.py "$p/train/relation.sqlite" "$p/train/charge.sqlite" "$p/scaled-area" "$p/panelscale"
for seed in 101 404 607;do
for mode in exact random counterexample;do
    weights="$p/ckpt/instruct-refute/${mode}-$seed/final.safetensors"
    if [ ! -s "$weights" ];then echo "waiting $mode $seed";exit 1;fi
    python3 forge/relation/panel.py "$p/train/relation.sqlite" "$p/panelteach" "${mode}-$seed" "$weights" --count 512 --conditions counterexample full
done
done
python3 forge/relation/measured.py "$p/train/relation.sqlite" "$p/train/charge.sqlite" "$p/panelproof" "$p/panelctl" "$p/panelscale" "$p/panelteach"
python3 forge/relation/advice.py "$p/train/relation.sqlite" forge/weights/operand-early.safetensors "$p/advice"
python3 forge/relation/measured.py "$p/train/relation.sqlite" "$p/train/charge.sqlite" "$p/satremap" "$p/panelctl" "$p/advice"
  ;;
  labels)
python3 forge/relation/rollout.py "$p/train/relation.sqlite" "$p/train/charge.sqlite" forge/weights/operand-early.safetensors "$p/rollout"
python3 forge/relation/interventions.py "$p/train/relation.sqlite" "$p/train/charge.sqlite" "$p/rollout" "$p/train/ripple.sqlite"
  ;;
  cost)
c=(python3 forge/relation/teach.py cost "$p/train/relation.sqlite" "$p/rollout" forge/weights/operand-early.safetensors "$p/ckpt/instruct-cost")
"${c[@]}" --seeds 101
"${c[@]}" --seeds 404 607
for seed in 101 404 607;do
 for mode in imitate nominal mapped;do
    n="$mode-$seed"
    [ ! -s "$p/panelcost/$n-full.json" ] || continue
    weights="$p/ckpt/instruct-cost/$n/final.safetensors"
    if [ ! -s "$weights" ];then echo "waiting $mode $seed";exit 1;fi
    python3 forge/relation/panel.py "$p/train/relation.sqlite" "$p/panelcost" "$n" "$weights" --count 512 --conditions full
 done
done
python3 forge/relation/measured.py "$p/train/relation.sqlite" "$p/train/charge.sqlite" "$p/panelvalue" "$p/panelctl" "$p/panelcost"
  ;;
  value)
c=(python3 forge/relation/fit_ripple.py "$p/train/ripple.sqlite" "$p/rollout" "$p/ckpt/ripple")
"${c[@]}" --seeds 103 --modes effect --until 2
"${c[@]}" --seeds 103 --modes effect structure regression nominal shuffle
"${c[@]}" --seeds 421 963
python3 forge/relation/contest.py "$p/train/relation1200.sqlite" "$p/train/charge1200.sqlite" forge/weights/operand-early.safetensors "$p/train/ripple.sqlite" "$p/contest"
python3 forge/relation/grade.py "$p/contest" "$p/graded" --arm first first fixed --arm nominal nominal fixed --arm nodes nodes fixed --arm typed typed fixed --arm virtual virtual fixed --arm blend blend fixed
flags=()
for seed in 103 421 963;do for mode in effect structure regression nominal shuffle;do
  m="$p/ckpt/ripple/$mode-$seed"
  [ -s "$m/report.json" ] || continue
  flags+=(--arm "$mode-$seed" "$m/final.safetensors" normal)
  if [ "$mode" == effect ];then
    flags+=(--arm "mask-$seed" "$m/final.safetensors" mask --arm "q8-$seed" "$m/final.safetensors" int8 --arm "init-$seed" "$m/initial.safetensors" normal)
  fi
done;done
python3 forge/relation/grade.py "$p/contest" "$p/graded" "${flags[@]}"
  ;;
  phase)
python3 forge/phase/charge.py "$p/train/charge1200.sqlite" "$p/ckpt/phase1200" --stop 1200 --init forge/weights/phase600.safetensors --epochs 10 --lr .0012 --trade 2.5
python3 forge/phase/statistics_graph.py "$p/train/charge1200.sqlite" "$p/train/statistics.sqlite" --stop 1200
python3 forge/phase/condition.py "$p/train/statistics.sqlite" "$p/ckpt/cond1200" --stop 1200
  ;;
  placed)
python3 forge/credit/place.py "$p/train/labels.sqlite" "$p/train/charge.sqlite" "$p/routing" "$p/train/place.sqlite" --stop 300
R="$p/train"
f=forge/phase
a=(python3)
"${a[@]}" "$f/placed.py" create "$R/charge.sqlite" "$R/place.sqlite" "$R/premap.sqlite"
opts=(--model initial forge/weights/phase600.safetensors --model scale "$p/ckpt/phase1200/best.safetensors")
for seed in 313 788 920;do
for kind in place premap;do
 d="$p/ckpt/physical/$kind-$seed"
 if [ ! -s "$d/results.json" ];then "${a[@]}" "$f/charge.py" "$R/charge.sqlite" "$d" --physical "$R/$kind.sqlite" --stop 300 --seed "$seed" --epochs 8 --lr .0012 --trade 2.5 --init forge/weights/phase600.safetensors;fi
 opts+=(--model "$kind-$seed" "$d/best.safetensors")
done
done
"${a[@]}" "$f/placed.py" evaluate "$R/charge.sqlite" "$R/place.sqlite" "$p/placed-comparison.json" "${opts[@]}"
python3 forge/credit/post.py "$p/train/labels.sqlite" "$p/train/charge.sqlite" "$p/routing" "$p/train/post2.sqlite" --start 300 --stop 600
r="$p/train"
if ! [ -s "$r/postretry.sqlite" ];then python3 forge/phase/retry.py "$r/postretry.sqlite" --from-database "$r/post2.sqlite";fi
python3 -u forge/credit/post.py "$r/labels.sqlite" "$r/charge.sqlite" "$p/routing" "$r/postretry.sqlite" --start 300 --stop 600
python3 forge/phase/retry.py "$r/postretry.sqlite" > "$p/post-retry.json"
r="$p/train"
f=forge/phase
opts=(--model initial forge/weights/phase600.safetensors --model scale "$p/ckpt/phase1200/best.safetensors")
for seed in 313 788 920;do for kind in place premap;do
 d="$p/ckpt/physical/$kind-$seed"
 opts+=(--model "$kind-$seed" "$d/best.safetensors")
done;done
python3 -u "$f/placed.py" evaluate "$r/charge.sqlite" "$r/postretry.sqlite" "$p/post-comparison.json" --min-seed 300 --stop 600 "${opts[@]}"
  ;;
  adapt)
python3 forge/relation/adapt_deep.py "$p/train/bank.sqlite" "$p/tiny" "$p/ckpt/deep200" --stop 200 --modes deep fixed
bash forge/joint.sh "$p/train" transfer
d="$p/ckpt/deep200/deep-911/best.safetensors"
f="$p/ckpt/deep200/fixed-911/best.safetensors"
python3 forge/relation/profiled.py "$p/train/relation.sqlite" forge/weights/paired-f17.safetensors "$p/deeptest" --base "$p/tiny" --arm deep "$d" normal --arm remove "$d" remove --arm shuffle "$d" shuffle --arm fixed "$f" normal --arm disabled "$d" off
python3 forge/relation/measured.py "$p/train/relation.sqlite" "$p/train/charge.sqlite" "$p/deepmeasure" "$p/deeptest" "$p/train/joint" "$p/train/conditional"
  ;;
  set)
python3 forge/relation/set_cache.py "$p/train/relation1200.sqlite" "$p/tiny" "$p/train/set.sqlite" --int8 --fold fit 600 1190 2304 --fold dev 600 1190 256 --fold mixed 400 590 512 --fold mixed 600 1190 512
python3 forge/relation/set_adapt.py "$p/train/relation1200.sqlite" "$p/train/set.sqlite" forge/weights/operand-early.safetensors "$p/ckpt/setadapter" --seeds 441 724 817
a=()
for s in 441 724 817;do
  for mode in set embedding off;do
    m="$p/ckpt/setadapter/$mode-$s/best.safetensors"
    a+=(--arm "$mode-$s" "$m" normal)
    if [ "$mode" = set ] && [ "$s" = 441 ];then
      for label in shuffle permute remove mask int8;do a+=(--arm "$label" "$m" "$label");done
    fi
  done
done
python3 forge/relation/set_transfer.py "$p/train/relation1200.sqlite" "$p/train/set.sqlite" forge/weights/operand-early.safetensors "$p/settransfer" "${a[@]}"
python3 forge/relation/measured.py "$p/train/relation1200.sqlite" "$p/train/charge1200.sqlite" "$p/setremap" "$p/settransfer"
  ;;
  factor)
python3 forge/factor/divide.py "$p/train/factors.sqlite" --per 5000 --budget 4000
c=(python3 forge/factor/teach_factor.py "$p/train/factors.sqlite" "$p/ckpt/factor")
"${c[@]}" --until 1
"${c[@]}"
opt=()
for seed in 71 508 871;do
 for mode in shared pair local;do
  key="$mode-$seed"
  d="$p/ckpt/factor/$key"
  if [ -f "$d/report.json" ];then
   opt+=(--arm "$key" "$d/best.safetensors" float)
   if [ "$mode" = shared ];then opt+=(--arm "int8-$key" "$d/best.safetensors" int8 --arm "mask-$key" "$d/best.safetensors" mask --arm "init-$key" "$d/initial.safetensors" float);fi
  fi
 done
done
python3 forge/factor/play.py "$p/train/factors.sqlite" "$p/factor-trial" "${opt[@]}"
  ;;
  sparse-pilot)
s=forge/relation
t="$p/train/switch-dry.sqlite"
python3 -u "$s/switch_data.py" "$p/train/relation1200.sqlite" "$t" --fit 768 --dev 256 --mixed 256
python3 -u "$s/switch_router.py" "$t" forge/weights/wide-scratch-327.safetensors "$p/switch-dry" --experts 1 16 --modes supervised spread
s=forge/relation
c=(python3 -u "$s/switch_fit.py" "$p/train/switch-dry.sqlite" forge/weights/wide-scratch-327.safetensors "$p/switch-dry/supervised-16.safetensors")
d="$p/ckpt/switch-final"
"${c[@]}" "$d" --stripe 8 --until 9
"${c[@]}" "$d" --stripe 8
"${c[@]}" "$p/ckpt/switch-final-direct" --stripe 8
for f in policy.safetensors policy/experts-0000.safetensors policy/experts-0001.safetensors;do cmp "$d/$f" "$p/ckpt/switch-final-direct/$f";done
path="$p/ckpt/switch-final/policy.safetensors"
python3 -u forge/relation/audit_sparsity.py "$p/ckpt/switch-final/policy.safetensors" forge/weights/wide-scratch-327.safetensors "$p/ckpt/switch-final/report.json" "$p/auditpilot.json" --data "$p/train/switch-dry.sqlite"
base=forge/weights/wide-scratch-327.safetensors
arms=(--arm normal "$path" on --arm bypass "$path" off --arm shuffled "$path" shuffle --arm quant "$path" int8)
python3 -u forge/relation/switch_eval.py dev "$p/train/switch-dry.sqlite" "$base" "$p/switchdrydev" "${arms[@]}"
python3 -u forge/relation/switch_eval.py program "$p/train/relation1200.sqlite" "$base" "$p/switchdryprogram" "${arms[@]}" --count 24
if [ -f "$p/dev/riscv_decoder.v" ]; then
  python3 -u forge/optimize.py "$p/dev/riscv_decoder.v" riscv_decoder "$p/cli-switchdry" --approach relation --benchmark --nangate45-2ns --weights "$path" --int8 --beam 4 --limit 7 --discover 32
else
  python3 -u forge/optimize.py forge/examples/word_ops.v word_ops "$p/cli-switchdry" --approach relation --nangate45-2ns --weights "$path" --int8 --beam 4 --limit 7 --discover 32
fi
  ;;
  sparse)
python3 -u forge/relation/switch_data.py "$p/train/relation1200.sqlite" "$p/train/switch.sqlite"
python3 -u forge/relation/switch_router.py "$p/train/switch.sqlite" forge/weights/wide-scratch-327.safetensors "$p/switch" --experts 1 32 1216
cmd=(python3 -u forge/relation/switch_fit.py "$p/train/switch.sqlite" forge/weights/wide-scratch-327.safetensors "$p/switch/supervised-1216.safetensors" "$p/ckpt/switch1b")
"${cmd[@]}" --plan
"${cmd[@]}"
cmd=(python3 -u forge/relation/switch_fit.py "$p/train/switch.sqlite" forge/weights/wide-scratch-327.safetensors "$p/switch/supervised-1.safetensors" "$p/ckpt/switch1")
"${cmd[@]}" --plan
"${cmd[@]}"
cmd=(python3 -u forge/relation/switch_fit.py "$p/train/switch.sqlite" forge/weights/wide-scratch-327.safetensors "$p/switch/supervised-32.safetensors" "$p/ckpt/switch32")
"${cmd[@]}" --plan
"${cmd[@]}"
  ;;
  sparse-test)
python3 -u forge/relation/audit_sparsity.py "$p/ckpt/switch1b/policy.safetensors" forge/weights/wide-scratch-327.safetensors "$p/ckpt/switch1b/report.json" "$p/audit1b.json" --data "$p/train/switch.sqlite"
base=forge/weights/wide-scratch-327.safetensors
index="$p/ckpt/switch1b/policy.safetensors"
arms=(--arm s1b "$index" on --arm s1b-off "$index" off --arm s1b-shuffle "$index" shuffle --arm s32 "$p/ckpt/switch32/policy.safetensors" on --arm s1 "$p/ckpt/switch1/policy.safetensors" on)
for test in dev mixed;do
 python3 -u forge/relation/switch_eval.py "$test" "$p/train/switch.sqlite" "$base" "$p/sw-$test" "${arms[@]}" --arm s1b-half "$index" half --arm s1b-q "$index" int8
done
base=forge/weights/wide-scratch-327.safetensors
index="$p/ckpt/switch1b/policy.safetensors"
arms=(--arm s1b "$index" on --arm s1b-shuffle "$index" shuffle --arm s32 "$p/ckpt/switch32/policy.safetensors" on --arm s1 "$p/ckpt/switch1/policy.safetensors" on)
python3 -u forge/relation/switch_eval.py program "$p/train/relation1200.sqlite" "$base" "$p/sw-program" --keep 192 "${arms[@]}"
python3 -u forge/relation/measured.py "$p/train/relation1200.sqlite" "$p/train/charge1200.sqlite" "$p/sw-mapped" "$p/fullscale" "$p/fullfixed" "$p/fullcomp" "$p/sw-program"
  ;;
  order)
python3 -u forge/order/problems.py "$p/train/orders.sqlite"
c=(python3 -u forge/order/learn_order.py "$p/train/orders.sqlite" "$p/ckpt/orders")
"${c[@]}" --until 1
"${c[@]}"
arms=()
for seed in 17 504 830;do
 for mode in paired local linear;do
  dir="$p/ckpt/orders/$mode-$seed"
  arms+=(--arm "$mode-$seed" "$dir/best.safetensors" normal)
  if [ "$mode" = paired ];then
    arms+=(--arm "mask-$seed" "$dir/best.safetensors" mask --arm "int8-$seed" "$dir/best.safetensors" int8 --arm "init-$seed" "$dir/initial.safetensors" normal)
  fi
 done
done
python3 -u forge/order/play_order.py "$p/train/orders.sqlite" "$p/order-trial" "${arms[@]}"
  ;;
  map-factor)
arms=()
for seed in 71 508 871;do
  for mode in shared local pair;do
    d="$p/ckpt/factor/$mode-$seed"
    arms+=(--arm "$mode-$seed" "$d/best.safetensors" normal)
  done
done
d="$p/ckpt/factor/shared-71"
arms+=(--arm mask "$d/best.safetensors" mask --arm initial "$d/initial.safetensors" normal --arm int8 "$d/best.safetensors" int8)
python3 -u forge/order/map_comparison.py factor "$p/train/factors.sqlite" "$p/mapfactor" --count 1024 "${arms[@]}"
  ;;
  isolated)
python3 -u forge/relation/isolated.py "$p/train/relation.sqlite" "$p/train/charge.sqlite" "$p/isolated-panel" "$p/panelctl" "$p/panelscale" "$p/panelcost" "$p/panelteach" "$p/advice" --compare early-full frozen-full wide-full early-counterexample
  ;;
  coverage-repeats)
python3 -u forge/relation/continuation.py "$p/train/relation1200.sqlite" "$p/train/bank1200.sqlite" forge/weights/operand-early.safetensors "$p/ckpt/comp1190" --seed 453 --modes coverage marginal
d="$p/ckpt/comp1190"
python3 -u forge/relation/profiled.py "$p/train/relation1200.sqlite" forge/weights/paired-f17.safetensors "$p/cov453" --start 600 --stop 1190 --count 1536 --arm coverage-453 "$d/coverage-453/best.safetensors" operand --arm marginal-453 "$d/marginal-453/best.safetensors" operand
python3 -u forge/relation/continuation.py "$p/train/relation1200.sqlite" "$p/train/bank1200.sqlite" forge/weights/operand-early.safetensors "$p/ckpt/comp1190" --seed 832 --modes coverage marginal
d="$p/ckpt/comp1190"
python3 -u forge/relation/profiled.py "$p/train/relation1200.sqlite" forge/weights/paired-f17.safetensors "$p/cov832" --start 600 --stop 1190 --count 1536 --arm coverage-832 "$d/coverage-832/best.safetensors" operand --arm marginal-832 "$d/marginal-832/best.safetensors" operand
  ;;
  contrast)
c=(python3 -u forge/phase/contrast.py "$p/train/charge1200.sqlite" "$p/train/contrast.sqlite")
"${c[@]}" --until 4
"${c[@]}"
c=(python3 -u forge/phase/learn_cohort.py "$p/train/contrast.sqlite")
d="$p/ckpt/cohort-dry"
o=(--stop 100 --seeds 416 --epochs 3)
"${c[@]}" "$d" "${o[@]}" --modes joint --until 1
"${c[@]}" "$d" "${o[@]}" --modes joint collapsed private
"${c[@]}" "$p/ckpt/cohort-direct" "${o[@]}" --modes joint
for f in initial final best; do cmp "$d/joint-416/$f.safetensors" "$p/ckpt/cohort-direct/joint-416/$f.safetensors";done
c=(python3 -u forge/phase/learn_cohort.py "$p/train/contrast.sqlite" "$p/ckpt/cohort")
"${c[@]}" --modes joint --seeds 416 --until 3
"${c[@]}"
  ;;
  suffix-pilot)
s="$p/train/suffix-dry.sqlite"
python3 -u forge/relation/collect_suffix.py "$p/train/relation1200.sqlite" "$s" --dev 64 --fit 256 --mixed 64
c=(python3 -u forge/relation/train_triangle.py "$s" forge/weights/wide-scratch-327.safetensors)
"${c[@]}" "$p/ckpt/triangle-recovery" --epochs 2 --seeds 137 --modes exact --until 1
"${c[@]}" "$p/ckpt/triangle-recovery" --epochs 2 --seeds 137 --modes exact local witness
"${c[@]}" "$p/ckpt/triangle-recovery-direct" --epochs 2 --seeds 137 --modes exact
for file in best final;do cmp "$p/ckpt/triangle-recovery/exact-137/$file.safetensors" "$p/ckpt/triangle-recovery-direct/exact-137/$file.safetensors";done
  ;;
  exact-suffix)
c=(python3 -u forge/relation/collect_suffix.py "$p/train/relation1200.sqlite" "$p/train/suffix.sqlite")
"${c[@]}" --until 2
"${c[@]}"
c=(python3 -u forge/relation/train_triangle.py "$p/train/suffix.sqlite" forge/weights/wide-scratch-327.safetensors "$p/ckpt/triangle")
"${c[@]}" --until 5 --seeds 137 --modes exact
"${c[@]}"
python3 -u forge/relation/triangle_transfer.py "$p/train/relation1200.sqlite" forge/weights/wide-scratch-327.safetensors "$p/ckpt/triangle" "$p/triangle-trial"
python3 -u forge/relation/isolated.py "$p/train/relation1200.sqlite" "$p/train/charge1200.sqlite" "$p/triangle-mapped" "$p/triangle-trial" --compare base exact-137 witness-137
  ;;
  isolated-adapt)
python3 -u forge/relation/isolated.py "$p/train/relation.sqlite" "$p/train/charge.sqlite" "$p/isolated-adapter" "$p/deeptest" "$p/train/joint" "$p/train/conditional" --compare trained wide deep disabled
python3 -u forge/relation/isolated.py "$p/train/relation1200.sqlite" "$p/train/charge1200.sqlite" "$p/isolated-set" "$p/settransfer" --compare set-441 off-441 embedding-441
  ;;
  isolated-scale)
python3 -u forge/relation/isolated.py "$p/train/relation1200.sqlite" "$p/train/charge1200.sqlite" "$p/isolated-expanded" "$p/fullscale" "$p/fullfixed" "$p/fullcomp" "$p/sw-program" "$p/cov453" "$p/cov832" --compare original triple early large s1b
  ;;
  map-order)
arms=()
for seed in 17 504 830;do
  for mode in paired local linear;do
    d="$p/ckpt/orders/$mode-$seed"
    arms+=(--arm "$mode-$seed" "$d/best.safetensors" normal)
  done
done
d="$p/ckpt/orders/paired-17"
arms+=(--arm mask "$d/best.safetensors" mask --arm initial "$d/initial.safetensors" normal --arm int8 "$d/best.safetensors" int8)
python3 -u forge/order/map_comparison.py order "$p/train/orders.sqlite" "$p/maporder" --count 512 "${arms[@]}"
  ;;
  switch-profile)
python3 -u forge/relation/profile_switch.py --capacity 1
python3 -u forge/relation/profile_switch.py --index forge/weights/switch-1b.safetensors --source "$p/train/switch.sqlite" --out "$p/profile5.json" --count 192 --repeats 4
  ;;
  gather-live)
a=(python3 -u forge/relation/visit.py "$p/train/relation1200.sqlite" forge/weights/c-coverage-222.safetensors "$p/train/visit.sqlite")
"${a[@]}" --until 1
"${a[@]}"
a=(python3 -u forge/relation/visit_cache.py "$p/train/visit.sqlite" forge/weights/wide-scratch-327.safetensors "$p/train/repair.sqlite")
"${a[@]}"
  ;;
  repair)
python3 -u forge/relation/train_repair.py "$p/train/repair.sqlite" "$p/ckpt/repair"
  ;;
  map-repair)
wgt=wide-scratch-327
c=c-coverage-222
s=switch-1b
arms=(--arm base "$wgt" unchanged standard --arm compact "$c" unchanged standard --arm heuristic none rule1 standard --arm weak "$wgt" rule0.4 standard --arm add "$wgt" rule1 standard
 --arm sparse "$s" unchanged standard --arm sparse-half "$s" unchanged half --arm sparse-reach "$s" reach-337 standard
 --arm sparse-swap "$s" reach-337 shuffle --arm sparse-lite "$s" reach-337 half --arm compact-reach "$c" reach-337 standard
 --arm reach-int8 "$wgt" reach-337 int8 --arm reach-hide "$wgt" reach-337 hide)
for seed in 337 531 760;do
 for k in reach direct prior alone origin;do
    arms+=(--arm "$k-$seed" "$wgt" "$k-$seed" standard)
 done
done
python3 -u forge/relation/repair_play.py "$p/train/relation1200.sqlite" "$p/ckpt/repair" "$p/repair-play" "${arms[@]}"
python3 -u forge/relation/isolated.py "$p/train/relation1200.sqlite" "$p/train/charge1200.sqlite" "$p/repair-mapped" "$p/repair-play" --compare base compact sparse reach-337
  ;;
  endgame)
s=switch-1b
b=wide-scratch-327
k=c-coverage-222
python3 -u forge/relation/endgame_play.py "$p/train/relation1200.sqlite" "$p/ckpt/repair" "$p/endgame-play" \
 --arm pure contract unchanged standard 10 --arm exact-two contract unchanged standard 12 --arm exact-three contract unchanged standard 13 \
 --arm compact "$k" unchanged standard 10 --arm compact-two "$k" unchanged standard 12 --arm compact-three "$k" unchanged standard 13 \
 --arm base "$b" unchanged standard 10 --arm base-two "$b" unchanged standard 12 \
 --arm large "$s" unchanged standard 10 --arm large-two "$s" unchanged standard 12 --arm large-three "$s" unchanged standard 13
python3 -u forge/relation/isolated.py "$p/train/relation1200.sqlite" "$p/train/charge1200.sqlite" "$p/endgame-mapped" "$p/endgame-play" --compare pure exact-three compact compact-two large
  ;;
  experts-cache)
python3 -u forge/relation/ensemble_cache.py "$p/train/repair.sqlite" "$p/train/ensemble.sqlite"
  ;;
  arbitrate)
python3 -u forge/relation/train_arbiter.py "$p/train/repair.sqlite" "$p/train/ensemble.sqlite" "$p/ckpt/arbiter"
  ;;
  map-arbitrate)
python3 -u forge/relation/arbiter_play.py "$p/train/relation1200.sqlite" "$p/ckpt/arbiter" "$p/arbiter-play"
python3 -u forge/relation/isolated.py "$p/train/relation1200.sqlite" "$p/train/charge1200.sqlite" "$p/arbiter-mapped" "$p/arbiter-play" --compare base compact sparse full-191 nosparse-191
  ;;
  share-data)
c=(python3 -u forge/choice/contexts.py "$p/train/charge1200.sqlite" forge/weights/phase9.safetensors "$p/train/classes.sqlite")
"${c[@]}" --until 12
"${c[@]}"
  ;;
  share)
python3 -u forge/choice/train_allocation.py "$p/train/classes.sqlite" "$p/ckpt/allocation"
python3 -u forge/choice/play_allocation.py "$p/train/classes.sqlite" "$p/ckpt/allocation" "$p/alloc-mixed"
  ;;
  carry-data)
run=(python3 -u forge/prefix/tasks.py "$p/train/scans" --stripes 2 --stripe 0)
"${run[@]}" --until 2
"${run[@]}"
run=(python3 -u forge/prefix/tasks.py "$p/train/scans" --stripes 2 --stripe 1)
"${run[@]}" --until 2
"${run[@]}"
  ;;
  carry)
python3 -u forge/prefix/train_scan.py "$p/train/scans" "$p/ckpt/scan"
  ;;
  map-carry)
python3 -u forge/prefix/scan_trial.py "$p/ckpt/scan" "$p/scan-unseen"
  ;;
  basis-data)
python3 -u forge/order/teach_coordinates.py "$p/train/orders.sqlite" "$p/train/coordinates.sqlite" --folds dev fit
python3 -u forge/order/teach_coordinates.py "$p/train/orders.sqlite" "$p/train/coordinates.sqlite" --folds unseen
  ;;
  basis)
python3 -u forge/order/train_pivot.py "$p/train/coordinates.sqlite" "$p/ckpt/pivot"
  ;;
  map-basis)
python3 -u forge/order/play_pivot.py "$p/train/orders.sqlite" "$p/train/coordinates.sqlite" "$p/ckpt/pivot" "$p/pivot-play"
  ;;
  exclusion-index)
python3 -u forge/evaluation/fold_guard.py "$p/train/relation.sqlite" "$p/train/relation1200.sqlite"
    ;;
  forecast-dev)
key=c-coverage-222
head=reach-337
python3 -u forge/relation/forecast_play.py "$p/train/relation1200.sqlite" "$p/ckpt/repair" "$p/forecast-dev" --fold dev --start 0 --skip 768 --count 384 \
 --arm neutral "$key" "$head" learned 0 --arm learned "$key" "$head" learned 1.2 --arm budget "$key" "$head" budget 1.2 --arm reverse "$key" "$head" reverse 1.2 --arm confidence "$key" "$head" confidence 1.2 --arm arity "$key" "$head" arity 1.2
    ;;
  map-forecast)
key=c-coverage-222
head=reach-337
python3 -u forge/relation/forecast_play.py "$p/train/relation1200.sqlite" "$p/ckpt/repair" "$p/forecast-mixed" \
 --arm neutral "$key" "$head" learned 0 --arm learned "$key" "$head" learned 1.2 --arm budget "$key" "$head" budget 1.2 --arm reverse "$key" "$head" reverse 1.2 --arm confidence "$key" "$head" confidence 1.2 --arm arity "$key" "$head" arity 1.2 \
 --arm neutral531 "$key" reach-531 learned 0 --arm learned531 "$key" reach-531 learned 1.2 --arm budget531 "$key" reach-531 budget 1.2 \
 --arm neutral760 "$key" reach-760 learned 0 --arm learned760 "$key" reach-760 learned 1.2 --arm budget760 "$key" reach-760 budget 1.2
python3 -u forge/relation/isolated.py "$p/train/relation1200.sqlite" "$p/train/charge1200.sqlite" "$p/forecast-mapped" "$p/forecast-mixed" --compare neutral learned budget neutral531 learned531 budget531 neutral760 learned760 budget760
    ;;
  movement-cache)
python3 -u forge/relation/latent_cache.py "$p/train/repair.sqlite" "$p/train/latent.sqlite"
    ;;
  movement)
python3 -u forge/relation/train_relay.py "$p/train/repair.sqlite" "$p/train/ensemble.sqlite" "$p/train/latent.sqlite" "$p/ckpt/relay"
    ;;
  map-movement)
python3 -u forge/relation/relay_play.py "$p/train/relation1200.sqlite" "$p/ckpt/relay" "$p/relay-play"
python3 -u forge/relation/isolated.py "$p/train/relation1200.sqlite" "$p/train/charge1200.sqlite" "$p/relay-mapped" "$p/relay-play" --compare base compact sparse delta-317 shared-317 delta-317-off
    ;;
  broadcast-data)
python3 -u forge/relation/rect_data.py "$p/train/rectangles.json"
python3 -u forge/relation/rect_teacher.py "$p/train/rectangles.json" "$p/train/rectangle-maps" --jobs 2 --id 0
python3 -u forge/relation/rect_teacher.py "$p/train/rectangles.json" "$p/train/rectangle-maps" --jobs 2 --id 1
    ;;
  broadcast)
python3 -u forge/relation/train_rect.py "$p/train/rectangles.json" "$p/train/rectangle-maps" "$p/ckpt/rect"
    ;;
  map-broadcast)
python3 -u forge/relation/play_rect.py "$p/train/rectangles.json" "$p/ckpt/rect" "$p/rect-wide" --fold wide
python3 -u forge/relation/play_rect.py "$p/train/rectangles.json" "$p/ckpt/rect" "$p/rect-payload" --fold payload
    ;;
  *) echo "Choose generate, standalone, scale, context, feedback, labels, cost, value, phase, placed, adapt, set, factor, sparse-pilot, sparse, sparse-test, order, map-factor, map-order, contrast, suffix-pilot, exact-suffix, coverage-repeats, isolated, isolated-adapt, isolated-scale, switch-profile, gather-live, repair, map-repair, endgame, experts-cache, arbitrate, map-arbitrate, share-data, share, carry-data, carry, map-carry, basis-data, basis, map-basis, exclusion-index, forecast-dev, map-forecast, movement-cache, movement, map-movement, broadcast-data, broadcast, map-broadcast" >&2; exit 2;;
esac

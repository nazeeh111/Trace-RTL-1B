#!/usr/bin/env bash
# Run from the Git root with LIB set. Keep work products outside the checkout.
set -euo pipefail
d=$(realpath -m "$1")
mkdir -p "$d"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
F=forge
R=$F/relation
P=$F/phase
W=$F/weights
b=$W/paired-f17.safetensors
o=$W/operand-early.safetensors
s=$d/relation.sqlite
l=$d/charge.sqlite
c=$d/coach.sqlite
bank=$d/bank.sqlite
case "$2" in
  generate)
    python3 "$F/collect.py" "$d/labels.sqlite" --stop 600 --variants 6 --workers 2
    python3 "$F/credit/ledger.py" "$d/labels.sqlite" "$l" --stop 600
    python3 "$R/corpus.py" "$l" "$s" --stop 600
    for stop in 240 580; do
      python3 "$R/bank.py" "$s" "$b" "$bank" --stop "$stop"
    done
    ;;
  operand)
    t=(python3 "$R/train_operand.py" "$bank" "$d/operand" --stop 560 --epochs 12 --batch 128)
    "${t[@]}" --dense --plan
    if [[ ! -f "$d/operand/scratch-327/resume.pt" ]]; then "${t[@]}" --until 3; fi
    if [[ ! -f "$d/early.safetensors" ]]; then
      "${t[@]}" --until 391
      cp "$d/operand/scratch-327/best.safetensors" "$d/early.safetensors"
    fi
    python3 "$R/portable.py" "$d/early.safetensors" "$d/early-int8.safetensors"
    sha256sum "$d"/early*.safetensors "$W"/operand-early*.safetensors
    "${t[@]}" --modes scratch edge prior
    ;;
  wider)
    python3 "$R/train_operand.py" "$bank" "$d/wider" --stop 560 --epochs 8 \
      --width 160 --depth 4 --heads 5 --edge 48 --lr .0012 --batch 128 --every 150 --modes scratch
    ;;
  charge)
    if [[ ! -f "$d/phase9.safetensors" ]]; then
      python3 "$P/charge.py" "$l" "$d/phase" --stop 600 --until 9
      cp "$d/phase/best.safetensors" "$d/phase9.safetensors"
    fi
    python3 "$P/charge.py" "$l" "$d/phase" --stop 600
    python3 "$P/frontier.py" "$l" "$d/frontiers.sqlite" --stop 600
    python3 "$P/duel.py" "$d/frontiers.sqlite" "$d/duel" --stop 600
    ;;
  supervised)
    python3 "$R/lesson.py" "$s" "$d/lesson" --stop 38 --epochs 12
    python3 "$R/adapt_deep.py" "$bank" "$d/tiny" "$d/plain" --stop 200 --modes off local
    for seed in 911 173 229; do
      python3 "$R/adapt_deep.py" "$bank" "$d/tiny" "$d/scaled" --stop 560 --epochs 12 \
        --seed "$seed" --hidden 48 --modes off local
    done
    ;;
  adaptation)
    test -d "$d/tiny"
    python3 "$R/adapt_deep.py" "$bank" "$d/tiny" "$d/deep" --stop 200 --modes deep fixed
    ;;
  teacher)
    python3 "$R/coach.py" "$s" "$c" --stop 126 \
      --arm c1+contract 8 --arm "c1+base:$b" 6 --arm c2+fold 4
    python3 "$R/lesson.py" "$s" "$d/coached" --stop 38 --epochs 12 --modes joint --replay "$c"
    python3 "$R/measured.py" "$s" "$l" "$d/teacher" --teacher "$c"
    python3 "$R/utility.py" "$s" "$c" "$d/teacher/windows.json" "$b" "$W/rel-off.safetensors" "$d/utility"
    ;;
  transfer)
    baseline=$W/rel-joint.safetensors
    section=(--start 60 --stop 240 --count 1024)
    python3 "$R/trial.py" "$s" "$d/joint" "${section[@]}" \
      --arm plain "$baseline" 4 joint --arm rule c1+contract 4 joint --arm fold c1+fold 4 joint \
      --arm trained "c1+$baseline" 4 joint --arm single "c2+$baseline" 4 joint \
      --arm ablate "c1+$baseline" 4 individual --arm int8 "c1+q8:$baseline" 4 joint \
      --arm control "c1+base:$b" 4 joint --arm wide "c1+base:$b" 8 joint
    python3 "$R/profiled.py" "$s" "$b" "$d/conditional" "${section[@]}" \
      --arm prior "$W/rel-off.safetensors" prior --arm local "$W/rel-local.safetensors" normal \
      --arm off "$W/rel-off.safetensors" normal
    python3 "$R/measured.py" "$s" "$l" "$d/local-area" "$d/joint" "$d/conditional"
    ;;
  early)
    section=(--start 240 --stop 400 --count 512)
    arms=(--arm base "$W/rel-off.safetensors" normal)
    for seed in 101 404 607; do
      for mode in cost nominal imitate; do
        arms+=(--arm "$mode-$seed" "$W/u-$mode-$seed.safetensors" normal)
      done
    done
    python3 "$R/profiled.py" "$s" "$b" "$d/tuned" "${section[@]}" "${arms[@]}"
    python3 "$R/trial.py" "$s" "$d/baseline" "${section[@]}" \
      --arm original "c1+base:$b" 4 joint --arm triple "c1+base:$b" 12 joint
    python3 "$R/profiled.py" "$s" "$b" "$d/early-test" "${section[@]}" \
      --arm pure "$o" operand --arm mask "$o" operand-disabled --arm int8 "$o" operand-int8
    python3 "$R/measured.py" "$s" "$l" "$d/early-area" "$d/early-test" "$d/tuned" "$d/baseline"
    ;;
  refute)
    python3 "$R/refute.py" "$s" "$o" "$d/refute"
    python3 "$R/teach.py" refute "$s" "$d/refute" "$o" "$d/learn-refute"
    ;;
  rollout)
    python3 "$R/rollout.py" "$s" "$l" "$o" "$d/rollout"
    python3 "$R/teach.py" cost "$s" "$d/rollout" "$o" "$d/learn-cost"
    ;;
  *) echo "Use generate, operand, wider, charge, supervised, adaptation, teacher, transfer, early, refute or rollout" >&2; exit 2;;
esac

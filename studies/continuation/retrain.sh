#!/usr/bin/env bash
# From the repository root. The first argument holds survival.sqlite and
# master.sqlite from the expanded retention recipe. Use a private scratch
# directory for the second argument. Never load a third-party resume.pt.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
e=studies/expert
c=studies/continuation
base="$e/results/sparse2"
test "$#" -eq 2
a="$1/survival.sqlite"
b="$1/master.sqlite"
d="$2"
mkdir -p "$d"
test -s "$a" && test -s "$b" || exit 2
python3 "$e/fetch_v2.py" --check
python3 "$e/learn_cost.py" "$a" "$b" "$d/largercost29" --limit 61976 \
  --teacher cost --width 48 --epochs 18
joint="$d/largercost29/best.safetensors"
cmp "$joint" "$c/results/largercost29/best.safetensors"
python3 "$c/bucket.py" "$a" "$b" "$base/base.safetensors" \
  "$base/policy.safetensors" "$joint" "$d/bucket.sqlite"
generate=("$a" "$b" "$d/bucket.sqlite" "$joint" "$d/feedback.sqlite")
python3 "$c/feedback_bank.py" "${generate[@]}"
python3 "$c/feedback_bank.py" "${generate[@]}" --audit
python3 studies/audits/branch_check.py "$d/branches.json.gz" "$d/branches.json" --test \
  --build "$a" "$b" "$d/bucket.sqlite" "$d/feedback.sqlite"

fit_menu() {
  local name="$1" signal="$2" file
  shift 2
  python3 "$c/train_feedback.py" "$a" "$b" "$d/feedback.sqlite" "$d/$name" \
    --seed 757 --treatment "$signal" "$@"
  for file in initial best final int8
  do
    cmp "$d/$name/$file.safetensors" "$c/results/$name/$file.safetensors"
  done
}
fit_menu compact33 outcome --partial 14 --epochs 8
fit_menu teacher33 teacher --partial 14 --epochs 8
fit_menu false33 permute --partial 14 --epochs 8
fit_menu fitjoint757 outcome
fit_menu fitcombined757 combined
fit_menu fitteacher757 teacher
fit_menu fitpermute757 permute

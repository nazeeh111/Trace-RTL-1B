#!/usr/bin/env bash
# Run with the same tools, PATH and LIB as the surrounding project.
set -eu -o pipefail
if [[ $# -lt 3 ]]; then
    echo 'usage: bash reproduce.sh BANK.json.gz SCRATCH PHASE' >&2
    exit 2
fi
source_dir="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$2"
book="$(realpath "$1")"
d="$(cd "$2" && pwd)"
export TMPDIR="$d" PYTHONDONTWRITEBYTECODE=1 TRACE_APPROX="$d/_approx.so"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$source_dir:$source_dir/../whole:${PYTHONPATH:-}"
labels=("$book" "$d/train.sqlite" "$d/dev.sqlite" "$d/cache.sqlite")
limit=(--limit 160 --dev-limit 36)
models=()
for seed in 5171 6513 3571; do
    models+=(--model policy "$d/final/policy-$seed.safetensors")
    models+=(--model joint "$d/final/joint-$seed.safetensors")
    models+=(--model scramble "$d/final/scramble-$seed.safetensors")
done
for name in shuffle linear kernel affine statistics aig cuts; do
    models+=(--model "$name" "$d/final/$name.safetensors")
done
for name in policy-5171 linear kernel aig; do
    models+=(--model ensemble "$d/final/$name.safetensors")
done
base=(--controls size cover blend --feedback policy joint blend size cover linear kernel affine statistics aig cuts shuffle scramble ensemble --ablate policy joint)
case "$3" in
  bank)
    if [[ ! -e "$book" ]]; then
        python3 -u "$source_dir/../invent/workloads.py" "$d/parent-workloads.json.gz"
        python3 -u "$source_dir/../microcode/banks.py" "$d/parent-workloads.json.gz" "$book"
    fi
    digest="$(gzip -dc "$book" | sha256sum)"
    [[ "${digest%% *}" == b35ce137469ffc07b50d9ec4e08da2ee050bc75dec68192101999a33ef266aa3 ]]
    ;;
  build)
    g++ -std=c++17 -fPIC -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -shared "$source_dir/approx.cpp" -o "$TRACE_APPROX"
    python3 -u "$source_dir/estimator.py"
    ;;
  checks)
    python3 -u "$source_dir/checks.py" "$book"
    python3 -u "$source_dir/response_basis.py" "$book" --stop 8 --count 24
    python3 -u "$source_dir/motion.py" "$book" --stop 2 --count 5
    ;;
  sparse)
    python3 -u "$source_dir/cohort.py" "$book" "$d/train.sqlite" --stop 160 --limit 12
    python3 -u "$source_dir/cohort.py" "$book" "$d/dev.sqlite" --part dev --stop 36 --limit 18
    ;;
  fixed)
    python3 -u "$source_dir/exhaust.py" "$book" "$d/fixed.sqlite" --export "$d/fixed.json"
    ;;
  predict)
    python3 -u "$source_dir/fit_suite.py" "${labels[@]}" "$d/final" "${limit[@]}"
    ;;
  correlate)
    python3 -u "$source_dir/joint_error.py" "${labels[@]}" "$d/final" "${limit[@]}"
    python3 -u "$source_dir/joint_error.py" "${labels[@]}" "$d/final" "${limit[@]}" --label scramble --shuffle
    ;;
  development)
    python3 -u "$source_dir/comparison.py" dev "$book" "$d/dev.sqlite" "$d/cache.sqlite" --limit 36 \
          "${models[@]}" "${base[@]}" --headline joint_adapt
    ;;
  transfer)
    python3 -u "$source_dir/comparison.py" measure "$book" "$d/transfer.sqlite" --split transfer --fixed "$d/fixed.json" \
          "${models[@]}" "${base[@]}" --headline joint_adapt
    ;;
  report)
    python3 -u "$source_dir/comparison.py" report "$book" "$d/transfer.sqlite" --export "$d/results.json"
    ;;
  *)
    echo 'choose bank, build, checks, sparse, fixed, predict, correlate, development, transfer or report' >&2
    exit 2
esac


#!/usr/bin/env bash
# Extended comparison. Each selector always sees its own earlier reports.
set -eu -o pipefail
if [[ $# -lt 5 ]]; then
    echo 'usage: processor_screen.sh RUN DEST PANEL SECONDARY SOURCE.v ...' >&2
    exit 2
fi
here="$(cd "$(dirname "$0")" && pwd)"
scratch="$(cd "$1" && pwd)"
model="$scratch/final"
out="$2"
panel="$3"
aux="$4"
shift 4
export TMPDIR="$scratch" PYTHONDONTWRITEBYTECODE=1 TRACE_APPROX="$scratch/_approx.so"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$here:$here/../whole:${PYTHONPATH:-}"
args=()
for seed in 5171 6513 3571; do
    args+=(--model joint "$model/joint-$seed.safetensors")
    args+=(--model scramble "$model/scramble-$seed.safetensors")
    args+=(--model policy "$model/policy-$seed.safetensors")
done
for name in linear kernel statistics aig; do
    args+=(--model "$name" "$model/$name.safetensors")
done
for name in policy-5171 linear kernel aig; do
    args+=(--model ensemble "$model/$name.safetensors")
done
python3 -u "$here/processor_study.py" screen "$out" "$@" --panel "$panel" --aux "$aux" \
    --instrument rtl "${args[@]}" --controls size cover blend \
    --feedback joint scramble policy linear kernel statistics aig ensemble size cover blend


#!/usr/bin/env bash
# Run at repository root. Use a fresh private workspace, or restart the
# same local run. Never point the recovery directory to third-party files.
set -eu -o pipefail
root=studies/liveness
parent=${2:-studies/expert/results/sparse2/policy}
work=${1:?usage: bash studies/liveness/retrain.sh PRIVATE_DIR [V2_SHARDS]}
test -d "$parent"
out="$work/model"
mkdir -p "$out/policy"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 "$root/archive.py" --restore "$work/lessons.sqlite"
python3 "$root/routing_data.py" "$work/lessons.sqlite" "$work/records.sqlite"
python3 "$root/samples.py" "$work/records.sqlite" "$work/views.sqlite"
# Exercise recovery at the first epoch boundary and within the first stripe.
python3 "$root/shared.py" "$work/views.sqlite" "$out" --epochs 6 --until 1
python3 "$root/shared.py" "$work/views.sqlite" "$out" --epochs 6
for f in initial base bytes; do
    cmp "$out/$f.safetensors" "$root/results/v3/$f.safetensors"
done
params=("$work/records.sqlite" "$work/views.sqlite" "$out/base.safetensors" "$parent" "$out")
python3 "$root/adapt.py" "${params[@]}" --stripes 0 --until 4
python3 "$root/adapt.py" "${params[@]}"
python3 "$root/adapt.py" "${params[@]}" --merge
cmp "$out/policy.safetensors" "$root/results/v3/policy.safetensors"
python3 - "$root" "$out" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
import fetch_v3
print('verified expert partitions',len(fetch_v3.install(Path(sys.argv[2]),check=True)))
PY

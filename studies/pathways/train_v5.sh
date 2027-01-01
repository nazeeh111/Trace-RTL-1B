#!/usr/bin/env bash
# Run from the repository root. All generated databases are kept outside git.
set -euo pipefail
p=${1:?supply a dedicated work directory}
stage=${2:-all}
mode=${3:-contrast}
seed=${4:-7069}
case "$stage" in
  all|restore|measure|credit|fit|recovery) ;;
  *) echo 'unknown stage' >&2; exit 2 ;;
esac
case "$mode" in
  contrast|imitate|refute|price|shuffle|minimum|intact|single|absolute) ;;
  *) echo 'unknown treatment' >&2; exit 2 ;;
esac
[[ "$seed" =~ ^[0-9]+$ ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
v3=studies/liveness/results/v3/policy
v4=studies/outcomes/results/full87
src=studies/pathways
d="$p/pathways"
mkdir -p "$d"
python3 studies/liveness/fetch_v3.py --check
python3 studies/outcomes/fetch_v4.py --check --arm full87
if [[ "$stage" == all || "$stage" == restore ]]; then
    bash studies/outcomes/retrain.sh "$p" restore "$v3"
    bash studies/outcomes/retrain.sh "$p" labels "$v3"
fi
if [[ "$stage" == all || "$stage" == measure ]]; then
    python3 -u "$src/circuits.py" "$p" "$d/c208.sqlite" --audit
    for fold in fit dev; do
        python3 -u "$src/journeys.py" "$d/c208.sqlite" "$d/j240$fold.sqlite" --fold "$fold" --batch 16
    done
fi
if [[ "$stage" == all || "$stage" == credit ]]; then
    python3 -u "$src/credit.py" "$p/liveness/training55.sqlite" "$d/j240fit.sqlite" "$d/j240dev.sqlite" "$d/credit274.sqlite"
fi
args=("$d/credit274.sqlite" "$p/outcomes/lessons83.sqlite" "$v3" "$v4")
if [[ "$stage" == recovery ]]; then
    target="$d/recovery_${mode}_$seed"
    python3 -u "$src/contrast.py" "${args[@]}" "$target" --seed "$seed" --arm "$mode" --stripes 0 --stop-after 5
    python3 -u "$src/contrast.py" "${args[@]}" "$target" --seed "$seed" --arm "$mode" --stripes 0
    if [[ "$mode-$seed" == contrast-7069 ]]; then
        cmp "$target/experts-0000.safetensors" "$src/results/v5/experts-0000.safetensors"
    fi
fi
if [[ "$stage" == all || "$stage" == fit ]]; then
    target="$d/model_${mode}_$seed"
    python3 -u "$src/contrast.py" "${args[@]}" "$target" --seed "$seed" --arm "$mode"
    if [[ "$mode-$seed" == contrast-7069 ]]; then
        cmp "$target/index.json" "$src/results/v5/index.json"
        python3 "$src/test_v5.py" --update "$target"
    fi
fi

#!/usr/bin/env bash
# Run from the repository root after building the shared CPU dependencies.
set -euo pipefail
if [[ "$#" -lt 1 || "$#" -gt 2 ]]; then
    echo "bash studies/intervals/rewire.sh WORKDIR [stage]" >&2
    exit 2
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$1"
q="$(realpath "$1")/carry69"
d=studies/intervals
mkdir -p "$q/tmp"
export TMPDIR="$q/tmp"
phase=${2:-all}
case "$phase" in
    all|build|checks|smoke|trial|reports) ;;
    *) echo "unknown stage $phase" >&2; exit 2 ;;
esac
if [[ "$phase" = build || "$phase" = all ]]; then
    for unit in condition rewire
    do
        c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared "$d/$unit.cpp" -o "$q/$unit.so"
    done
fi
if [[ "$phase" = checks || "$phase" = all ]]; then
    python3 -u "$d/rewire.py" "$q/condition.so" "$q/rewire.so"
fi
if [[ "$phase" = smoke || "$phase" = all ]]; then
    python3 -u "$d/rewire_trial.py" "$q" --smoke
fi
if [[ "$phase" = trial || "$phase" = all ]]; then
    python3 -u "$d/rewire_trial.py" "$q"
fi
if [[ "$phase" = reports || "$phase" = all ]]; then
    python3 -u "$d/rewire_report.py" "$q/rewire" --export "$q/rewire-trial.sqlite" \
        --proof --native "$q" --replay 4
    python3 -u "$d/rewire_report.py" "$q/rewire"
fi

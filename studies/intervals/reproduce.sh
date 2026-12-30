#!/usr/bin/env bash
# Run from the repository root in the pinned CPU environment.
# A trusted output directory can be reused to resume interrupted work.
set -euo pipefail
if [[ "$#" -lt 1 || "$#" -gt 2 ]]; then
    echo "bash studies/intervals/reproduce.sh WORKDIR [stage]" >&2
    exit 2
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$1"
work=$(realpath "$1")
q="$work/carry69"
d=studies/intervals
book=studies/microcode/banks52.json.gz
mkdir -p "$q/tmp"
export TMPDIR="$q/tmp"
phase=${2:-all}
case "$phase" in
    all|build|checks|fixed-data|fixed-fit|fixed-trial|block-data|block-fit|block-trial|journey-data|journey-fit|journey-trial|reports|journey-reports|barrier-data|barrier-rtl|barrier-reports|paired) ;;
    *) echo "unknown stage $phase" >&2; exit 2 ;;
esac
if [[ "$phase" = build || "$phase" = all ]]; then
    make -C studies all
    for part in cubes lanes invent tiles rails weave fabric latent readout arrival; do
        make -C "studies/$part" all
    done
    c++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared "$d/condition.cpp" -o "$q/condition.so"
fi
if [[ "$phase" = checks || "$phase" = all ]]; then
    python3 -u "$d/expectation.py"
    python3 -u "$d/condition.py" "$q/condition.so"
    for check in block_moves switch_barrier block_math block_optimizer portfolio journeys bellman monotone; do
        python3 -u "$d/$check.py"
    done
    python3 -u "$d/structural_paths.py" --check --out "$q/structural.json"
fi
if [[ "$phase" = fixed-data || "$phase" = all ]]; then
    python3 -u "$d/collect_spans.py" "$book" "$q/cohort.sqlite" --part train \
        --start 3200 --end 3456 --limit 11 --rtl 11
fi
if [[ "$phase" = fixed-fit || "$phase" = all ]]; then
    for loss in joint shuffle separate absolute; do
        python3 -u "$d/fit_spans.py" "$q/cohort.sqlite" "$q/$loss" --loss "$loss" --n 256 --epochs 48
    done
    python3 -u "$d/practice.py" "$work/actor66" --epochs 24 --updates 24
    python3 -u "$d/practice.py" "$q/actor" --initial "$work/actor66/best.safetensors" \
        --data "$q/cohort.sqlite" --prices "$q/joint/int8.safetensors" \
        --epochs 36 --updates 32 --validate 12 --lr .0018 --n 256
fi
if [[ "$phase" = fixed-trial || "$phase" = all ]]; then
    python3 -u "$d/carry_trial.py" "$book" "$q" "$q/fixed.sqlite" \
        --start 3584 --end 3712 --rtl_every 8 --native "$q/condition.so"
fi
if [[ "$phase" = block-data || "$phase" = all ]]; then
    python3 -u "$d/collect_blocks.py" "$book" "$q/blocks.sqlite"
fi
if [[ "$phase" = block-fit || "$phase" = all ]]; then
    for model in joint shuffle trace separate; do
        python3 -u "$d/fit_blocks.py" "$q/blocks.sqlite" "$q/block-$model" --loss "$model"
    done
    python3 -u "$d/portfolio_mean.py" "$q/blocks.sqlite" "$q/portfolio-means.json"
    for model in set shuffle individual unary; do
        python3 -u "$d/fit_portfolio.py" "$q/blocks.sqlite" "$q/portfolio-$model" --mode "$model"
    done
fi
if [[ "$phase" = block-trial || "$phase" = all ]]; then
    cache=()
    if [[ -s "$q/fixed.sqlite" ]]; then
        cache=(--cache "$q/fixed.sqlite")
    fi
    python3 -u "$d/block_trial.py" "$book" "$q" "$q/block-trial.sqlite" \
        --start 3584 --end 3712 --rtl_every 15 "${cache[@]}"
fi
if [[ "$phase" = journey-data || "$phase" = all ]]; then
    python3 -u "$d/collect_journeys.py" "$book" "$q/journeys.sqlite" --cache "$q/blocks.sqlite"
fi
if [[ "$phase" = journey-fit || "$phase" = all ]]; then
    python3 -u "$d/fit_bellman.py" "$q/journeys.sqlite" "$q"
fi
if [[ "$phase" = journey-trial || "$phase" = all ]]; then
    python3 -u "$d/journey_trial.py" "$book" "$q" "$q/journey-trial.sqlite" \
        --start 3712 --end 3800 --rtl_every 19
fi
if [[ "$phase" = reports || "$phase" = all ]]; then
    python3 -u "$d/carry_training.py" "$q" --out "$q/report"
    python3 -u "$d/carry_report.py" "$q/fixed.sqlite" --out "$q/report/fixed"
    python3 -u "$d/block_report.py" "$q/block-trial.sqlite" --out "$q/report/grouped"
    python3 -u "$d/portable_writer.py" pack "$q" "$q/writer-grouped" --kind grouped
    python3 -u "$d/export_results.py" "$q" "$q/release"
    python3 -u "$d/audit_results.py" "$q/release" --proof --replay 2 --native "$q/condition.so"
fi
if [[ "$phase" = journey-reports || "$phase" = all ]]; then
    python3 -u "$d/journey_report.py" "$q/journey-trial.sqlite" --out "$q/report/journeys"
    python3 -u "$d/portable_writer.py" pack "$q" "$q/writer-delayed" --kind delayed
    python3 -u "$d/export_results.py" "$q" "$q/returns" --delayed
    python3 -u "$d/audit_journeys.py" "$q/returns" --proof --policy
fi
if [[ "$phase" = barrier-data || "$phase" = all ]]; then
    python3 -u "$d/collect_barriers.py" "$q/barriers.sqlite" --book "$book"
fi
if [[ "$phase" = barrier-rtl || "$phase" = all ]]; then
    python3 -u "$d/collect_barriers.py" "$q/barriers.sqlite" --book "$book" --rtl
fi
if [[ "$phase" = barrier-reports || "$phase" = all ]]; then
    python3 -u "$d/barrier_report.py" "$q/barriers" "$q/returns/labels/journeys.json.gz" \
        --export "$q/barriers.sqlite" --proof
    python3 -u "$d/barrier_report.py" "$q/barriers" "$q/returns/labels/journeys.json.gz"
fi
if [[ "$phase" = paired || "$phase" = all ]]; then
    python3 -u "$d/paired_controls.py" "$q" --write "$q/paired.json"
fi

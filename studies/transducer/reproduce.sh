#!/usr/bin/env bash
set -euo pipefail
test "$#" = 1 || { echo "usage: bash studies/transducer/reproduce.sh OUTPUT" >&2; exit 2; }
mkdir -p "$1"
t=$(realpath "$1")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
make -C studies/transducer check
python3 studies/transducer/machines.py "$t/manifest.json.gz"
python3 studies/transducer/oracle.py "$t/manifest.json.gz" "$t/teacher.sqlite"
python3 studies/transducer/pullback.py "$t/manifest.json.gz" "$t/inputs.sqlite"
python3 studies/transducer/fit_coordinates.py "$t/manifest.json.gz" "$t/inputs.sqlite" "$t/teacher.sqlite" "$t/first41future" --train 192 --valid 64 --epochs 8 --every 4 --lesson future
python3 studies/transducer/fit_coordinates.py "$t/manifest.json.gz" "$t/inputs.sqlite" "$t/teacher.sqlite" "$t/first41now" --train 192 --valid 64 --epochs 8 --every 4 --lesson now
python3 studies/transducer/fit_coordinates.py "$t/manifest.json.gz" "$t/inputs.sqlite" "$t/teacher.sqlite" "$t/first41prefix" --train 192 --valid 64 --epochs 8 --every 4 --lesson prefix
python3 studies/transducer/fit_coordinates.py "$t/manifest.json.gz" "$t/inputs.sqlite" "$t/teacher.sqlite" "$t/first41shuffled" --train 192 --valid 64 --epochs 8 --every 4 --lesson shuffled
python3 studies/transducer/fit_coordinates.py "$t/manifest.json.gz" "$t/inputs.sqlite" "$t/teacher.sqlite" "$t/first41local" --train 192 --valid 64 --epochs 8 --every 4 --mode local
python3 studies/transducer/fit_coordinates.py "$t/manifest.json.gz" "$t/inputs.sqlite" "$t/teacher.sqlite" "$t/first41forward" --train 192 --valid 64 --epochs 8 --every 4 --mode forward
python3 studies/transducer/fit_coordinates.py "$t/manifest.json.gz" "$t/inputs.sqlite" "$t/teacher.sqlite" "$t/first41uncoupled" --train 192 --valid 64 --epochs 8 --every 4 --mode uncoupled
python3 studies/transducer/endprice.py "$t/manifest.json.gz" "$t/inputs.sqlite" "$t/teacher.sqlite" "$t/end42" --epochs 10 --train 384 --valid 64
python3 studies/transducer/fit_coordinates.py "$t/manifest.json.gz" "$t/inputs.sqlite" "$t/teacher.sqlite" "$t/medium42" --train 2048 --epochs 16 --every 8 --depth 3 --width 48
python3 studies/transducer/fit_coordinates.py "$t/manifest.json.gz" "$t/inputs.sqlite" "$t/teacher.sqlite" "$t/medium42now" --train 2048 --epochs 16 --every 8 --depth 3 --width 48 --lesson now
python3 studies/transducer/transfer.py "$t/transfer45.sqlite" --book "$t/manifest.json.gz" --weights "$t"
python3 studies/transducer/evaluate_states.py "$t/manifest.json.gz" "$t/dev42.sqlite" --model future="$t/first41future/last.safetensors" init="$t/first41future/initial.safetensors" now="$t/first41now/last.safetensors" local="$t/first41local/last.safetensors" shuffled="$t/first41shuffled/last.safetensors" --classic --widths 32 --end 64 --measure
python3 studies/transducer/measure_supply.py "$t/manifest.json.gz" "$t/paid43.sqlite" --model future="$t/first41future/last.safetensors" init="$t/first41future/initial.safetensors" now="$t/first41now/last.safetensors" local="$t/first41local/last.safetensors" shuffled="$t/first41shuffled/last.safetensors" tail="$t/end42/last.safetensors"
python3 studies/transducer/measure_supply.py "$t/manifest.json.gz" "$t/mid44.sqlite" --model future="$t/medium42/last.safetensors" int8="$t/medium42/int8.safetensors" init="$t/medium42/initial.safetensors" compact="$t/first41future/last.safetensors" tail="$t/end42/last.safetensors" --end 250
python3 studies/transducer/release.py --compare "$t" --graphs --panels dev42 paid43 mid44
python3 studies/transducer/transfer.py "$t/transfer45.sqlite" --book "$t/manifest.json.gz" --weights "$t" --replay

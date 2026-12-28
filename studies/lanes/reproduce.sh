#!/usr/bin/env bash
# Run from repository root. No externally sourced processor files are read.
set -euo pipefail
test "$#" = 1 || { echo "usage: bash studies/lanes/reproduce.sh OUTPUT" >&2; exit 2; }
mkdir -p "$1"
t=$(realpath "$1")
mkdir -p "$t"/{transducer,cubes,lanes}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
make -C studies/cubes check
make -C studies/lanes
python3 studies/relay/check_relay.py
python3 studies/relay/check_forest.py
python3 studies/lanes/treecheck.py
python3 studies/transducer/machines.py "$t/transducer/manifest.json.gz"
python3 studies/cubes/buses.py "$t/transducer/manifest.json.gz" "$t/cubes/buses.json.gz"
python3 studies/cubes/components.py "$t/cubes/buses.json.gz" "$t/cubes/mixed43.sqlite"
python3 studies/cubes/projection.py "$t/cubes/buses.json.gz" "$t/cubes/mixed43.sqlite" "$t/cubes/features43.sqlite"
python3 studies/lanes/fabricbook.py "$t/lanes/parents45.json.gz"
python3 studies/lanes/exhaust.py "$t/lanes/parents45.json.gz" "$t/lanes/exact45.sqlite"
python3 studies/lanes/moments.py "$t/lanes/parents45.json.gz" "$t/lanes/exact45.sqlite" "$t/lanes/features45.sqlite"
python3 studies/lanes/context_value.py "$t/lanes/parents45.json.gz" "$t/lanes/exact45.sqlite" "$t/lanes/context45.sqlite"
python3 studies/lanes/stress.py "$t/lanes/parents45.json.gz" "$t/lanes/wide45.json.gz"
python3 studies/cubes/fit_pairs.py "$t/cubes/buses.json.gz" "$t/cubes/features43.sqlite" "$t/cubes/scale43611future" --seed 611 --epochs 18 --layers 3 --width 48 --lesson future
python3 studies/cubes/fit_pairs.py "$t/cubes/buses.json.gz" "$t/cubes/features43.sqlite" "$t/cubes/scale43611greedy" --seed 611 --epochs 18 --layers 3 --width 48 --lesson greedy
python3 studies/cubes/fit_pairs.py "$t/cubes/buses.json.gz" "$t/cubes/features43.sqlite" "$t/cubes/scale43611local" --seed 611 --epochs 18 --layers 3 --width 48 --view local
python3 studies/cubes/fit_pairs.py "$t/cubes/buses.json.gz" "$t/cubes/features43.sqlite" "$t/cubes/scale43611shuffled" --seed 611 --epochs 18 --layers 3 --width 48 --lesson shuffled
python3 studies/cubes/fit_pairs.py "$t/cubes/buses.json.gz" "$t/cubes/features43.sqlite" "$t/cubes/scale43611imitation" --seed 611 --epochs 18 --layers 3 --width 48 --lesson imitation
python3 studies/cubes/fit_pairs.py "$t/cubes/buses.json.gz" "$t/cubes/features43.sqlite" "$t/cubes/scale43907future" --seed 907 --epochs 18 --layers 3 --width 48 --lesson future
python3 studies/cubes/fit_pairs.py "$t/cubes/buses.json.gz" "$t/cubes/features43.sqlite" "$t/cubes/scale431279future" --seed 1279 --epochs 18 --layers 3 --width 48 --lesson future
python3 studies/lanes/fit_spin.py "$t/lanes/parents45.json.gz" "$t/lanes/features45.sqlite" "$t/lanes/net45" --train 1024 --epochs 10 --width 32 --depth 2 --latent 4
python3 studies/lanes/fit_spin.py "$t/lanes/parents45.json.gz" "$t/lanes/features45.sqlite" "$t/lanes/quad45" --train 1024 --epochs 10 --width 32 --depth 2 --latent 0
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/peek45whole" --epochs 12 --train 768 --width 32
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/peek45pair" --epochs 12 --train 768 --width 32 --latent 0
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/peek45inside" --epochs 12 --train 768 --width 32 --lesson inside
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/peek45outer" --epochs 12 --train 768 --width 32 --direction outer
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/peek45inner" --epochs 12 --train 768 --width 32 --direction inner
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/peek45imitation" --epochs 12 --train 768 --width 32 --lesson imitate
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/peek45shuffled" --epochs 12 --train 768 --width 32 --lesson shuffled
python3 studies/lanes/fit_spin.py "$t/lanes/parents45.json.gz" "$t/lanes/features45.sqlite" "$t/lanes/train45full" --epochs 18
python3 studies/lanes/fit_spin.py "$t/lanes/parents45.json.gz" "$t/lanes/features45.sqlite" "$t/lanes/train45pair" --epochs 18 --latent 0
python3 studies/lanes/fit_spin.py "$t/lanes/parents45.json.gz" "$t/lanes/features45.sqlite" "$t/lanes/train45scramble" --epochs 18 --lesson shuffled
python3 studies/lanes/fit_spin.py "$t/lanes/parents45.json.gz" "$t/lanes/features45.sqlite" "$t/lanes/train45plain" --epochs 18 --depth 0
python3 studies/lanes/fit_spin.py "$t/lanes/parents45.json.gz" "$t/lanes/features45.sqlite" "$t/lanes/train45imitate" --epochs 18 --lesson imitate
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/ctx45431joint" --epochs 22 --width 48 --train 6144 --seed 431
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/ctx45431two" --epochs 22 --width 48 --train 6144 --seed 431 --latent 0
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/ctx45431inner" --epochs 22 --width 48 --train 6144 --seed 431 --direction inner
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/ctx45431local" --epochs 22 --width 48 --train 6144 --seed 431 --lesson inside
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/ctx45431imit" --epochs 22 --width 48 --train 6144 --seed 431 --lesson imitate
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/ctx45431shuf" --epochs 22 --width 48 --train 6144 --seed 431 --lesson shuffled
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/ctx45431outer" --epochs 22 --width 48 --train 6144 --seed 431 --direction outer
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/ctx45431plain" --epochs 22 --width 48 --train 6144 --seed 431 --depth 0
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/ctx45751joint" --epochs 22 --width 48 --train 6144 --seed 751
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/ctx45751two" --epochs 22 --width 48 --train 6144 --seed 751 --latent 0
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/ctx451621joint" --epochs 22 --width 48 --train 6144 --seed 1621
python3 studies/lanes/surround.py "$t/lanes/parents45.json.gz" "$t/lanes/context45.sqlite" "$t/lanes/ctx451621two" --epochs 22 --width 48 --train 6144 --seed 1621 --latent 0
python3 studies/cubes/exercise.py "$t/cubes/buses.json.gz" "$t/cubes/medium45.sqlite" --model joint="$t/cubes/scale43611future/last.safetensors" int8="$t/cubes/scale43611future/int8.safetensors" cold="$t/cubes/scale43611future/initial.safetensors" local="$t/cubes/scale43611local/last.safetensors" --classic --slots 16 --limit 190 --measure
python3 studies/lanes/factorial.py "$t/lanes/parents45.json.gz" "$t/lanes/exact45.sqlite" "$t/lanes/area45.sqlite" --end 1536
python3 studies/lanes/factorial.py "$t/lanes/parents45.json.gz" "$t/lanes/exact45.sqlite" "$t/lanes/area45.sqlite" --fold selection --end 288
python3 studies/lanes/compare.py "$t/lanes/parents45.json.gz" "$t/lanes/pay45peek.sqlite" --model pair="$t/lanes/peek45pair/last.safetensors" whole="$t/lanes/peek45whole/last.safetensors" basic="$t/lanes/quad45/last.safetensors" empty="$t/lanes/peek45pair/initial.safetensors" int8="$t/lanes/peek45pair/int8.safetensors" --width 1 4 --measure
python3 studies/lanes/widen.py "$t/lanes/wide45.json.gz" "$t/lanes/grow45.sqlite" --pool --model pair="$t/lanes/peek45pair/last.safetensors" whole="$t/lanes/peek45whole/last.safetensors" empty="$t/lanes/peek45pair/initial.safetensors"
python3 studies/word_models.py --compare "$t"
python3 studies/word_receipts.py --compare "$t"

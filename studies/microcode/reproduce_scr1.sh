#!/usr/bin/env bash
# CPU development study. Inputs must be reconstructed in a separate directory.
set -euo pipefail
test "$#" = 3 || { echo "usage: bash studies/microcode/reproduce_scr1.sh INPUTS ROUTING OUTPUT" >&2; exit 2; }
inputs=$(realpath "$1")
platform=$(realpath "$2")
mkdir -p "$3"
p=$(realpath "$3")
mkdir -p "$p"/{invent,weave,microcode,rotation}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
make -C studies all
for d in cubes lanes invent tiles rails weave; do make -C "studies/$d"; done
id=scr1_pipe_ialu
src="$inputs/designs/$id.v"
echo "a7f676883e671fb72f2867ed54d8b1dbebcb6e613d0099480424d768ea070680  $src" | sha256sum --check
python3 studies/microcode/optimizer.py "$src" "$id" "$p/microcode/cliscr52" --nangate45-2ns --benchmark
python3 studies/microcode/optimizer.py "$src" "$id" "$p/microcode/rescr52" --nangate45-2ns --benchmark --replay "$p/microcode/cliscr52"
cmp "$p/microcode/cliscr52/result.v" "$p/microcode/rescr52/result.v"
# Rerun the development searches and paired physical experiments using their own verification path.
python3 -u studies/invent/challenge.py "$inputs" "$platform" "$p/invent/controls48" --only scr1_pipe_ialu --side 80 --tag empty.0.separate.bk.mux
python3 -u studies/weave/processor.py "$inputs" "$p/weave/standard50" --only scr1_pipe_ialu --map
python3 -u studies/weave/pursuit.py "$inputs" "$p/weave/prime50" --model future=future@"studies/weave/results/val50joint/int8.safetensors" immediate=proxy@"studies/weave/results/val50joint/int8.safetensors" map=mapping@"studies/weave/results/val50joint/int8.safetensors" mix=mixed@"studies/weave/results/val50joint/int8.safetensors" out=future@"studies/weave/results/val50no-feedback/int8.safetensors" surprise=proxy@"studies/weave/results/val50shuffled/int8.safetensors" cold=future@"studies/weave/results/val50joint/initial.safetensors" --map --only scr1_pipe_ialu --controls catalogue scalars floor
python3 -u studies/rotation/processor_shift.py "$inputs" "$p/weave/prime50" "$p/rotation/mix51b" --only scr1_pipe_ialu --map --trees bk linear --programs low3 high3 low4 high4
python3 -u studies/weave/silicon_check.py "$inputs" "$platform" "$p/weave/standard50" "$p/invent/controls48" "$p/weave/scr50first" --only scr1_pipe_ialu --tag steady.greedy.0.linear.mux.solo --original empty.0.separate.bk.mux --side 80 --reference abc
python3 -u studies/rotation/route_mix.py "$inputs" "$platform" "$p/rotation/mix51b" "$p/invent/controls48" "$p/rotation/scr52hi" --only scr1_pipe_ialu --tag map.high3.bk --original empty.0.separate.bk.mux --side 80 --reference abc
python3 -u studies/microcode/overhead.py "$inputs" "$platform" "$p/rotation/mix51b" "$p/rotation/scr52hi" "$p/microcode/extra52hi.json" --only scr1_pipe_ialu --tag map.high3.bk --motion
python3 -u studies/microcode/overhead.py "$inputs" "$platform" "$p/weave/standard50" "$p/weave/scr50first" "$p/microcode/extra52fixed.json" --only scr1_pipe_ialu --tag steady.greedy.0.linear.mux.solo
python3 studies/microcode/check_scr1.py --compare "$p"

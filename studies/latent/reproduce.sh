#!/usr/bin/env bash
# Run from the repository root. Reconstruct the fixed independent roster first.
set -euo pipefail
test "$#" = 3 || { echo "usage: bash studies/latent/reproduce.sh ADDITIONAL ROUTING OUTPUT" >&2; exit 2; }
inputs=$(realpath "$1")
platform=$(realpath "$2")
mkdir -p "$3"
p=$(realpath "$3")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$p/latent"
echo "28d87c5169a420739178a6e0c96cd6fb365add08334f4d2e12bcc96705c09b12  $inputs/inputs/extra01_a23_alu.v" | sha256sum --check
echo "9709f61c1b6d77458e5ed06b0374a7fb56d9e6d60e7e27708e55a366f5430f2c  $inputs/inputs/extra03_rvx_core_alu.v" | sha256sum --check
for d in . cubes lanes invent tiles rails weave fabric latent; do make -C "studies/$d" all; done
python3 studies/latent/check_layouts.py
python3 -u studies/latent/joint_flags.py "$inputs" "$p/latent/am56carry" --only extra01_a23_alu --map
python3 -u studies/latent/adapt_word.py "$inputs" "$p/latent/rvx55" --only extra03_rvx_core_alu --motions high3 reverse --map
python3 -u studies/latent/replay_words.py "$inputs" "$platform" "$p/latent/am56carry" "$p/latent/arm56route" --only extra01_a23_alu --tag static.bk --side 68 --flags
python3 -u studies/latent/replay_words.py "$inputs" "$platform" "$p/latent/am56carry" "$p/latent/arm56dual" --only extra01_a23_alu --tag suppress.bk --side 68 --flags
python3 -u studies/latent/replay_words.py "$inputs" "$platform" "$p/latent/rvx55" "$p/latent/rvx56route" --only extra03_rvx_core_alu --tag steady.static.bk.high3 --side 74
python3 -u studies/latent/replay_defined.py "$inputs" "$platform" "$p/latent/rvx55" "$p/latent/rvx56recover" "$p/latent/rvx56route" --only extra03_rvx_core_alu --tag steady.static.bk.high3 --side 74
python3 studies/latent/check_layouts.py --compare "$p/latent"

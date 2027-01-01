#!/usr/bin/env bash
# Reconstruct the trained seed-10861 processor store from a synthetic roster.
# Run in a clean source tree using the frozen Python and EDA toolchain.
# Argument 1 is sealed257.json, 2 is writable scratch, 3 is public output.
# Optional argument 4 "reuse" only packages and tests existing trained runs.
set -euo pipefail
if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
    printf '%s\n' 'Expected sealed257.json, scratch, public output and optional reuse' >&2
    exit 2
fi
roster="$(realpath -e "$1")"
mkdir -p "$2" "$3"
d="$(realpath -e "$2")"
out="$(realpath -e "$3")"
mode="${4:-train}"
test "$mode" = train || test "$mode" = reuse
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
logs="$d/closed/log"
mkdir -p "$logs" "$d/closed"
step() {
    local label="$1"
    shift
    python3 -u "$@" 2>&1 | tee "$logs/closed_$label"
}
root=2837cb28d6cb8b8630873b3cd64b209ca6f180b32ae7201a3afa37271772a792
decoded=a540afa5df2254d952e2114454571f089c5ea99a686a4fbd2faf7f9de78fe0dd
manifest=b5ea199366b9e1e3fd665e0b4a284113886d9a26585a6574f50fb5bcb0fb5789
test "$(sha256sum "$roster" | cut -d' ' -f1)" = "$root"
test "$(sha256sum "$LIB" | cut -d' ' -f1)" = 8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1
make -j1 -C ../forest _cost.so _cutmap.so
make -j1 _exchange.so
if [ "$mode" = train ]; then
    # Both label definitions cover identical fit-only moves.
    step train_labels enclose.py "$roster" "$d/d262fit.sqlite" --local "$d/l262fit.sqlite" \
        --fold fit --batch 8 --identity "$root"
    step train_tree closed_tree.py "$roster" "$d/closed" --fold fit \
        --local "$d/l262fit.sqlite" --decoded "$d/d262fit.sqlite" --rebuild
    step train_edges action_data.py "$d/d262fit.sqlite" "$d/closed/dfit" \
        --identity "$decoded" --block 64 --audit
    step train_editor editor_fit.py "$d/closed/dfit" "$d/closed/dwriters" \
        --modes late --seeds 10861 --epochs 12
    step train_nodes closed_quotient.py "$d/closed" "$d/closed/quota" --fold fit
    step train_mapper closed_potential.py "$d/closed" "$d/closed/quota" \
        "$d/closed/quotient_models" --modes decoded --seeds 10861 --epochs 12
fi
step train_store closed_packet.py "$d/closed" "$d/closed/store-10861" --seed 10861
test "$(sha256sum "$d/closed/store-10861/manifest.json" | cut -d' ' -f1)" = "$manifest"
step train_release closed_release.py "$out" --training "$d/closed" \
    --store "$d/closed/store-10861" --manifest "$manifest"
step train_check closed_release.py "$out" --check "$(sha256sum "$out/release.json" | cut -d' ' -f1)"
step train_test closed_packet_test.py "$out" --modes mapper editor cut global --sat --challenge --cli \
    --receipt "$logs/closed_train_test.json"


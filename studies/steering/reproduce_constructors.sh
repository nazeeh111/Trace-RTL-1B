#!/bin/bash
# From the repository root. Use a private scratch directory.
set -eu -o pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=studies/steering
mkdir -p "$1"
out=$(realpath "$1")
book="$root/results/manifest.json.gz"
make -C studies
python3 "$root"/tablegen.py "$book"
python3 "$root"/evidence.py --out "$out/sequences.sqlite"
python3 "$root"/address.py "$book" "$out/address.sqlite" --part train
python3 "$root"/address.py "$book" "$out/address.sqlite" --part selection
python3 "$root"/train_address.py "$book" "$out/address.sqlite" "$out/addrtest29" --count 144 --val 96 --epochs 6 --until 2
python3 "$root"/train_address.py "$book" "$out/address.sqlite" "$out/addrtest29" --count 144 --val 96 --epochs 6
python3 "$root"/train_address.py "$book" "$out/address.sqlite" "$out/addrcontrol29" --count 144 --val 96 --epochs 6
python3 "$root"/train_address.py "$book" "$out/address.sqlite" "$out/codefirst29" --count 384 --epochs 18 --width 32 --target initial
python3 "$root"/train_address.py "$book" "$out/address.sqlite" "$out/codemask29" --count 384 --epochs 18 --width 32 --target shuffled
python3 "$root"/train_address.py "$book" "$out/address.sqlite" "$out/codemsg29" --count 384 --epochs 18 --width 32
python3 "$root"/train_address.py "$book" "$out/address.sqlite" "$out/codepoint29" --count 384 --epochs 18 --width 32 --layers 0
python3 "$root"/train_address.py "$book" "$out/address.sqlite" "$out/codepos29" --count 384 --epochs 18 --width 32 --blind
python3 "$root"/scramble.py "$book" "$out/scramble.sqlite"
python3 "$root"/address_pretext.py "$book" "$out/address.sqlite" "$out/scramble.sqlite" "$out/baselinephase29" --phase --repeats
python3 "$root"/address_pretext.py "$book" "$out/address.sqlite" "$out/scramble.sqlite" "$out/phase29" --phase
python3 "$root"/address_pretext.py "$book" "$out/address.sqlite" "$out/scramble.sqlite" "$out/blindphase29" --phase --blind
python3 "$root"/address_pretext.py "$book" "$out/address.sqlite" "$out/scramble.sqlite" "$out/repeat29" --pair 0 --repeats
python3 "$root"/address_pretext.py "$book" "$out/address.sqlite" "$out/scramble.sqlite" "$out/anchored29" --pair 0
python3 "$root"/pretrain_links.py "$book" "$out/hidden30" --count 160 --val 48 --epochs 4 --until 2
python3 "$root"/pretrain_links.py "$book" "$out/hidden30" --count 160 --val 48 --epochs 4
python3 "$root"/pretrain_links.py "$book" "$out/copyhidden30" --count 160 --val 48 --epochs 4
python3 "$root"/pretrain_links.py "$book" "$out/allhidden30" --count 1392
python3 "$root"/pretrain_links.py "$book" "$out/nocontext30" --count 1392 --rounds 0
python3 "$root"/pretrain_links.py "$book" "$out/noedges30" --count 1392 --blind
python3 "$root"/pretrain_links.py "$book" "$out/noorder30" --count 1392 --shuffle
python3 "$root"/woven_search.py "$book" "$out/switch30.json.gz" net="$out/hidden30/int8.safetensors" init="$out/hidden30/initial.safetensors" --limit 48
python3 "$root"/inventory.py "$book" "$out/sequences.sqlite" "$out/inventory.sqlite"
python3 "$root"/train_cell_model.py "$book" "$out/inventory.sqlite" "$out/sumcheck30" --count 96 --epochs 6
python3 "$root"/train_cell_model.py "$book" "$out/inventory.sqlite" "$out/sumfull30"
python3 "$root"/train_cell_model.py "$book" "$out/inventory.sqlite" "$out/sumsham30" --shuffle
python3 "$root"/train_cell_model.py "$book" "$out/inventory.sqlite" "$out/sumstats30" --counts-only
python3 "$root"/swap_search.py "$book" "$out/swap_search.sqlite" --part train
python3 "$root"/swap_search.py "$book" "$out/swap_search.sqlite" --part selection
python3 "$root"/barriers.py "$book" "$out/barriers.sqlite" "$out/barriers.json.gz"
python3 "$root"/train_transport.py "$book" "$out/swap_search.sqlite" "$out/valtra30" --count 96 --val 48 --epochs 5
python3 "$root"/train_transport.py "$book" "$out/swap_search.sqlite" "$out/fulltra30"
python3 "$root"/train_transport.py "$book" "$out/swap_search.sqlite" "$out/nowtra30" --teacher layer
python3 "$root"/train_transport.py "$book" "$out/swap_search.sqlite" "$out/freetra30" --teacher free
python3 "$root"/train_transport.py "$book" "$out/swap_search.sqlite" "$out/shamtra30" --teacher shuffled
python3 "$root"/train_transport.py "$book" "$out/swap_search.sqlite" "$out/blindtra30" --mode blind
python3 "$root"/train_transport.py "$book" "$out/swap_search.sqlite" "$out/localtra30" --layers 0
python3 "$root"/train_transport.py "$book" "$out/swap_search.sqlite" "$out/signaltra30" --mode signal
python3 "$root"/discoveries.py "$book" "$out/swap_search.sqlite" "$out/fulltra30" "$out/show31.json.gz"
python3 "$root"/relink.py "$book" "$out/relink31.sqlite" --model full="$out/fulltra30/int8.safetensors" init="$out/fulltra30/initial.safetensors" --link self="$out/allhidden30/int8.safetensors" --cache studies/steering/results/search.json.gz --out "$out/relink31.json.gz"
python3 "$root"/train_analog.py "$book" "$out/ac31" --count 128 --views 1 --epochs 4
python3 "$root"/train_analog.py "$book" "$out/analog31"
python3 "$root"/train_analog.py "$book" "$out/alocal31" --ablation local
python3 "$root"/train_analog.py "$book" "$out/ashuffle31" --shuffle
python3 "$root"/train_analog.py "$book" "$out/acount31" --ablation counts
python3 "$root"/train_analog.py "$book" "$out/asmall31" --depth 0
python3 "$root"/exemption.py "$book" "$out/atestfull31.sqlite" --model full="$out/analog31/int8.safetensors" initial="$out/analog31/initial.safetensors" --cache studies/steering/results/search.json.gz --measure --out "$out/atestfull31.json.gz"
python3 studies/audits/constructor_check.py --weights --reproduced "$out"


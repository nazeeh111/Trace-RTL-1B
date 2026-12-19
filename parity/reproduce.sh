#!/bin/sh
# Run from parity/ in a disposable checkout. Existing complete .state files resume.
set -eu
export OPENBLAS_NUM_THREADS=1
data=$1
mkdir -p "$data"
sh build.sh
for i in 1 2 3 4; do
  ( if ! test -s "$data/$i.bin"; then
      ./teacher "$i" 12000 "$data/$i.part" && mv "$data/$i.part" "$data/$i.bin"
    fi ) &
done
wait
for s in linear_11 local_11 full_11 full_23 full_37; do
    python3 learn.py "$data" "${s%_*}" "${s#*_}" 12
done
python3 intervene.py

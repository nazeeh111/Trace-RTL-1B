#!/bin/sh
set -eu
mkdir -p "$1"
for i in 1 2 3 4; do
  ( if ! test -s "$1/$i.bin"; then
     ./teacher "$((i+100))" 24000 "$1/$i.part" wide && mv "$1/$i.part" "$1/$i.bin"
    fi ) &
done
wait
python3 learn.py "$1" wide 11 10

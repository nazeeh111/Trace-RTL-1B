#!/bin/sh
# Run inside a fresh data directory.
set -eu
base=https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/fc0dd4c957424d16dc6dfe28e8f4ab47b42ee611/flow/platforms/nangate45
curl -fsSL "$base/lib/NangateOpenCellLibrary_typical.lib" -o cells.lib
for f in NangateOpenCellLibrary.tech.lef NangateOpenCellLibrary.macro.lef; do
  curl -fsSL "$base/lef/$f" -o "$f"
done
sha256sum -c <<'SUMS'
8d540a4d4cf6d09d27c87ad067857a9c0c2eeb023ab7a56e058cd3113db4e9b1  cells.lib
834a79295054cd4209178d1bade67c353863c47bb4b3c22ee38b862b7cec37f2  NangateOpenCellLibrary.tech.lef
840b01e500826096d1edcc752350834da647fdbf360798f243f8122b52b357c3  NangateOpenCellLibrary.macro.lef
SUMS

#!/bin/sh
# Run in a fresh data directory outside the repository.
set -eu
base=https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/fc0dd4c957424d16dc6dfe28e8f4ab47b42ee611/flow/platforms/nangate45
curl -fsSL "$base/lib/NangateOpenCellLibrary_typical.lib" -o cells.lib
for f in NangateOpenCellLibrary.tech.lef NangateOpenCellLibrary.macro.lef; do
  curl -fsSL "$base/lef/$f" -o "$f"
done
curl -fsSL https://codeload.github.com/hkust-zhiyao/RTL-OPT/tar.gz/25e4bbe052f02fde7f34eb8c3e37a7656e7dce20 -o rtl.tar.gz
curl -fsSL https://codeload.github.com/YosysHQ/yosys/tar.gz/refs/tags/yosys-0.33 -o yosys.tar.gz
tar xzf rtl.tar.gz --wildcards "*/benchmark/*" "*/LICENSE"
tar xzf yosys.tar.gz --wildcards "*/tests/simple/*.v" "*/COPYING"

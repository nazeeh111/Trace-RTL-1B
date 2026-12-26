#!/bin/bash
# From the project root, bash studies/steering/reproduce.sh <scratch> [build]
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=studies/steering
mkdir -p "$1"
out=$(realpath "$1")
book="$root/results/manifest.json.gz"
make -C studies steering/_steer.so steering/_factors.so steering/_extract.so
python3 "$root"/tablegen.py "$book"
if [[ ${2:-} == build ]]; then
  python3 "$root"/oracle.py "$book" "$out/routingdp.sqlite"
  python3 "$root"/apprentice.py "$book" "$out/routingdp.sqlite" "$out/check" --count 192 --epochs 6
  python3 "$root"/apprentice.py "$book" "$out/routingdp.sqlite" "$out/graph28"
  python3 "$root"/apprentice.py "$book" "$out/routingdp.sqlite" "$out/unary28" --rounds 0
  python3 "$root"/apprentice.py "$book" "$out/routingdp.sqlite" "$out/mask28" --mask
  python3 "$root"/apprentice.py "$book" "$out/routingdp.sqlite" "$out/null28" --shuffle
  python3 "$root"/collect_bus.py "$book" "$out/seeds.sqlite" --part selection
  python3 "$root"/collect_bus.py "$book" "$out/seeds.sqlite" --lanes 3 --lane 0
  python3 "$root"/collect_bus.py "$book" "$out/seeds.sqlite" --lanes 3 --lane 1
  python3 "$root"/collect_bus.py "$book" "$out/seeds.sqlite" --lanes 3 --lane 2
  python3 "$root"/rival.py "$book" "$out/rival.sqlite" "$out/routingdp.sqlite" "$out/seeds.sqlite" --limit 300
  python3 "$root"/rival.py "$book" "$out/rival.sqlite" "$out/routingdp.sqlite" "$out/seeds.sqlite" --limit 48 --part selection
  python3 "$root"/adjust.py "$book" "$out/seeds.sqlite" "$out/graph28/best.safetensors" "$out/tunearea28" --mode area
  python3 "$root"/adjust.py "$book" "$out/seeds.sqlite" "$out/graph28/best.safetensors" "$out/tuneprice28" --mode price
  python3 "$root"/adjust.py "$book" "$out/seeds.sqlite" "$out/graph28/best.safetensors" "$out/tuneshuffle28" --mode shuffle
  python3 "$root"/intervene.py "$book" "$out/interventions.sqlite" "$out/tunearea28/int8.safetensors" --limit 720
  python3 "$root"/intervene.py "$book" "$out/interventions.sqlite" "$out/tunearea28/int8.safetensors" --part selection
  python3 "$root"/sequence_data.py "$book" "$out/sequences.sqlite" "$out/seeds.sqlite" --rivals "$out/rival.sqlite" --rollouts "$out/interventions.sqlite" --actor "$out/tunearea28/int8.safetensors"
else
  python3 "$root"/evidence.py --out "$out/sequences.sqlite"
fi
python3 "$root"/recheck.py --db "$out/sequences.sqlite" --replan
python3 "$root"/train_simulator.py "$book" "$out/sequences.sqlite" "$out/rollcheck29" --count 96 --epochs 6
python3 "$root"/train_simulator.py "$book" "$out/sequences.sqlite" "$out/rollcost29"
python3 "$root"/train_simulator.py "$book" "$out/sequences.sqlite" "$out/rolldag29" --structure
python3 "$root"/train_simulator.py "$book" "$out/sequences.sqlite" "$out/rollstatic29" --rounds 0
python3 "$root"/train_simulator.py "$book" "$out/sequences.sqlite" "$out/rollprice29" --contrast 0
python3 "$root"/train_simulator.py "$book" "$out/sequences.sqlite" "$out/rollblind29" --blind
python3 "$root"/train_simulator.py "$book" "$out/sequences.sqlite" "$out/rollsham29" --shuffle
python3 - "$out" <<'PY'
from pathlib import Path
from json import loads
from sys import argv
for source in sorted(Path("studies/steering/results").glob("roll*/report.json")):
    data=loads(source.read_bytes())
    repeat=loads((Path(argv[1])/source.parent.name/source.name).read_bytes())
    for name in ("config","selected","quantized"):
        if data[name]!=repeat[name]:
            raise ValueError("retraining mismatch on "+source.parent.name+" "+name)
    print(source.parent.name,"training replay OK")
PY
if [[ ${2:-} == build ]]; then
  python3 "$root"/discover.py "$book" "$out/disco30.sqlite" --model model="$out/rollcheck29/int8.safetensors" --cache "$out/seeds.sqlite" --rival "$out/rival.sqlite" --limit 48 --report "$out"/early.json.gz
  python3 "$root"/discover.py "$book" "$out/fullplan30.sqlite" --model model="$out/rollcost29/int8.safetensors" --cache "$out/seeds.sqlite" --rival "$out/rival.sqlite" --limit 140 --report "$out"/search.json.gz
fi

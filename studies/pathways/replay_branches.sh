#!/usr/bin/env sh
# Run in a clean checkout. The replay reads only the distributed receipts.
set -eu
cd "$(dirname "$0")"
d=results/branches
python3 -u panel_score.py --replay "$d" --groups 24 --tag b269 ft287_v4 origin321_off \
  --pair ft287_v4/root_network origin321_off/structural_network \
  --pair ft287_v4/root_network origin321_off/uniform_network \
  --pair ft287_v4/root_cut4 origin321_off/structural_cut4 \
  --pair ft287_v4/root_network b269/cover \
  --pair ft287_v4/root_network ft287_v4/structural_network \
  --pair ft287_v4/root_network ft287_v4/uniform_network \
  --pair ft287_v4/root_network ft287_v4/root_cut4 \
  --pair ft287_v4/root_cut4 b269/cover \
  --pair ft287_v4/root_network b269/wide \
  --output "$d/summary.json.gz"
python3 - "$d/summary.json.gz" <<'PY'
import hashlib,gzip,sys
with gzip.open(sys.argv[1]) as f:
    h=hashlib.sha256(f.read()).hexdigest()
if h!='dcf47bb0cfcf8f83da1461eaaaa3cfba88c448c9dbd5ae59d06feadf9a30561e':
    raise ValueError('unexpected aggregate')
print('validated',h)
PY


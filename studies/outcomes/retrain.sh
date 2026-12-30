#!/usr/bin/env bash
# Run from the repository root on the pinned CPU stack. An existing
# workspace must be this run's own checkpoint directory.
set -euo pipefail
p=${1:?supply a private work directory}
stage=${2:-all}
policy=${3:-studies/liveness/results/v3/policy}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$p/liveness" "$p/outcomes" "$p/forest"
case "$stage" in
    restore|labels|updates|estimate|compare|beam|wider|all) ;;
    *) echo 'unknown stage' >&2; exit 2 ;;
esac
if [[ "$stage" == all || "$stage" == restore ]]; then
    if [[ ! -s "$p/liveness/lessons.sqlite" ]]; then
        python3 studies/liveness/archive.py --restore "$p/liveness/lessons.sqlite"
    fi
    python3 studies/liveness/routing_data.py "$p/liveness/lessons.sqlite" "$p/liveness/training55.sqlite"
fi
if [[ "$stage" == all || "$stage" == labels ]]; then
    python3 -u studies/outcomes/proposals.py "$p/liveness/training55.sqlite" "$policy" "$p/outcomes/out79.sqlite" --start 0 --step 24 --stop 1216
    python3 -u studies/outcomes/proposals.py "$p/liveness/training55.sqlite" "$policy" "$p/outcomes/out79.sqlite" --start 8 --step 24 --stop 1216
    python3 -u studies/outcomes/proposals.py "$p/liveness/training55.sqlite" "$policy" "$p/outcomes/out79.sqlite" --start 16 --step 24 --stop 1216
    python3 -u studies/outcomes/peer.py "$p/liveness/training55.sqlite" "$p/outcomes/out79.sqlite" "$p/outcomes/peer83.sqlite" --start 0 --step 16
    python3 -u studies/outcomes/peer.py "$p/liveness/training55.sqlite" "$p/outcomes/out79.sqlite" "$p/outcomes/peer83.sqlite" --start 8 --step 16
    python3 -u studies/outcomes/teaching.py "$p/liveness/training55.sqlite" "$p/outcomes/out79.sqlite" "$p/outcomes/peer83.sqlite" "$p/outcomes/lessons83.sqlite"
fi
if [[ "$stage" == all || "$stage" == updates ]]; then
    python3 -u studies/outcomes/experts.py "$p/outcomes/lessons83.sqlite" "$policy" "$p/outcomes/full87" --end 1024 --arm consequence  --stripes 0 2 4 6 8 10 12 14 16 18 20 22 24 26 28 30 32 34 36
    python3 -u studies/outcomes/experts.py "$p/outcomes/lessons83.sqlite" "$policy" "$p/outcomes/full87" --end 1024 --arm consequence  --stripes 1 3 5 7 9 11 13 15 17 19 21 23 25 27 29 31 33 35 37
    python3 -u studies/outcomes/experts.py "$p/outcomes/lessons83.sqlite" "$policy" "$p/outcomes/full87" --end 1024 --arm consequence  --merge
    python3 -u studies/outcomes/experts.py "$p/outcomes/lessons83.sqlite" "$policy" "$p/outcomes/sft87" --end 1024 --arm behavior  --stripes 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37
    python3 -u studies/outcomes/experts.py "$p/outcomes/lessons83.sqlite" "$policy" "$p/outcomes/sft87" --end 1024 --arm behavior  --merge
    python3 -u studies/outcomes/experts.py "$p/outcomes/lessons83.sqlite" "$policy" "$p/outcomes/scr87" --end 1024 --arm shuffle  --stripes 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37
    python3 -u studies/outcomes/experts.py "$p/outcomes/lessons83.sqlite" "$policy" "$p/outcomes/scr87" --end 1024 --arm shuffle  --merge
    python3 -u studies/outcomes/experts.py "$p/outcomes/lessons83.sqlite" "$policy" "$p/outcomes/cex87" --end 1024 --arm counterexample  --stripes 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37
    python3 -u studies/outcomes/experts.py "$p/outcomes/lessons83.sqlite" "$policy" "$p/outcomes/cex87" --end 1024 --arm counterexample  --merge
    python3 -u studies/outcomes/experts.py "$p/outcomes/lessons83.sqlite" "$policy" "$p/outcomes/imp87" --end 1024 --arm implementation  --stripes 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37
    python3 -u studies/outcomes/experts.py "$p/outcomes/lessons83.sqlite" "$policy" "$p/outcomes/imp87" --end 1024 --arm implementation  --merge
fi
if [[ "$stage" == all || "$stage" == estimate ]]; then
    python3 -u studies/forest/description.py "$p/liveness/training55.sqlite" "$p/outcomes/out79.sqlite" "$p/forest/desc85.safetensors"
    python3 -u studies/forest/critic.py "$p/forest/desc85.safetensors" "$p/forest/crit85" --modes joint --seeds 5131
    python3 -u studies/forest/critic.py "$p/forest/desc85.safetensors" "$p/forest/crit85" --modes joint --seeds 6901 9539
    python3 -u studies/forest/critic.py "$p/forest/desc85.safetensors" "$p/forest/crit85" --modes linear bag shuffled point --seeds 5131
    python3 -u studies/forest/critic.py "$p/forest/desc85.safetensors" "$p/forest/crit85" --modes bag linear shuffled point --seeds 6901 9539
fi
if [[ "$stage" == all || "$stage" == compare ]]; then
    python3 -u studies/outcomes/trial.py run "$p/liveness/training55.sqlite" "$policy" "$p/outcomes/trial79F.sqlite" --arm frozen
    python3 -u studies/outcomes/continued.py run "$p/liveness/training55.sqlite" "$policy" "$p/outcomes/full87" "$p/outcomes/check94M.sqlite"
    python3 -u studies/outcomes/continued.py run "$p/liveness/training55.sqlite" "$policy" "$p/outcomes/sft87" "$p/outcomes/check94S.sqlite"
    python3 -u studies/outcomes/continued.py run "$p/liveness/training55.sqlite" "$policy" "$p/outcomes/scr87" "$p/outcomes/check94B.sqlite"
    python3 -u studies/outcomes/continued.py run "$p/liveness/training55.sqlite" "$policy" "$p/outcomes/cex87" "$p/outcomes/check94C.sqlite"
    python3 -u studies/outcomes/continued.py run "$p/liveness/training55.sqlite" "$policy" "$p/outcomes/imp87" "$p/outcomes/check94I.sqlite"
    python3 -u studies/outcomes/continued.py run "$p/liveness/training55.sqlite" "$policy" "$p/outcomes/full87" "$p/outcomes/check94P.sqlite" --shift
    python3 -u studies/outcomes/continued.py run "$p/liveness/training55.sqlite" "$policy" "$p/outcomes/full87" "$p/outcomes/check94O.sqlite" --scale 0
    python3 -u studies/outcomes/continued.py compare "$p/outcomes/check94M.sqlite" "$p/outcomes/check94S.sqlite" "$p/outcomes/check94B.sqlite" "$p/outcomes/check94C.sqlite" "$p/outcomes/check94I.sqlite" "$p/outcomes/check94P.sqlite" "$p/outcomes/check94O.sqlite" --output "$p/outcomes/compare94.json.gz"
fi
if [[ "$stage" == all || "$stage" == beam ]]; then
    python3 -u studies/outcomes/expanded.py run "$p/liveness/training55.sqlite" "$p/outcomes/wide81B.sqlite"
    python3 -u studies/forest/landscape.py collect "$p/liveness/training55.sqlite" "$p/forest/pool85.sqlite"
    python3 -u studies/forest/landscape.py measure "$p/forest/pool85.sqlite" "$p/forest/price85.sqlite" --stride 3 --shard 0
    python3 -u studies/forest/landscape.py measure "$p/forest/pool85.sqlite" "$p/forest/price85.sqlite" --stride 3 --shard 1
    python3 -u studies/forest/landscape.py measure "$p/forest/pool85.sqlite" "$p/forest/price85.sqlite" --stride 3 --shard 2
    python3 -u studies/forest/nominate.py "$p/forest/pool85.sqlite" "$p/forest/rank85.sqlite" --rules
    python3 -u studies/forest/nominate.py "$p/forest/pool85.sqlite" "$p/forest/rank85L.sqlite" --estimator "$p"/forest/crit85/{linear,bag}-5131.int8.safetensors
    python3 -u studies/forest/nominate.py "$p/forest/pool85.sqlite" "$p/forest/rank85M.sqlite" --estimator "$p/forest/crit85/joint-5131.int8.safetensors"
    python3 -u studies/forest/nominate.py "$p/forest/pool85.sqlite" "$p/forest/rank86C.sqlite" --estimator "$p"/forest/crit85/{shuffled,point}-5131.int8.safetensors
    python3 -u studies/forest/nominate.py "$p/forest/pool85.sqlite" "$p/forest/rank86P.sqlite" --estimator "$p"/forest/crit85/joint-{6901,9539}.int8.safetensors --ensemble "$p"/forest/crit85/joint-{5131,6901,9539}.int8.safetensors
    python3 -u studies/forest/nominate.py "$p/forest/pool85.sqlite" "$p/forest/rank88D.sqlite" --estimator "$p"/forest/crit85/{bag,linear,shuffled,point}-{6901,9539}.int8.safetensors
    python3 -u studies/forest/rivals.py "$p/forest/pool85.sqlite" "$p/forest/rivals87.sqlite"
    python3 -u studies/forest/scoreboard.py "$p/forest/pool85.sqlite" "$p/forest/price85.sqlite" "$p/outcomes/wide81B.sqlite" "$p/forest/rank85.sqlite" "$p/forest/rank85L.sqlite" "$p/forest/rank85M.sqlite" "$p/forest/rank86C.sqlite" "$p/forest/rank86P.sqlite" "$p/forest/rank88D.sqlite" "$p/forest/rivals87.sqlite" --output "$p/forest/all88.json.gz" --compare cut4
fi
if [[ "$stage" == all || "$stage" == wider ]]; then
    python3 -u studies/forest/duel.py "$p/liveness/training55.sqlite" "$p/outcomes/duel87A.sqlite" --additional 24 --rank cut4
    python3 -u studies/forest/duel.py "$p/liveness/training55.sqlite" "$p/outcomes/duel87B.sqlite" --additional 0 --rank network --estimator "$p/forest/crit85/joint-5131.int8.safetensors"
    python3 -u studies/forest/duel.py "$p/liveness/training55.sqlite" "$p/outcomes/duel87C.sqlite" --additional 64 --transform dual --rank cut4
    python3 -u studies/forest/pair_tests.py "$p/forest/pair93.json.gz" "$p/outcomes/"duel87{B,A,C}.sqlite
fi

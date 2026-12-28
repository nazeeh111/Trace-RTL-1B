#!/usr/bin/env bash
# Run from the repository root with the platform in forge/README.md.
# Resumes the checkpointed steps on a repeat invocation.
set -euo pipefail
if [ "$#" != 2 ]; then
    echo "usage: bash studies/reproduce_programs.sh OUTPUT NANGATE45_ROUTING" >&2
    exit 2
fi
mkdir -p "$1"
p=$(realpath "$1")
routing=$(realpath "$2")
test -f "$routing/rcx_patterns.rules"
mkdir -p "$p"/{invent,tiles,rails,weave,rotation,microcode}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
make -C studies all
for d in cubes lanes invent tiles rails weave; do make -C "studies/$d"; done

# Split the original tasks before constructing variants.
python3 -u studies/invent/workloads.py "$p/invent/parents46.json.gz"
python3 -u studies/rotation/windows.py "$p/rotation/windows51.json.gz"
python3 -u studies/microcode/banks.py "$p/invent/parents46.json.gz" "$p/microcode/banks52.json.gz"
python3 -c 'import gzip,sys; a,b=sys.argv[1:]; sys.exit(gzip.open(a).read()!=gzip.open(b).read())' "studies/invent/parents46.json.gz" "$p/invent/parents46.json.gz"
python3 -c 'import gzip,sys; a,b=sys.argv[1:]; sys.exit(gzip.open(a).read()!=gzip.open(b).read())' "studies/rotation/windows51.json.gz" "$p/rotation/windows51.json.gz"
python3 -c 'import gzip,sys; a,b=sys.argv[1:]; sys.exit(gzip.open(a).read()!=gzip.open(b).read())' "studies/microcode/banks52.json.gz" "$p/microcode/banks52.json.gz"

# Cross-check the generators.
python3 -u studies/weave/program.py "$p/invent/parents46.json.gz" --end 48
python3 -u studies/rails/algebra.py
python3 -u studies/rails/lattice.py "$p/invent/parents46.json.gz" --end 60
python3 -u studies/rotation/circuit.py --count 250

# Learn response codes and substitute operands.
python3 -u studies/invent/teach.py "$p/invent/parents46.json.gz" "$p/invent/teacher46.sqlite"
python3 -u studies/invent/chunks.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" --test
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/first47constant" --train 72 --valid 24 --epochs 28 --width 32 --lesson constant
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/first47full" --train 72 --valid 24 --epochs 28 --width 32 --lesson full
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/first47scalar" --train 72 --valid 24 --epochs 28 --width 32 --lesson scalar
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/first47shuffled" --train 72 --valid 24 --epochs 28 --width 32 --lesson shuffled
python3 -u studies/invent/fit.py "$p/invent/parents46.json.gz" "$p/invent/teacher46.sqlite" "$p/invent/gauge46early" --train 80 --valid 24 --epochs 12
python3 -u studies/invent/fit.py "$p/invent/parents46.json.gz" "$p/invent/teacher46.sqlite" "$p/invent/gauge46mid" --train 384 --valid 128 --epochs 28 --depth 3 --width 64
python3 -u studies/invent/fit.py "$p/invent/parents46.json.gz" "$p/invent/teacher46.sqlite" "$p/invent/gross46" --train 176 --valid 48 --epochs 18
python3 -u studies/invent/optimize.py "$p/invent/parents46.json.gz" "$p/invent/teacher46.sqlite" "$p/invent/inter46a" --train 240 --valid 84 --epochs 14
python3 -u studies/invent/optimize.py "$p/invent/parents46.json.gz" "$p/invent/teacher46.sqlite" "$p/invent/inter46b" --train 240 --valid 84 --epochs 14 --features relation
python3 -u studies/invent/optimize.py "$p/invent/parents46.json.gz" "$p/invent/teacher46.sqlite" "$p/invent/inter46mid" --train 384 --valid 128 --width 48 --depth 3 --epochs 24
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/learn47test" --train 24 --valid 8 --epochs 20
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/operator481877full" --train 1024 --valid 192 --epochs 48 --width 64 --depth 3 --lesson full --seed 1877
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/operator481877scalar" --train 1024 --valid 192 --epochs 48 --width 64 --depth 3 --lesson scalar --seed 1877
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/operator481877shuffled" --train 1024 --valid 192 --epochs 48 --width 64 --depth 3 --lesson shuffled --seed 1877
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/operator48839constant" --train 1024 --valid 192 --epochs 48 --width 64 --depth 3 --lesson constant --seed 839
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/operator48839full" --train 1024 --valid 192 --epochs 48 --width 64 --depth 3 --lesson full --seed 839
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/operator48839marginal" --train 1024 --valid 192 --epochs 48 --width 64 --depth 3 --lesson marginal --seed 839
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/operator48839proxy" --train 1024 --valid 192 --epochs 48 --width 64 --depth 3 --lesson proxy --seed 839
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/operator48839scalar" --train 1024 --valid 192 --epochs 48 --width 64 --depth 3 --lesson scalar --seed 839
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/operator48839shuffled" --train 1024 --valid 192 --epochs 48 --width 64 --depth 3 --lesson shuffled --seed 839
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/operator48881full" --train 1024 --valid 192 --epochs 48 --width 64 --depth 3 --lesson full --seed 881
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/operator48881scalar" --train 1024 --valid 192 --epochs 48 --width 64 --depth 3 --lesson scalar --seed 881
python3 -u studies/invent/guide.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/operator48881shuffled" --train 1024 --valid 192 --epochs 48 --width 64 --depth 3 --lesson shuffled --seed 881
python3 -u studies/invent/optimize.py "$p/invent/parents46.json.gz" "$p/invent/teacher46.sqlite" "$p/invent/phase47coarse" --train 896 --valid 256 --width 48 --depth 3 --epochs 28 --lesson coarse
python3 -u studies/invent/optimize.py "$p/invent/parents46.json.gz" "$p/invent/teacher46.sqlite" "$p/invent/phase47imitate" --train 896 --valid 256 --width 48 --depth 3 --epochs 28 --lesson imitate
python3 -u studies/invent/optimize.py "$p/invent/parents46.json.gz" "$p/invent/teacher46.sqlite" "$p/invent/phase47shuffled" --train 896 --valid 256 --width 48 --depth 3 --epochs 28 --lesson shuffled
python3 -u studies/invent/optimize.py "$p/invent/parents46.json.gz" "$p/invent/teacher46.sqlite" "$p/invent/phase47value" --train 896 --valid 256 --width 48 --depth 3 --epochs 28 --lesson value
python3 -u studies/invent/optimize.py "$p/invent/parents46.json.gz" "$p/invent/teacher46.sqlite" "$p/invent/stage481289" --train 8192 --valid 384 --width 48 --depth 3 --epochs 32 --batch 32 --seed 1289
python3 -u studies/invent/optimize.py "$p/invent/parents46.json.gz" "$p/invent/teacher46.sqlite" "$p/invent/stage481591" --train 8192 --valid 384 --width 48 --depth 3 --epochs 32 --batch 32 --seed 1591
python3 -u studies/invent/optimize.py "$p/invent/parents46.json.gz" "$p/invent/teacher46.sqlite" "$p/invent/stage48887" --train 8192 --valid 384 --width 48 --depth 3 --epochs 32 --batch 32 --seed 887
python3 -u studies/invent/rival.py "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/invent/ridge48.json" --train 1024 --valid 192
python3 -u studies/invent/assay.py "$p/invent/parents46.json.gz" "$p/invent/interval48.sqlite" --name ridge="$p/invent/ridge48.json" trained="$p/invent/operator48839full/last.safetensors" init="$p/invent/operator48839full/initial.safetensors" int8="$p/invent/operator48839full/int8.safetensors" second="$p/invent/operator48881full/last.safetensors" third="$p/invent/operator481877full/last.safetensors" --deadline 1.8

# Predict per-circuit costs, including a small subset with physical feedback.
python3 -u studies/invent/experiments.py "$p/invent/parents46.json.gz" "$p/invent/effects46.sqlite"
python3 -u studies/invent/realize.py "$p/invent/parents46.json.gz" "$p/invent/effects46.sqlite" "$routing" "$p/invent/lab46.sqlite" --end 36
python3 -u studies/tiles/paths.py "$p/invent/parents46.json.gz" "$p/tiles/traces48.sqlite"
python3 -u studies/tiles/consequences.py "$p/invent/parents46.json.gz" "$p/tiles/traces48.sqlite" "$p/tiles/outcomes48.sqlite"
python3 -u studies/tiles/observations.py exchange "$p/invent/parents46.json.gz" "$p/invent/effects46.sqlite" "$p/tiles/exchange48.sqlite" --end 1536
python3 -u studies/tiles/observations.py interval "$p/invent/parents46.json.gz" "$p/invent/target47.sqlite" "$p/tiles/interval48.sqlite" --end 1024
python3 -u studies/tiles/observations.py hidden "$p/invent/parents46.json.gz" "$p/tiles/outcomes48.sqlite" "$p/tiles/hidden48.sqlite" --end 352 --trace "$p/tiles/traces48.sqlite"
python3 -u studies/tiles/master.py "$p/invent/parents46.json.gz" "$p/tiles/exact48cost" --train 384 --valid 96 --epochs 12 --lesson cost
python3 -u studies/tiles/master.py "$p/invent/parents46.json.gz" "$p/tiles/exact48diversity" --train 384 --valid 96 --epochs 12 --lesson diversity
python3 -u studies/tiles/master.py "$p/invent/parents46.json.gz" "$p/tiles/exact48imitate" --train 384 --valid 96 --epochs 12 --lesson imitate
python3 -u studies/tiles/learn_cost.py "$p/tiles/learn48first" --from-db "exchange=80=$p/tiles/exchange48.sqlite=$p/invent/lab46.sqlite" --from-db "interval=80=$p/tiles/interval48.sqlite" --from-db "hidden=64=$p/tiles/hidden48.sqlite" --epochs 14
python3 -u studies/tiles/regret.py "$p/tiles/risk48v1" --from-db "exchange=256=$p/tiles/exchange48.sqlite=$p/invent/lab46.sqlite" --from-db "interval=256=$p/tiles/interval48.sqlite" --from-db "hidden=240=$p/tiles/hidden48.sqlite" --epochs 22
python3 -u studies/tiles/regret.py "$p/tiles/risk48v2" --from-db "exchange=256=$p/tiles/exchange48.sqlite=$p/invent/lab46.sqlite" --from-db "interval=256=$p/tiles/interval48.sqlite" --from-db "hidden=240=$p/tiles/hidden48.sqlite" --epochs 24 --lr .00055

# Learn shared carry trees from alternative implementations.
python3 -u studies/rails/probe.py "$p/invent/parents46.json.gz" "$p/rails/probe49.sqlite"
python3 -u studies/rails/fit_rails.py "$p/invent/parents46.json.gz" "$p/rails/probe49.sqlite" "$p/rails/learn49" --end 48 --epochs 28
python3 -u studies/rails/fit_rails.py "$p/invent/parents46.json.gz" "$p/rails/probe49.sqlite" "$p/rails/learn49blind" --end 96 --epochs 32 --kind blind
python3 -u studies/rails/fit_rails.py "$p/invent/parents46.json.gz" "$p/rails/probe49.sqlite" "$p/rails/learn49fixed" --end 96 --epochs 32 --kind fixed
python3 -u studies/rails/fit_rails.py "$p/invent/parents46.json.gz" "$p/rails/probe49.sqlite" "$p/rails/learn49joint" --end 96 --epochs 32 --method joint
python3 -u studies/rails/fit_rails.py "$p/invent/parents46.json.gz" "$p/rails/probe49.sqlite" "$p/rails/learn49no-interaction" --end 96 --epochs 32 --method no-interaction
python3 -u studies/rails/fit_rails.py "$p/invent/parents46.json.gz" "$p/rails/probe49.sqlite" "$p/rails/learn49proxy" --end 96 --epochs 32 --method proxy
python3 -u studies/rails/fit_rails.py "$p/invent/parents46.json.gz" "$p/rails/probe49.sqlite" "$p/rails/learn49shuffled" --end 96 --epochs 32 --method shuffled
python3 -u studies/rails/fit_rails.py "$p/invent/parents46.json.gz" "$p/rails/probe49.sqlite" "$p/rails/learn49topology" --end 96 --epochs 32 --kind topology
python3 -u studies/rails/fit_rails.py "$p/invent/parents46.json.gz" "$p/rails/probe49.sqlite" "$p/rails/learn52base" --end 512 --seed 2738 --hidden 80 --rank 20 --batch 24 --epochs 36 --lr .0015
python3 -u studies/rails/onpolicy.py "$p/invent/parents46.json.gz" "$p/rails/learn49/int8.safetensors" "$p/rails/on49.sqlite"
python3 -u studies/rails/correct.py "$p/invent/parents46.json.gz" "$p/rails/probe49.sqlite" "$p/rails/on49.sqlite" "$p/rails/learn49/int8.safetensors" "$p/rails/react52"

# Construct joint preimages, price complete programs, then revisit policy decisions.
python3 -u studies/weave/rollout.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite"
python3 -u studies/weave/consequence.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/hist50.sqlite"
python3 -u studies/weave/signature.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/sig50.sqlite" --end 1024
python3 -u studies/weave/signature.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/sig50.sqlite" --start 1024 --end 2048
python3 -u studies/weave/signature.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/sig50.sqlite" --start 2048 --end 4096
python3 -u studies/weave/learning.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/actor50fixed" --feedback "$p/weave/hist50.sqlite" --end 384 --kind fixed
python3 -u studies/weave/learning.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/actor50immediate" --feedback "$p/weave/hist50.sqlite" --end 384 --method immediate
python3 -u studies/weave/learning.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/actor50marginals" --feedback "$p/weave/hist50.sqlite" --end 384 --kind marginals
python3 -u studies/weave/learning.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/actor50shuffled" --feedback "$p/weave/hist50.sqlite" --end 384 --method shuffled
python3 -u studies/weave/learning.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/demo50" --feedback "$p/weave/hist50.sqlite" --end 384 --method imitate
python3 -u studies/weave/learning.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/pilot50" --feedback "$p/weave/hist50.sqlite" --end 384
python3 -u studies/weave/fit_value.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/sig50.sqlite" "$p/weave/hist50.sqlite" "$p/weave/val50immediate" --method immediate
python3 -u studies/weave/fit_value.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/sig50.sqlite" "$p/weave/hist50.sqlite" "$p/weave/val50joint" --method joint
python3 -u studies/weave/fit_value.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/sig50.sqlite" "$p/weave/hist50.sqlite" "$p/weave/val50local" --kind local
python3 -u studies/weave/fit_value.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/sig50.sqlite" "$p/weave/hist50.sqlite" "$p/weave/val50no-feedback" --method no-feedback
python3 -u studies/weave/fit_value.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/sig50.sqlite" "$p/weave/hist50.sqlite" "$p/weave/val50shuffled" --method shuffled
python3 -u studies/weave/fit_value.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/sig50.sqlite" "$p/weave/hist50.sqlite" "$p/weave/val50template" --kind template
python3 -u studies/weave/fit_value.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/sig50.sqlite" "$p/weave/hist50.sqlite" "$p/weave/val50unpriced" --kind unpriced
python3 -u studies/weave/fit_value.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/sig50.sqlite" "$p/weave/hist50.sqlite" "$p/weave/val50wide" --method joint --end 2048 --measured 256 --epochs 28 --width 96 --repeats 3
python3 -u studies/weave/lookahead.py "$p/invent/parents46.json.gz" "$p/weave/learners50.sqlite" --model future=future@"$p/weave/val50joint/int8.safetensors" immediate=proxy@"$p/weave/val50joint/int8.safetensors" map=mapping@"$p/weave/val50joint/int8.safetensors" mix=mixed@"$p/weave/val50joint/int8.safetensors" out=future@"$p/weave/val50no-feedback/int8.safetensors" --end 96 --controls catalogue floor scalars
python3 -u studies/weave/settle.py "$p/invent/parents46.json.gz" "$p/weave/learners50.sqlite" "$p/weave/actual50.sqlite"
python3 -u studies/weave/cycle.py "$p/invent/parents46.json.gz" "$p/weave/val50joint/int8.safetensors" "$p/weave/cycle50.sqlite"
python3 -u studies/weave/refit.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/sig50.sqlite" "$p/weave/hist50.sqlite" "$p/weave/cycle50.sqlite" "$p/weave/val50dense" --method joint --end 4096 --measured 512 --epochs 28 --width 112 --repeats 3 --closed 1536
python3 -u studies/weave/refit.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/sig50.sqlite" "$p/weave/hist50.sqlite" "$p/weave/cycle50.sqlite" "$p/weave/val50selfimmediate" --method immediate --epochs 22 --closed 512
python3 -u studies/weave/refit.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/sig50.sqlite" "$p/weave/hist50.sqlite" "$p/weave/cycle50.sqlite" "$p/weave/val50selfjoint" --method joint --epochs 22 --closed 512
python3 -u studies/weave/refit.py "$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/sig50.sqlite" "$p/weave/hist50.sqlite" "$p/weave/cycle50.sqlite" "$p/weave/val50selfno-feedback" --method no-feedback --epochs 22 --closed 512
python3 -u studies/weave/lookahead.py "$p/invent/parents46.json.gz" "$p/weave/fresh50.sqlite" --model future=future@"$p/weave/val50selfjoint/int8.safetensors" immediate=proxy@"$p/weave/val50selfjoint/int8.safetensors" old=future@"$p/weave/val50joint/int8.safetensors" out=future@"$p/weave/val50selfno-feedback/int8.safetensors" size=future@"$p/weave/val50wide/int8.safetensors" mapping=mapping@"$p/weave/val50selfjoint/int8.safetensors" hybrid=mixed@"$p/weave/val50selfjoint/int8.safetensors" prior=future@"$p/weave/val50no-feedback/int8.safetensors" --controls catalogue --start 96 --end 224
python3 -u studies/weave/settle.py "$p/invent/parents46.json.gz" "$p/weave/fresh50.sqlite" "$p/weave/cost51.sqlite" --start 96 --end 224

# Factor shift and fill logic across switch stages.
python3 -u studies/rotation/assign.py "$p/rotation/windows51.json.gz" "$p/rotation/assign51.sqlite"
python3 -u studies/rotation/spectrum.py "$p/rotation/windows51.json.gz" "$p/rotation/assign51.sqlite" "$p/rotation/phase51.sqlite"
python3 -u studies/rotation/observe.py "$p/rotation/windows51.json.gz" "$p/rotation/assign51.sqlite" "$p/rotation/measure51.sqlite"
python3 -u studies/rotation/fit_divider.py "$p/rotation/windows51.json.gz" "$p/rotation/assign51.sqlite" "$p/rotation/phase51.sqlite" "$p/rotation/measure51.sqlite" "$p/rotation/divider51future"
python3 -u studies/rotation/fit_divider.py "$p/rotation/windows51.json.gz" "$p/rotation/assign51.sqlite" "$p/rotation/phase51.sqlite" "$p/rotation/measure51.sqlite" "$p/rotation/divider51immediate" --method immediate
python3 -u studies/rotation/opportunity.py "$p/rotation/windows51.json.gz" "$p/rotation/assign51.sqlite" "$p/rotation/phase51.sqlite" "$p/rotation/measure51.sqlite" "$p/rotation/relief51full"
python3 -u studies/rotation/opportunity.py "$p/rotation/windows51.json.gz" "$p/rotation/assign51.sqlite" "$p/rotation/phase51.sqlite" "$p/rotation/measure51.sqlite" "$p/rotation/relief51joint" --method joint --measured 144
python3 -u studies/rotation/opportunity.py "$p/rotation/windows51.json.gz" "$p/rotation/assign51.sqlite" "$p/rotation/phase51.sqlite" "$p/rotation/measure51.sqlite" "$p/rotation/relief51limited" --method limited
python3 -u studies/rotation/opportunity.py "$p/rotation/windows51.json.gz" "$p/rotation/assign51.sqlite" "$p/rotation/phase51.sqlite" "$p/rotation/measure51.sqlite" "$p/rotation/relief51local" --view local
python3 -u studies/rotation/opportunity.py "$p/rotation/windows51.json.gz" "$p/rotation/assign51.sqlite" "$p/rotation/phase51.sqlite" "$p/rotation/measure51.sqlite" "$p/rotation/relief51nophase" --view no-phase
python3 -u studies/rotation/opportunity.py "$p/rotation/windows51.json.gz" "$p/rotation/assign51.sqlite" "$p/rotation/phase51.sqlite" "$p/rotation/measure51.sqlite" "$p/rotation/relief51prior" --view prior
python3 -u studies/rotation/opportunity.py "$p/rotation/windows51.json.gz" "$p/rotation/assign51.sqlite" "$p/rotation/phase51.sqlite" "$p/rotation/measure51.sqlite" "$p/rotation/relief51shuffle" --method shuffled

# The first 1,260 histories. Recompute all sampled barriers, then repeat three selected layouts.
python3 studies/weave/example_pair.py
order=("$p/invent/parents46.json.gz" "$p/weave/fork50.sqlite" "$p/weave/hist50.sqlite" "$p/weave/orders50.sqlite")
python3 studies/weave/orders.py "${order[@]}" --end 1260
python3 studies/weave/orders.py "${order[@]}" --platform "$routing" --routes "$p/weave/paid50.sqlite" --indices 39 331 346 --repeats 2
python3 studies/sequence_receipts.py --compare "$p"
python3 studies/program_receipts.py --compare "$p"
python3 studies/archive_programs.py --verify-run "$p"

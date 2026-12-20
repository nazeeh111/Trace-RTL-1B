# Reproducing the learned program experiments

For the sparse billion-parameter model, see [architecture, audit and recipe](SPARSE.md). The [measured CPU and storage costs](../CAPACITY.md) distinguish training the sparse model from projections for a dense language model.

Use the [extended recipe](EXTENSION.md#reconstruction) and [stage commands](extension.sh) for the full compact training runs, factor and order networks, conditional feed-forward experiment, repeated controls, proof feedback, area supervision and filtered processor replays. All training RTL examples can be regenerated locally. Third-party CPU blocks are evaluation inputs only.

For the operand-attention model, its int8 export, the signed cell-cost network, joint intervention experiments and the optional deeper pretrained adaptation, use the [joint program recipe](JOINT.md#reproduce-from-source) and [command script](joint.sh).


Start in the repository root with [the pinned environment](README.md) and `LIB` set. All three training datasets below are generated from project code. Third-party CPU projects and RTL-OPT supply no labels or gradients. They are held separately from synthetic training. The normalized CPU modules used to design the compiler are development data. Random generator seeds do not rule out reuse of common Boolean subfunctions. In particular, the 400-task inverse diagnostic is a development test, with no assertion that its functions never appeared in the training stream.

## Gate policy

The C++ generators stream examples directly into PyTorch. The decoder scores pairs of visible signals using permutation-equivariant message passing. Every inferred program is checked on its specified truth rows. A local check is insufficient for deployment. A separate proof checks the complete module.

```sh
d=$(mktemp -d)
python3 forge/recover/pretrain.py "$d/gates" --steps 24000 --log 50 --save 400 --until 200
python3 forge/recover/pretrain.py "$d/gates" --steps 24000 --log 50 --save 400 --until 3600
cp "$d/gates/best.pt" "$d/base.pt"
python3 forge/recover/refine.py "$d/base.pt" "$d/paired" --width 32 --seeds 17
python3 forge/recover/package.py "$d/paired/full-17.pt" "$d/full.safetensors"
python3 forge/recover/package.py "$d/paired/full-17.pt" "$d/full-int8.safetensors" --int8
python3 forge/recover/evaluate.py "$d/base.pt" "$d/paired/"{random,cex,full}-17.pt entropy fold error random --beam 4
```

Both pretraining calls use the same learning-rate horizon. The second resumes the first. The selected checkpoint at 3,600 steps saw 460,800 generated circuits. It used 512.91 wall seconds and 684.72 CPU seconds across both segments, with recorded peak process RSS of 372,348 KiB at step 3,600. [Training log](results/pretrain3600.jsonl). Each continuation sees 153,600 new examples. The two 32-observation arms receive identical hidden programs. One substitutes inputs on which false one-gate shortcuts fail. The full arm has access to every specified row among 256 assignments and is an information-rich comparison. [Continuation logs](results/paired). Re-running with `--seeds 17 42 93` adds independent continuation seeds from the same base. Compare tensors when library versions change because PyTorch archive metadata can change file hashes. Local recovery files are trusted PyTorch checkpoints. Public inference uses Safetensors.

## Shared control and cost-to-go

The symbolic decoder asks which data functions can be realized by one sequence of instructions with distinct control settings. A search state is a collection of partially specified truth functions. Each proposed instruction eliminates its control bits existentially. Backtracking reconstructs a single program and the settings for every requested mode. The learned score predicts the remaining cost on each possible successor. Semantic validation replays every row. The CPU implementation additionally proves that the mode abstraction and any actual shared signals preserve the source.

```sh
python3 forge/lift/corpus.py "$d/lift.sqlite" --stop 600 --limit 30 --variants 2
python3 forge/lift/learn.py "$d/lift.sqlite" "$d/word" --stop 600 --epochs 30 --until 6
python3 forge/lift/learn.py "$d/lift.sqlite" "$d/word" --stop 600 --epochs 30
python3 forge/lift/diagnose.py "$d/eval" --groups small validate --count 160 --limit 12 \
  --models analytic analytic --models cost "$d/word/best.safetensors" \
  --models int8 "q8:$d/word/best.safetensors" --models init "$d/word/initial.safetensors" \
  --models uniform uniform --models random random
```

The split precedes program construction. Training uses four free variables. The two diagnostic families use three and five. A digest deduplicates the target functions under global output complement and reordering, with the input alphabet factored up to signal polarity and order. Two search traces per problem share one split. Of 600 generated problems, 389 had at least one solved demonstration. Inner validation holds out whole generated roots by seed. Training and validation use 1,264 and 127 trajectory states. The reported costs are integer estimates with AND priced at 10 and XOR at 17. No area is imputed to failures. [Training](results/word.json) and [all test rows](results/coverage) include first completion, final cost and process time. The three-input analytic and learned runs used 1.24 and 2.53 CPU seconds respectively. An equal node budget need not imply equal CPU time.

## Separate pretrained adapter

The first context experiment uses all 22 transformer layers of [TinyLlama 1.1B Chat v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/fe8a4ea1ffedaf415f4da2f062534de366a451e6). The language head is unused. Sixteen soft tokens describe the pre-ABC source. Frozen activations for two readout positions are cached with int8 scales. Only a rank-12 update to the last feed-forward output projection and the circuit readout train. The update generates parameters of the Boolean decoder for a new design. The independent [reference check](results/backbone.json) compares pre-quantization activations with Transformers 4.57.1. Run `python3 forge/backbone/reference.py "$d/tiny"` with that optional dependency.

Allow about 2.2 GB for the public checkpoint and at least 7 GiB of available RAM before running this experiment. Review the [model terms](weights/NOTICE) and fetch the pinned files with the Hugging Face CLI. An interrupted download can be resumed by repeating the command. This is optional for compact inference.

```sh
hf download TinyLlama/TinyLlama-1.1B-Chat-v1.0 model.safetensors config.json tokenizer.json \
  --revision fe8a4ea1ffedaf415f4da2f062534de366a451e6 --local-dir "$d/tiny"
python3 forge/collect.py "$d/labels.sqlite" --start 0 --stop 320 --variants 6 --workers 2
python3 forge/backbone/cache.py "$d/tiny" "$d/labels.sqlite" "$d/context.sqlite" --batch 32 --stop 120
python3 forge/backbone/cache.py "$d/tiny" "$d/labels.sqlite" "$d/context.sqlite" --batch 32 --stop 197
python3 forge/backbone/cache.py "$d/tiny" "$d/labels.sqlite" "$d/context.sqlite" --batch 48 --stop 320
python3 forge/pairs/align.py "$d/labels.sqlite" "$d/context.sqlite" "$d/aligned.sqlite" --stop 300
python3 forge/pairs/policy.py "$d/aligned.sqlite" "$d/context.sqlite" "$d/tiny" \
  "$d/paired/cex-17.pt" "$d/whole" --stop 300 --epochs 25
python3 forge/pairs/bind.py "$d/paired/cex-17.pt" "$d/whole/lora-313.pt" "$d/adapter.safetensors"
python3 forge/pairs/localcost.py "$d/aligned.sqlite" "$d/isolated.sqlite" --stop 300
python3 forge/pairs/policy.py "$d/aligned.sqlite" "$d/context.sqlite" "$d/tiny" \
  "$d/paired/cex-17.pt" "$d/local" --stop 300 --epochs 12 --local "$d/isolated.sqlite" \
  --anchor 1 --lr .00075 --modes lora pair target neutral graph fixed
python3 forge/pairs/complete.py "$d/labels.sqlite" "$d/context.sqlite" "$d/aligned.sqlite" "$d/complete" \
  --modes unchanged forge/weights/paired-c17.safetensors --modes adapt-lora forge/weights/lora-313.safetensors \
  --modes adapt-source forge/weights/source-313.safetensors --modes adapt-target forge/weights/target-313.safetensors \
  --modes adapt-pair forge/weights/pair-313.safetensors --modes adapt-fixed forge/weights/fixed-313.safetensors \
  --modes fold fold --modes init forge/weights/initial.safetensors
```

The generated root RTL is hashed before emitting variants. The blend and mix families are excluded from fitting and normalization. Gate-level alignment merges a potential shared divisor only on identity or a successful SAT proof. Semantic duplicate filtering uses simulation fingerprints, which can conservatively discard distinct cuts. The source, target and pairwise labels in the first experiment come from area and timing of the entire design. The second experiment directly measures isolated cuts. It requires disjoint inputs between implementations, ABC equivalence of the local technology map, agreement between cell sums and Yosys area, and an OpenSTA path to each endpoint. The local proxy omits sharing and loading in the surrounding circuit. Solver timeout, global timing or a local preference never authorizes an RTL change. [Whole-design labels](results/preference) and [isolated labels](results/local) report the controls and ablations.

To run the pretrained adapter instead of the compact policy, pass `--weights forge/weights/lora-313.safetensors --backbone "$d/tiny"` to the optimizer. Add `--int8` to dynamically quantize the transformer linear layers and the conditioned decoder on CPU. The adapter itself remains float32. CPU-only wall time varies with resource sharing.

## Multi-program synthesis and implementation feedback

See [paired results and route reversals](RESULTS.md). The following commands extend the data and checkpoints above. The standalone gate model, word model and price predictor require no general-purpose pretrained weights. Continue the same checkpoint under its original schedule for the longer base. The teacher for this cut experiment remains frozen at `paired-f17`.

```sh
python3 forge/recover/pretrain.py "$d/gates" --steps 24000 --log 50 --save 400
python3 forge/recover/package.py "$d/gates/final.pt" "$d/base24.safetensors"
python3 forge/recover/refine.py "$d/base.pt" "$d/paired" --width 32 --seeds 17 42 93
python3 forge/recover/evaluate.py "$d/paired/"{random,cex,full}-{17,42,93}.pt \
  forge/weights/{pretrain3600,initial}.safetensors entropy random --beam 4 --k 220
python3 forge/lift/corpus.py "$d/lift.sqlite" --stop 3000 --limit 30 --variants 2
python3 forge/lift/cells.py "$d/lift.sqlite" "$d/lane-cost.sqlite" --stop 3000
python3 forge/lift/learn.py "$d/lift.sqlite" "$d/word3000" --cells "$d/lane-cost.sqlite" \
  --stop 3000 --epochs 24 --teacher cells
python3 forge/collect.py "$d/labels.sqlite" --start 0 --stop 600 --variants 6 --workers 2
python3 forge/credit/ledger.py "$d/labels.sqlite" "$d/charge.sqlite" --stop 600
python3 forge/credit/fit.py "$d/charge.sqlite" "$d/prices300" --stop 300 --epochs 16 --until 2
python3 forge/credit/fit.py "$d/charge.sqlite" "$d/prices300" --stop 300 --epochs 16
python3 forge/credit/fit.py "$d/charge.sqlite" "$d/prices600" --stop 600 --epochs 24
python3 forge/credit/fit.py "$d/charge.sqlite" "$d/no-credit" --stop 600 --epochs 24 --credit 0
python3 forge/credit/fit.py "$d/charge.sqlite" "$d/no-message" --stop 600 --epochs 24 --depth 0
```

All synthetic design variants inherit their root's split. We deduplicate before generating variants, then additionally reject exact graph duplicates and retain one occurrence per function signature across folds. The mixed-family transfer sets are diagnostic and have been inspected. Do not reuse these splits to estimate performance on new processors.

```sh
base=forge/weights/paired-f17.safetensors
python3 forge/hard/cuts.py "$d/charge.sqlite" "$d/cuts.sqlite" --stop 600
python3 forge/hard/mine.py "$d/cuts.sqlite" "$d/mined.sqlite" "$base" --stop 60
python3 forge/hard/tune.py "$d/cuts.sqlite" "$d/mined.sqlite" "$base" "$d/tune14" \
  --stop 14 --epochs 4 --teachers area rank --until 1
python3 forge/hard/tune.py "$d/cuts.sqlite" "$d/mined.sqlite" "$base" "$d/tune14" \
  --stop 14 --epochs 4 --teachers area rank
python3 forge/hard/test.py "$d/cuts.sqlite" "$d/testcost.sqlite" "$d/cut-test" \
  --stop 60 --count 512 --arm fold fold 4 --arm entropy entropy 4 \
  --arm untrained forge/weights/initial.safetensors 4 --arm base "$base" 4 \
  --arm area "$d/tune14/area-83/final.safetensors" 4 \
  --arm rank "$d/tune14/rank-83/final.safetensors" 4 \
  --arm int8 "$d/tune14/rank-83/int8.safetensors" 4 --arm double "$base" 8 --reference base fold
```

The optional lane adaptation feeds a permutation-invariant description of each target set into TinyLlama. Its semantic token data is separate from the whole-circuit context cache. Run these commands only after checking available memory and getting the pinned weights as above.

```sh
python3 forge/lift/semantic.py "$d/tiny" "$d/lift.sqlite" "$d/semantic.sqlite" --stop 1400
python3 forge/lift/contextual.py "$d/lift.sqlite" "$d/semantic.sqlite" "$d/tiny" \
  "$d/adapt" --stop 1400 --center
python3 forge/lift/study_context.py "$d/tiny" "$d/semtest.sqlite" "$d/adapt" "$d/adapter-eval"
```

The [Qwen control](opponent/agent.py) checks SHA-256 and the llama.cpp build before inference. Use llama.cpp b13524 (f863e4313) with its CPU shared libraries in `$d/compact/llama-b13524`. Obtain [Qwen2.5-Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/tree/f86cb2c1fa58255f8052cc32aeede1b7482d4361) and [Qwen3.5](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/f6d5376be1edb4d416d56da11e5397a961aca8ae) Q4_K_M GGUF files as `q25.gguf` and `q35.gguf` in `$d/compact`. These are third-party controls and require roughly 2.4 GB together. For normalized pairs of `TOP.v` and `TOP.json` in `$d/dev` use `python3 forge/opponent/agent.py "$d/dev" "$d/runs" "$d/compact" q35 riscv_alu mor1kx_decode`. Use a separate output directory for each control. Only programs in the bounded synthesis grammar execute. Invalid edits use up a turn.

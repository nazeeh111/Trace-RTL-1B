#!/bin/sh
set -eu
for name in Qwen2.5-1.5B-Instruct Qwen2.5-Coder-1.5B-Instruct; do
  case "$name" in
    *Coder*) rev=f86cb2c1fa58255f8052cc32aeede1b7482d4361 ;;
    *) rev=91cad51170dc346986eccefdc2dd33a9da36ead9 ;;
  esac
  file=$(echo "$name" | tr A-Z a-z)-q4_k_m.gguf
  curl -fsSL "https://huggingface.co/Qwen/$name-GGUF/resolve/$rev/$file" -o "$file"
done
sha256sum -c <<'HASH'
cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046  qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e  qwen2.5-1.5b-instruct-q4_k_m.gguf
HASH

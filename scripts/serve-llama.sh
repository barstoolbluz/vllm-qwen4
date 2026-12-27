#!/usr/bin/env bash
# Serve a GGUF with llama.cpp. Extra arguments override the defaults.
# QWEN4_QUANT=UD-IQ4_XS   default: leaves room for MTP, QWEN4_MTP=3
# QWEN4_QUANT=UD-Q4_K_XL  larger weights; MTP does not fit, so QWEN4_MTP=0
set -euo pipefail
: "${QWEN4_MODELS_DIR:?set it, or run this through the flake}"

quant="${QWEN4_QUANT:-UD-IQ4_XS}"
dir="$QWEN4_MODELS_DIR/Qwen4-35B-A3B-GGUF"
# Microbatch sizes tested at 495K tokens with each file; larger is faster at prefill.
if [[ $quant == UD-IQ4_XS ]]; then mtp="${QWEN4_MTP:-3}" b=4096 ub=2048; else mtp="${QWEN4_MTP:-0}" b=2048 ub=1024; fi

# Hard memory cap. Without it, a runaway allocation can hang a host with no swap.
# QWEN4_MEM_MAX=0 disables the cap.
mem="${QWEN4_MEM_MAX:-64G}"
cap=()
if [[ $mem != 0 ]]; then
  cap=(systemd-run --user --scope --quiet -p "MemoryMax=$mem" -p MemorySwapMax=0)
fi

spec=()
if [[ $mtp != 0 ]]; then
  spec=(--spec-type draft-mtp --spec-draft-n-max "$mtp")
fi

exec "${cap[@]}" llama-server -m "$dir/$quant/Qwen4-35B-A3B-$quant-00001-of-00002.gguf" \
  --alias qwen4-35b --host 127.0.0.1 --port 8001 \
  -c 524288 -np 1 -ngl 99 --fit off -b "$b" -ub "$ub" \
  -fa on -ctk q8_0 -ctv q8_0 \
  -ot per_layer_token_embd=CPU --load-mode mmap --lazy-mode on \
  --jinja --metrics \
  "${spec[@]}" "$@"

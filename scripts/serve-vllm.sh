#!/usr/bin/env bash
# Serve the NVFP4 checkpoint with vLLM. Extra arguments override the defaults.
# QWEN4_MTP=N sets the draft tokens (default 2, 0 = off).
#
# Listens on every network interface. QWEN4_HOST=127.0.0.1 limits it to this
# machine. VLLM_API_KEY=... makes clients send that key; without it, anyone who
# can reach the port can use the model.
#
# Text only: the wheel's vision kernels need driver R595 or newer.
set -euo pipefail
: "${QWEN4_MODELS_DIR:?set it, or run this through the flake}"

model="${QWEN4_VLLM_MODEL:-$QWEN4_MODELS_DIR/Qwen4-35B-A3B-NVFP4}"
mtp="${QWEN4_MTP:-2}"
# A fixed KV cache size. Automatic sizing takes all spare VRAM (8 GiB here) and
# the sparse-attention prefill workspace then fails to allocate.
kv_bytes="${QWEN4_KV_BYTES:-5905580032}" # 5.5 GiB, about 825K tokens

export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-1}"
# The first start compiles FlashInfer kernels, which can pass the 600 s default.
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"

# FlashInfer otherwise starts one nvcc per CPU thread at several GB each, which
# exhausted 125 GB of RAM on this machine.
export MAX_JOBS="${MAX_JOBS:-8}" FLASHINFER_NVCC_THREADS="${FLASHINFER_NVCC_THREADS:-1}"

# Hard memory cap. Without it, a runaway allocation can hang a host with no swap.
# QWEN4_MEM_MAX=0 disables the cap.
mem="${QWEN4_MEM_MAX:-64G}"
cap=()
if [[ $mem != 0 ]]; then
  cap=(systemd-run --user --scope --quiet -p "MemoryMax=$mem" -p MemorySwapMax=0)
fi

spec=()
if [[ $mtp != 0 ]]; then
  spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$mtp,\"index_share_for_mtp_iteration\":true}")
fi

exec "${cap[@]}" vllm serve "$model" --served-model-name qwen4-35b \
  --host "${QWEN4_HOST:-0.0.0.0}" --port "${QWEN4_PORT:-8000}" --trust-remote-code \
  --quantization modelopt_mixed --language-model-only \
  --kv-cache-memory-bytes "$kv_bytes" --max-model-len 524288 \
  --max-num-seqs 8 --max-num-batched-tokens 8192 \
  --enable-prefix-caching --watermark 0.05 \
  --disable-extensible-kv-cache --mamba-ssm-cache-dtype bfloat16 \
  --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 \
  --enable-prompt-tokens-details \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  "${spec[@]}" "$@"

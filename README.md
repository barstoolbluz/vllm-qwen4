# Qwen4-35B-A3B on one RTX 5090

A Nix flake that serves Qwen4-35B-A3B with a 524,288-token context window.
vLLM is the default. llama.cpp is the alternative. No containers.
Measurements and reasons are in [results/REPORT.md](results/REPORT.md).

## Use

```bash
nix run .#fetch-models -- nvfp4   # 34 GB, pinned revision, SHA-256 checked
nix run .#serve-vllm              # OpenAI-compatible API on port 8000, all interfaces
```

Without a clone, use `nix run github:barstoolbluz/vllm-qwen4#serve-vllm`.
Models are stored in `/mnt/scratch/models`; set `QWEN4_MODELS_DIR` to change that.

The model name is `qwen4-35b`. Tool calling and reasoning parsing are on.

```bash
nix run .#fetch-models -- q4_k_xl iq4_xs
nix run .#serve-llama             # http://127.0.0.1:8001/v1
```

Extra arguments go to the server and override the defaults.

| Variable | Default | Meaning |
|---|---|---|
| `QWEN4_MODELS_DIR` | `/mnt/scratch/models` | Model directory |
| `QWEN4_HOST`, `QWEN4_PORT` | `0.0.0.0`, `8000` | vLLM listen address |
| `VLLM_API_KEY` | unset | Key that clients must send to `/v1` |
| `QWEN4_MTP` | 2 (vLLM), 3 (llama.cpp IQ4_XS) | MTP draft tokens, 0 = off |
| `QWEN4_KV_BYTES` | 5.5 GiB | vLLM KV cache size in bytes. Use 4831838208 (4.5 GiB) if other programs need VRAM |
| `QWEN4_QUANT` | `UD-IQ4_XS` | llama.cpp file: `UD-IQ4_XS` or `UD-Q4_K_XL` |
| `QWEN4_MEM_MAX` | `64G` | Hard host-RAM cap for the server, 0 = off |
| `MAX_JOBS` | 8 | Parallel kernel compiles at the first vLLM start |

## OpenCode from another machine

Copy `clients/opencode.json` to `~/.config/opencode/opencode.json` on the client,
or to the project folder. Replace `SERVER_ADDRESS` with the server's IP address.

To require a key, set the same `VLLM_API_KEY` on the server and on each client.
The key protects `/v1` only, and traffic is plain HTTP. Do not forward the port
to the internet.

## First vLLM start

FlashInfer compiles its kernels once, into `~/.cache/flashinfer`. This takes
several minutes. One compile can use almost 5 GB of RAM. **Do not remove the
`MAX_JOBS` limit or the memory cap together:** an unlimited compile used all
125 GB on this host and forced a reboot. Later starts take about 50 seconds.

## Driver 590 and the vLLM wheel

The vLLM 0.36.0 wheel contains CUDA 13.2 PTX, which needs driver R595 or newer.
`nix/vllm-cuda-ext.nix` rebuilds the two modules that text serving needs with
CUDA 13.1. The vision module is not rebuilt, so vLLM runs text only. With driver
R595 or newer, remove that file and `--language-model-only`.

## Benchmark

```bash
nix develop
QWEN4_MTP=2 BENCH_ARGS="--runs 2" bench/run.sh vllm my-label
```

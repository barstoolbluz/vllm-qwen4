# Qwen4-35B-A3B on one RTX 5090

A Nix flake that serves Qwen4-35B-A3B with a 512K-token context on a 32 GB
RTX 5090. It uses vLLM, with llama.cpp as an alternative. A new 495K-token prompt
starts answering in 18 s, and follow-ups in about 0.1 s ([measurements](results/REPORT.md)).

Requires x86_64 Linux with systemd, NVIDIA driver 590 or newer, and 64 GB of
free RAM.

## Run

```bash
nix run github:barstoolbluz/vllm-qwen4#fetch-models -- nvfp4   # 34 GB, once
nix run github:barstoolbluz/vllm-qwen4                         # port 8000
```

The API is OpenAI-compatible, at `/v1`, with model name `qwen4-35b`. It is text only.
The first start also compiles GPU kernels, which takes several minutes.

> **The server listens on all network interfaces without a key.** Set
> `VLLM_API_KEY` to require one, or `QWEN4_HOST=127.0.0.1` for local use only.
> Do not expose the port to the internet.

For llama.cpp: `fetch-models -- q4_k_xl iq4_xs`, then `#serve-llama` (port 8001,
local only).

## Configure

Set these at run time, for example `QWEN4_MODELS_DIR=~/models nix run ...`.
To change the models directory permanently, edit `modelsDir` in `flake.nix`.

| Variable | Default | Meaning |
|---|---|---|
| `QWEN4_MODELS_DIR` | `/mnt/scratch/models` | Model directory |
| `QWEN4_HOST`, `QWEN4_PORT` | `0.0.0.0`, `8000` | vLLM listen address |
| `VLLM_API_KEY` | unset | Key that clients must send |
| `QWEN4_KV_BYTES` | 5.5 GiB | vLLM KV cache, in bytes; lower it if VRAM runs out |
| `QWEN4_MTP` | 2 | Draft tokens, 0 = off (llama.cpp IQ4_XS: 3) |
| `QWEN4_QUANT` | `UD-IQ4_XS` | llama.cpp file, or `UD-Q4_K_XL` |
| `QWEN4_MEM_MAX` | `64G` | Hard host-RAM cap for the server |
| `MAX_JOBS` | 8 | Parallel kernel compiles; each can use 5 GB of RAM |

Keep `MAX_JOBS` and the RAM cap. Without them, the first start can use more than
125 GB of RAM and hang the machine.

## OpenCode

Copy `clients/opencode.json` to `~/.config/opencode/opencode.json` on the client
and replace `SERVER_ADDRESS`. If the server uses a key, set `VLLM_API_KEY` there too.

## License

MIT, for the files in this repository. The models and packages it downloads have
their own licenses.

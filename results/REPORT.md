# Results: vLLM and llama.cpp at 512K on one RTX 5090

Measured 2026-12-26. **Use vLLM with the NVFP4 checkpoint and 2 MTP draft tokens.**

## Cold prompts

Two runs per cell, both shown. One request at a time, temperature 0, thinking off,
600 output tokens at most.

| Configuration | Input tokens | First token (s) | Decode (tok/s) | Total (s) | Peak VRAM (MiB) |
|---|---|---|---|---|---|
| **vLLM NVFP4, MTP 2** | 128K | 4.2 / 4.2 | 375 / 372 | 5.8 / 5.8 | 29,458 |
| | 256K | 8.9 / 9.0 | 374 / 372 | 10.5 / 10.6 | 29,460 |
| | 495K | 19.0 / 19.1 | 371 / 351 | 20.6 / 20.8 | 29,460 |
| vLLM NVFP4, MTP off | 128K | 4.1 / 4.1 | 199 / 199 | 7.1 / 7.1 | 28,238 |
| | 256K | 8.6 / 8.6 | 208 / 199 | 11.4 / 11.6 | 28,242 |
| | 495K | 18.0 / 18.1 | 197 / 197 | 21.0 / 21.1 | 28,242 |
| llama.cpp UD-IQ4_XS, MTP 3 | 128K | 12.4 / 12.6 | 260 / 246 | 14.7 / 15.1 | 30,540 |
| | 256K | 28.5 / 28.9 | 222 / 240 | 31.2 / 31.4 | 30,548 |
| | 495K | 67.7 / 68.0 | 192 / 177 | 70.8 / 71.4 | 30,668 |
| llama.cpp UD-Q4_K_XL, MTP off | 128K | 11.5 / 11.6 | 177 / 177 | 14.8 / 15.0 | 31,982 |
| | 256K | 25.9 / 26.1 | 161 / 161 | 29.6 / 29.8 | 32,018 |
| | 495K | 60.0 / 61.6 | 139 / 142 | 64.3 / 65.8 | 32,016 |

The largest prompt was 495,539 tokens by the server's own count. No prefix was
cached in any cold run.

The vLLM rows above used a 4.5 GiB KV cache and a 4,096-token batch. The defaults
changed later; see "Tuning for first-token time".

## Follow-up turns

A second question after the same prompt reused more than 99% of it. The first
token arrived in 0.09-0.12 s (vLLM) and 0.09-0.24 s (llama.cpp).

## Correctness

Every prompt hid three numbers, near 5%, 50% and 95% of the text. Every run in the
table returned all three, their sum, and the correct difference in the follow-up.
This shows that no configuration lost its context. It does not rank answer quality.

## Method

- Prompt text: llama.cpp source files at `b13722`, in a fixed order. The first
  line of each prompt is unique, so the prefix cache cannot match.
- Both servers got the same raw `/v1/completions` text. Metrics are defined in
  `bench/bench.py`. Raw data is in `raw.jsonl`. `peak_vram_mib: 0` there means
  that the request ended before the first sample.
- Other CPU jobs ran on the host during the tests. The two runs agree within 8%.

## Versions

| Item | Value |
|---|---|
| Host | Threadripper 7970X, 125 GB RAM, no swap, Debian 13 |
| GPU | RTX 5090, 32,607 MiB, driver 590.48.01 (CUDA 13.1), 194 MiB used by the login screen |
| vLLM | 0.36.0 wheel, `_C` and `_moe_C` rebuilt with CUDA 13.1 for SM 12.0 |
| llama.cpp | b13722 (`358311e`), CUDA 13.1, SM 12.0 |
| NVFP4 model | `local-inference-lab/Qwen4-35B-A3B-NVFP4` @ `79ff2f57` |
| GGUF model | `unsloth/Qwen4-35B-A3B-GGUF` @ `3260a77d` |

All experts were on the GPU in every run. The n-gram table was in host RAM. KV
cache: NVFP4 with an FP8 index (vLLM), Q8 (llama.cpp).

## Settings that mattered

- **vLLM KV cache fixed at 4.5 GiB** (759,385 tokens). Later raised to 5.5 GiB. Automatic sizing took
  8.15 GiB, and the prefill workspace then ran out of memory.
- **vLLM MTP depth**, 60K prompt, three runs: off 161-166 tok/s, 1 token 331-355,
  2 tokens 347-392, 3 tokens 335-358.
- **vLLM batch of 8,192 tokens**: about 6% more prefill. Adopted later.
- **llama.cpp microbatch**, UD-Q4_K_XL, 60K prompt, one run each: 256 gave 6.0K
  tok/s, 1,024 gave 11.7K. 2,048 did not fit.
- **llama.cpp MTP with UD-Q4_K_XL** did not fit at 512K with all experts on the GPU.

## Tuning for first-token time

Cold 495K prompt, two runs each, MTP 2 unless stated:

| Change | First token (s) | Peak VRAM (MiB) |
|---|---|---|
| 4,096-token batch | 18.8 / 18.9 | 29,458 |
| 8,192-token batch | 17.9 / 18.0 | 30,452 |
| 8,192, 1 GB sparse-attention workspace | 17.9 / 18.0 | 31,398 |
| 8,192, MTP off | 17.0 / 17.1 | 29,346 |
| 16,384-token batch | out of memory | |

The GPU ran at 100% load and at its 575 W power limit in 97% of prefill samples.

Two sessions of 400K tokens that take turns, one run each:

| KV cache | Tokens | First token on return (s) | Peak VRAM (MiB) |
|---|---|---|---|
| 4.5 GiB, 4,096 batch | 759,385 | 15.0 / 15.0 | 29,458 |
| **5.5 GiB, 8,192 batch (default)** | 824,650 | 0.12 / 0.11 | 31,472 |
| 6 GiB, 8,192 batch | 900,009 | 0.11 / 0.11 | 31,986 |

Two sessions of 495K tokens do not fit together even at 6 GiB: each return took
18 s. Eight parallel 30K-token requests completed at every size, with a peak of
32,004 MiB for the two larger ones.

## Limits

- The three model files use different quantization, so they are different models.
  The NVFP4 card calls its checkpoint a work in progress without full evaluation.
- No coding or reasoning benchmark was run. Test your own tasks before you rely on it.
- Images were not tested. Partial CPU expert offload (`--n-cpu-moe`) and Ollama were
  not tested, because the full-GPU configurations fit.

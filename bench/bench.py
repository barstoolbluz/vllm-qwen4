#!/usr/bin/env python3
"""Matched long-context benchmark for vLLM and llama.cpp (standard library only).

Both servers get the same raw /v1/completions prompt, so chat templates and
reasoning settings cannot differ. Each depth sends two requests:

  cold   a prompt with a unique first line, so no prefix can be reused
  reuse  the same prompt plus the answer and a second question

Metrics
  ttft_s        request sent -> first non-empty text chunk (client clock)
  prefill_tps   (prompt_tokens - cached_tokens) / ttft_s
  decode_tps    (completion_tokens - tokens in first chunk) / (last - first chunk)
                The first chunk counts as one token; with MTP it can hold more,
                which overstates the rate by at most a few tokens.
  e2e_s         request sent -> stream closed
Token counts come from the server's usage block. Peak VRAM is polled at 4 Hz;
requests shorter than one poll record null (0 in the 2026-12-26 data).
"""
import argparse, hashlib, json, pathlib, random, re, subprocess, threading, time, urllib.request, uuid

ROLES = ("harbor", "summit", "meadow")
EXTS = {".cpp", ".h", ".c", ".cu", ".cuh", ".py", ".md"}


def post(url, body, timeout=1800):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def count_tokens(base, engine, text):
    if engine == "vllm":
        body = {"model": "qwen4-35b", "prompt": text, "add_special_tokens": False}
        return json.load(post(f"{base}/tokenize", body))["count"]
    return len(json.load(post(f"{base}/tokenize", {"content": text}))["tokens"])


def load_corpus(root):
    """Deterministic list of (path, text) from a pinned public source tree."""
    root = pathlib.Path(root)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in EXTS and 2000 < p.stat().st_size < 120_000)
    random.Random(5090).shuffle(files)
    # The sources quote chat-template tokens; break them so they stay plain text.
    clean = lambda t: re.sub(r"<(?=[|/]?[|a-z_]*(\||think|tool))", "< ", t)
    return [(str(p.relative_to(root)), clean(p.read_text(errors="replace"))) for p in files]


def build(base, engine, corpus, target, offset):
    """Source files up to `target` tokens, with one numeric fact near 5%, 50% and 95%."""
    rng = random.Random(target * 1000 + offset)
    facts = {r: rng.randint(1000, 9999) for r in ROLES}
    parts, total, i = [], 0, offset
    while total < target:
        path, text = corpus[i % len(corpus)]
        piece = f"\n=== FILE {path} ===\n{text}\n"
        n = count_tokens(base, engine, piece)
        if total + n > target:
            keep = int(len(piece) * (target - total) / n)
            piece, n = piece[:keep] + "\n", target - total
        parts.append((piece, n))
        total += n
        i += 1
    marks = dict(zip((0.05, 0.5, 0.95), ROLES))
    out, seen = [], 0
    for piece, n in parts:
        for frac in [f for f in marks if seen >= f * total]:
            role = marks.pop(frac)
            out.append(f"\nNOTE: the {role} calibration number is {facts[role]}.\n")
        out.append(piece)
        seen += n
    for role in marks.values():
        out.append(f"\nNOTE: the {role} calibration number is {facts[role]}.\n")
    return "".join(out), facts


def chat(user, prior=None):
    s = f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if prior:
        answer, question = prior
        s += f"{answer}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return s


class Peak(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.vram, self.min_avail, self.stop = 0, 1 << 60, threading.Event()

    def run(self):
        while not self.stop.wait(0.25):
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            self.vram = max(self.vram, int(out.split()[0]))
            avail = int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read())[1]) // 1024
            self.min_avail = min(self.min_avail, avail)


def run(base, prompt, max_tokens):
    body = {"model": "qwen4-35b", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}, "cache_prompt": True}
    peak = Peak(); peak.start()
    text, first, last, usage, timings, finish = [], None, None, {}, {}, None
    t0 = time.perf_counter()
    with post(f"{base}/v1/completions", body) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if "error" in ev:
                raise RuntimeError(ev["error"])
            for c in ev.get("choices", []):
                if c.get("text"):
                    last = time.perf_counter()
                    first = first or last
                    text.append(c["text"])
                finish = c.get("finish_reason") or finish
            usage = ev.get("usage") or usage
            timings = ev.get("timings") or timings
    e2e = time.perf_counter() - t0
    peak.stop.set(); peak.join()
    pt, ct = usage["prompt_tokens"], usage["completion_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = timings.get("cache_n")
    ttft = first - t0
    return "".join(text), {
        "prompt_tokens": pt, "cached_tokens": cached, "completion_tokens": ct, "finish": finish,
        "ttft_s": round(ttft, 3), "prefill_tps": round((pt - (cached or 0)) / ttft, 1),
        "decode_tps": round((ct - 1) / (last - first), 1) if last > first else None,
        "e2e_s": round(e2e, 3), "peak_vram_mib": peak.vram or None, "min_mem_available_mib": peak.min_avail if peak.vram else None,
        "server_timings": timings or None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["vllm", "llama"], required=True)
    ap.add_argument("--label", required=True, help="configuration name stored with each record")
    ap.add_argument("--corpus", required=True, help="source tree used as prompt text")
    ap.add_argument("--depths", default="128000,256000,495000")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--out", default="results/raw.jsonl")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{8000 if a.engine == 'vllm' else 8001}"
    corpus = load_corpus(a.corpus)
    digest = hashlib.sha256("".join(p + t for p, t in corpus).encode()).hexdigest()

    # Load weights and compile lazily built kernels before the timed requests.
    run(base, chat("Write a haiku about GPUs."), 64)

    for depth in map(int, a.depths.split(",")):
        for r in range(a.runs):
            doc, facts = build(base, a.engine, corpus, depth, offset=r * 37)
            q1 = ("\nThe text above contains three NOTE lines with calibration numbers. First output one line of JSON with "
                  'keys "harbor", "summit", "meadow" and "sum" (the sum of the three numbers). Then pick one source file '
                  "from the text and explain in detail, in about 400 words, what it does and how its main functions work.")
            q2 = "Which calibration number is the largest, and what is it minus the smallest? Answer in one sentence."
            user = f"Session {uuid.uuid4()}\n{doc}{q1}"
            want = {**facts, "sum": sum(facts.values())}
            answer, m = run(base, chat(user), a.max_tokens)
            found = re.search(r"\{[^{}]*\}", answer)
            try:
                got = json.loads(found[0]) if found else {}
            except json.JSONDecodeError:
                got = {}
            m["checks"] = {k: str(got.get(k)) == str(v) for k, v in want.items()}
            answer2, m2 = run(base, chat(user, (answer, q2)), 80)
            diff = max(facts.values()) - min(facts.values())
            m2["checks"] = {"max": str(max(facts.values())) in answer2.replace(",", ""), "diff": str(diff) in answer2.replace(",", "")}
            for kind, rec, ans in (("cold", m, answer), ("reuse", m2, answer2)):
                rec = {"label": a.label, "engine": a.engine, "kind": kind, "depth": depth, "run": r, "corpus_sha256": digest, **rec, "answer": ans}
                with open(a.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"{a.label:24} {kind:5} in={rec['prompt_tokens']:>6} cached={rec['cached_tokens']} ttft={rec['ttft_s']:.2f}s "
                      f"prefill={rec['prefill_tps']:.0f}/s decode={rec['decode_tps']}/s e2e={rec['e2e_s']:.1f}s "
                      f"vram={rec['peak_vram_mib']} checks={''.join('Y' if v else 'n' for v in rec['checks'].values())}", flush=True)


if __name__ == "__main__":
    main()

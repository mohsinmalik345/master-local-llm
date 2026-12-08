"""Lesson 9.6 lab -- one model (Qwen2.5-0.5B-Instruct), three runtimes, matched settings.

Runtimes and precisions:
  transformers  bf16 safetensors (the reference)
  llama.cpp     F16, Q8_0 and Q4_K_M GGUF via llama-server (-ngl all, one slot)
  ollama        qwen2.5:0.5b (Q4_K_M GGUF) via /api/chat

Matched: identical system+user messages (each runtime renders its own ChatML template), greedy decoding
(temperature 0 / do_sample=False, repetition penalty off), the same max_tokens, one warm-up request per runtime,
batch 1. Measured: client-side TTFT, decode tok/s, GPU memory, prompt-token count (proves the templates match),
and how far each output agrees with the Transformers bf16 output.

Run (through the lab lock; ~2-3 minutes):
  ~/llm-lab/venv/Scripts/python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python \
      modules/09-runtimes/code/three_runtimes_lab.py
"""
import argparse
import gc
import os
import statistics
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from runtime_clients import (PROMPTS, TransformersBackend, gpu_used_mib, llama_server, messages_for,  # noqa: E402
                             ollama_chat_stream, openai_chat_stream)
from llmlab import DEFAULT_MODEL  # noqa: E402
from llmlab.measure import save_result  # noqa: E402
from llmlab.paths import gguf_dir, lab_home  # noqa: E402


def common_prefix_words(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a.split(), b.split()):
        if x != y:
            break
        n += 1
    return n


def run_prompts(fn, prompts, reps):
    """Warm up once, then run each prompt `reps` times. Returns {prompt: [GenResult, ...]}."""
    fn(prompts[0])
    return {p: [fn(p) for _ in range(reps)] for p in prompts}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--prompts", type=int, default=2, help="how many of the standard prompts to use")
    ap.add_argument("--ollama-model", default="qwen2.5:0.5b")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--gguf", nargs="*", default=["fp16", "q8_0", "q4_k_m"])
    ap.add_argument("--hf-dtypes", nargs="*", default=["bf16", "fp32"])
    ap.add_argument("--port", type=int, default=8089)
    args = ap.parse_args()
    prompts = PROMPTS[:args.prompts]
    rows = []  # (label, precision, {prompt: [GenResult]}, memory_mib, mem_note)

    # 1. Transformers: bf16 (the checkpoint's own dtype) and fp32 (a high-precision numerical reference)
    import torch
    for dt in args.hf_dtypes:
        base = gpu_used_mib()
        hf = TransformersBackend(DEFAULT_MODEL, dtype=dt)
        print(f"transformers {dt}: loaded in {hf.load_s:.1f} s")
        res = run_prompts(lambda p: hf.generate(messages_for(p), args.max_tokens), prompts, args.reps)
        used = gpu_used_mib()
        rows.append(("transformers", dt, res, (used - base) if base is not None else None, "nvidia-smi delta"))
        del hf
        gc.collect()
        torch.cuda.empty_cache()

    # 2. llama.cpp
    log_dir = lab_home() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for q in args.gguf:
        path = gguf_dir() / f"qwen2.5-0.5b-instruct-{q}.gguf"
        if not path.exists():
            print(f"skip llama.cpp {q}: {path} missing")
            continue
        base = gpu_used_mib()
        with llama_server(path, args.port, ["-ngl", "all", "-c", "4096", "-np", "1", "--no-webui"],
                          log_dir / f"lab96_{q}.log") as url:
            res = run_prompts(lambda p: openai_chat_stream(url, "qwen", messages_for(p), args.max_tokens,
                                                           backend="llama.cpp"), prompts, args.reps)
            used = gpu_used_mib()
        rows.append(("llama.cpp", q.upper(), res, (used - base) if base is not None else None, "nvidia-smi delta"))

    # 3. Ollama
    try:
        httpx.get(args.ollama_url + "/api/version", timeout=3)
        res = run_prompts(lambda p: ollama_chat_stream(args.ollama_url, args.ollama_model, messages_for(p),
                                                       args.max_tokens, num_ctx=4096), prompts, args.reps)
        ps = [m for m in httpx.get(args.ollama_url + "/api/ps").json()["models"]
              if m["name"].startswith(args.ollama_model)]
        vram = ps[0]["size_vram"] / 2**20 if ps else None
        rows.append(("ollama", "Q4_K_M", res, vram, "/api/ps size_vram"))
        httpx.post(args.ollama_url + "/api/generate", json={"model": args.ollama_model, "keep_alive": 0})
    except httpx.HTTPError as e:
        print(f"skip ollama: {e}")

    # Report
    ref = {p: rows[0][2][p][0].text for p in prompts}  # first row = Transformers bf16
    print(f"\nmax_tokens={args.max_tokens}, greedy, reps={args.reps}, prompts={len(prompts)}\n")
    print(f"{'runtime':<13}{'precision':<10}{'prompt tok':>11}{'TTFT ms':>9}{'decode tok/s':>14}"
          f"{'GPU MiB':>9}{'same as bf16':>14}{'words agree':>13}")
    for label, prec, res, mem, note in rows:
        allr = [r for rs in res.values() for r in rs]
        ttft = statistics.mean(r.ttft_s for r in allr) * 1e3
        dec = statistics.mean(r.decode_tok_s for r in allr if r.decode_tok_s)
        same = sum(res[p][0].text.strip() == ref[p].strip() for p in prompts)
        agree = [f"{common_prefix_words(res[p][0].text, ref[p])}/{len(ref[p].split())}" for p in prompts]
        print(f"{label:<13}{prec:<10}{str(allr[0].prompt_tokens):>11}{ttft:>9.1f}{dec:>14.1f}"
              f"{(f'{mem:.0f}' if mem is not None else 'n/a'):>9}{f'{same}/{len(prompts)}':>14}{' '.join(agree):>13}")
        for r in allr:
            save_result("three_runtimes", vars(r), {
                "model": DEFAULT_MODEL, "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
                "framework": label, "precision": prec, "context": 4096, "batch": 1, "kv_dtype": "f16/bf16",
                "decoding": "greedy", "max_tokens": args.max_tokens, "gpu_mem_mib": mem, "gpu_mem_method": note})
    print("\nOutputs for prompt 1:", repr(prompts[0]))
    for label, prec, res, _, _ in rows:
        print(f"  [{label} {prec}] {res[prompts[0]][0].text!r}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # model text on a cp1252 console
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    main()

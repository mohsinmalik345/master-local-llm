"""Lesson 10.4 -- pick a compatible (engine, weight format, context) for a model and a machine.

Encodes the decision guide of Lesson 10.4 on top of llmlab.vram.estimate(). The rules are HEURISTICS:
  * OS/hardware decides which engines exist (vLLM/SGLang: Linux + NVIDIA CC >= 7.5; MLX: Apple; llama.cpp: all).
  * Users decide the engine class: > 4 concurrent users on Linux/NVIDIA -> a paged-KV server (vLLM);
    otherwise llama.cpp / Ollama (GGUF), or MLX on a Mac.
  * Among that engine's formats, take the highest-precision one whose estimate fits the GPU budget;
    if none fits, GGUF with partial CPU offload when weights fit in VRAM + RAM.

Run:
  ~/llm-lab/venv/Scripts/python modules/10-loading-models/code/choose_stack.py --model Llama-3.1-8B --vram 6 --ram 32
  ... --model Qwen2.5-32B --vram 24 --os linux --users 20 --context 8192
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from llmlab.vram import EXAMPLES, ModelSpec, estimate, kv_cache_bytes, weight_bytes  # noqa: E402

GGUF = ["fp16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"]
VLLM = ["bf16", "fp8", "awq-int4-g128"]          # fp8 needs compute capability >= 8.9 for fast W8A8
MLX = ["bf16", "q8_0", "q6_k", "q4_0"]            # proxies for MLX 8/6/4-bit group quantization


def recommend(spec: ModelSpec, vram_gib: float, ram_gib: float, os_name: str = "windows", users: int = 1,
              context: int = 4096, compute_capability: float = 8.9, kv_dtype: str = "fp16") -> dict:
    if os_name == "mac":
        engine, formats = "MLX (or llama.cpp Metal)", MLX
        vram_gib = 0.70 * ram_gib  # unified memory: macOS lets the GPU wire roughly 2/3-3/4 of RAM by default
    elif os_name == "linux" and users > 4 and compute_capability >= 7.5:
        engine = "vLLM (or SGLang)"
        formats = [f for f in VLLM if f != "fp8" or compute_capability >= 8.9]
    else:
        engine, formats = ("llama.cpp server" if users > 1 else "llama.cpp / Ollama"), GGUF
    rows = []
    for f in formats:
        e = estimate(spec, f, context=context, batch=users, kv_dtype=kv_dtype, prefill_chunk=512,
                     budget_gib=vram_gib)
        rows.append((f, e.total_gib, bool(e.fits)))
    choice = next((r for r in rows if r[2]), None)
    result = {"engine": engine, "format": choice[0] if choice else None, "offload": False, "rows": rows,
              "context": context, "users": users}
    if choice is None and formats is not GGUF:  # server engines cannot offload well -> fall back to GGUF
        result["engine"], rows = "llama.cpp (server engine does not fit)", []
        for f in GGUF:
            e = estimate(spec, f, context=context, batch=users, kv_dtype=kv_dtype, prefill_chunk=512,
                         budget_gib=vram_gib)
            rows.append((f, e.total_gib, bool(e.fits)))
        result["rows"] = rows
        choice = next((r for r in rows if r[2]), None)
        result["format"] = choice[0] if choice else None
    if result["format"] is None:
        kv_gib = kv_cache_bytes(spec, context, kv_dtype, users) / 2**30
        w4 = weight_bytes(spec, "q4_k_m") / 2**30
        if w4 + 1.0 < vram_gib <= w4 + 1.0 + kv_gib:
            # the weights fit; the KV cache for users x context is what does not -> shrink it, do not offload
            result["note"] = (f"q4_k_m weights fit but the KV cache ({kv_gib:.1f} GiB for {users} x {context} tokens) "
                              f"does not: reduce users/context or quantize the KV cache (--kv q8_0 / fp8)")
            return result
        for f in ("q4_k_m", "q3_k_m", "q2_k"):
            w = weight_bytes(spec, f) / 2**30
            if w + kv_gib < vram_gib + 0.6 * ram_gib:
                gpu_share = max(0.0, (vram_gib - 1.0 - kv_gib) / w)
                result.update(engine="llama.cpp with partial offload (-ngl)", format=f, offload=True,
                              gpu_fraction=min(gpu_share, 1.0))
                break
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Llama-3.1-8B", choices=list(EXAMPLES))
    ap.add_argument("--vram", type=float, default=6.0, help="GPU memory you can use, GiB")
    ap.add_argument("--ram", type=float, default=32.0, help="system RAM, GiB")
    ap.add_argument("--os", default="windows", choices=["windows", "linux", "mac"])
    ap.add_argument("--users", type=int, default=1, help="concurrent requests")
    ap.add_argument("--context", type=int, default=4096, help="tokens per request")
    ap.add_argument("--cc", type=float, default=8.9, help="NVIDIA compute capability")
    ap.add_argument("--kv", default="fp16", choices=["fp16", "q8_0", "fp8", "q4_0"])
    a = ap.parse_args()
    r = recommend(EXAMPLES[a.model], a.vram, a.ram, a.os, a.users, a.context, a.cc, a.kv)
    print(f"{a.model} | {a.vram} GiB GPU, {a.ram} GiB RAM, {a.os} | {a.users} user(s) x {a.context} tokens, KV {a.kv}")
    print(f"\n{'format':<16}{'est. GiB':>9}  fits")
    for f, gib, fits in r["rows"]:
        print(f"{f:<16}{gib:>9.2f}  {'yes' if fits else 'no'}")
    if r.get("note"):
        print("\nnote:", r["note"])
    print(f"\nrecommendation: {r['engine']} with {r['format'] or 'nothing that fits'}"
          + (f" (~{100 * r['gpu_fraction']:.0f}% of weights on GPU; expect CPU-bound decode)" if r["offload"] else ""))


if __name__ == "__main__":
    main()

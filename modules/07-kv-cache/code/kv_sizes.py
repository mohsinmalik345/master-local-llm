"""Lesson 7.2: KV-cache sizes -- MHA vs GQA vs MQA vs MLA, growth with context and batch, and how many concurrent
users fit. Pure arithmetic on llmlab.vram (no GPU, no downloads).

    python modules/07-kv-cache/code/kv_sizes.py
    python modules/07-kv-cache/code/kv_sizes.py --budget 24 --weights q4_k_m --model "Llama-3.1-8B"
"""
import argparse
from dataclasses import replace

from llmlab import vram

KiB, GiB = 1024, vram.GiB


def variants_table() -> str:
    """Same 32-layer, 32-query-head, head_dim-128 model; only the K/V sharing scheme changes."""
    base = vram.EXAMPLES["Llama-2-7B (MHA)"]
    rows = [("MHA (32 KV heads)", replace(base, kv_heads=32)), ("GQA-8 (Llama-3 style)", replace(base, kv_heads=8)),
            ("GQA-4", replace(base, kv_heads=4)), ("MQA (1 KV head)", replace(base, kv_heads=1)),
            ("MLA (latent 512 + rope 64)", replace(base, kv_dim_override=512 + 64))]
    mha = vram.kv_cache_bytes(rows[0][1], 1)
    out = ["| Scheme | elements/token/layer | KV/token (FP16) | 32K tokens | vs MHA |", "|---|---|---|---|---|"]
    for name, s in rows:
        b = vram.kv_cache_bytes(s, 1)
        out.append(f"| {name} | {s.kv_dim_override or 2 * s.kv_heads * s.head_dim} | {b / KiB:.0f} KiB | "
                   f"{vram.kv_cache_bytes(s, 32768) / GiB:.2f} GiB | {mha / b:.1f}x smaller |" if b != mha else
                   f"| {name} | {2 * s.kv_heads * s.head_dim} | {b / KiB:.0f} KiB | "
                   f"{vram.kv_cache_bytes(s, 32768) / GiB:.2f} GiB | 1x |")
    return "\n".join(out)


def growth_table(model: str, kv_dtype: str) -> str:
    s = vram.EXAMPLES[model]
    ctxs, batches = [1024, 4096, 8192, 32768, 131072], [1, 4, 16, 64]
    out = [f"| {model} KV ({kv_dtype}) | " + " | ".join(f"batch {b}" for b in batches) + " |",
           "|---|" + "---|" * len(batches)]
    for c in ctxs:
        out.append(f"| {c:,} tokens | " + " | ".join(f"{vram.kv_cache_bytes(s, c, kv_dtype, b) / GiB:.2f} GiB"
                                                    for b in batches) + " |")
    return "\n".join(out)


def users_table(model: str, weights: str, budget: float, overhead: float) -> str:
    """How many concurrent sequences fit = (budget - weights - overhead - activations) / KV per sequence."""
    s = vram.EXAMPLES[model]
    out = [f"| {model} {weights} on {budget:g} GiB: users that fit | " + " | ".join(vram.KV_BYTES) + " |",
           "|---|" + "---|" * len(vram.KV_BYTES)]
    for c in [2048, 8192, 32768, 131072]:
        cells = []
        for dt in vram.KV_BYTES:
            n = 0
            while vram.estimate(s, weights, context=c, kv_dtype=dt, batch=n + 1, prefill_chunk=512,
                                runtime_overhead_gib=overhead, budget_gib=budget).fits and n < 4096:
                n += 1
            cells.append(str(n))
        out.append(f"| {c:,} tokens each | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Llama-3.1-8B", choices=list(vram.EXAMPLES))
    ap.add_argument("--weights", default="q4_k_m", choices=list(vram.WEIGHT_FORMATS))
    ap.add_argument("--budget", type=float, default=24)
    ap.add_argument("--overhead", type=float, default=0.6)
    ap.add_argument("--kv-dtype", default="fp16", choices=list(vram.KV_BYTES))
    a = ap.parse_args()
    print("## 1. Attention variants (32 layers, 32 query heads, head_dim 128)\n")
    print(variants_table())
    print("\n## 2. KV growth with context and batch\n")
    print(growth_table(a.model, a.kv_dtype))
    print("\n## 3. Concurrent sequences that fit (llmlab.vram.estimate, prefill chunk 512)\n")
    print(users_table(a.model, a.weights, a.budget, a.overhead))


if __name__ == "__main__":
    main()

"""Generate the Lesson 6.4 worked-example tables from llmlab.vram (no GPU, no downloads).

Every number is an ESTIMATE: weights and KV cache are exact arithmetic for the stated format, the activation /
overhead / fragmentation terms are llmlab.vram's heuristics (calibrated on the reference machine in Lesson 6.3).

    python modules/06-vram-calculation/code/vram_tables.py                 # all tables, Markdown
    python modules/06-vram-calculation/code/vram_tables.py --models "Llama-3.1-8B" --contexts 8192 16384
"""
import argparse

from llmlab import vram

DEFAULT_MODELS = ["Qwen2.5-7B", "Llama-3.1-8B", "Qwen2.5-14B", "Qwen2.5-32B", "Llama-3.1-70B",
                  "Llama-3.1-405B", "DeepSeek-V3 (MoE+MLA)"]
GPUS = [("8 GiB", 8), ("12 GiB", 12), ("16 GiB", 16), ("24 GiB", 24), ("48 GiB", 48), ("80 GiB", 80), ("2x80 GiB", 160), ("4x80 GiB", 320),
        ("8x80 GiB", 640)]


def fits_on(total_gib: float) -> str:
    """Smallest common GPU budget the total fits in. shortcut: multi-GPU rows assume a perfect split with no per-GPU
    overhead or replicated buffers (Module 14 adds those)."""
    return next((name for name, gib in GPUS if total_gib <= gib), "> 8x80 GiB")


def kv_table(models, kv_dtypes=("fp16", "q8_0", "q4_0")) -> str:
    rows = ["| Model | layers | kv_heads x head_dim | KV/token fp16 | " + " | ".join(f"128K ctx {d}" for d in kv_dtypes) + " |",
            "|---|---|---|---|" + "---|" * len(kv_dtypes)]
    for m in models:
        s = vram.EXAMPLES[m]
        shape = f"latent {s.kv_dim_override}" if s.kv_dim_override else f"{s.kv_heads} x {s.head_dim}"
        per_tok = vram.kv_cache_bytes(s, 1)
        cells = [f"{vram.kv_cache_bytes(s, 131072, d) / vram.GiB:.1f} GiB" for d in kv_dtypes]
        rows.append(f"| {m} | {s.layers} | {shape} | {per_tok / 1024:.0f} KiB | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def model_table(model: str, formats, contexts, kv_dtype: str, prefill_chunk: int, overhead: float) -> str:
    s = vram.EXAMPLES[model]
    rows = [f"**{model}** ({s.params / 1e9:.1f}B params, KV {kv_dtype}, prefill chunk {prefill_chunk}, "
            f"runtime overhead {overhead} GiB)", "",
            "| Weights | Context | Weights GiB | KV GiB | Act.+frag GiB | Overhead GiB | **Total GiB** | Smallest fit |",
            "|---|---|---|---|---|---|---|---|"]
    for f in formats:
        for c in contexts:
            e = vram.estimate(s, f, context=c, kv_dtype=kv_dtype, prefill_chunk=prefill_chunk,
                              runtime_overhead_gib=overhead)
            rows.append(f"| {f} | {c // 1024}K | {e.weights_gib:.1f} | {e.kv_cache_gib:.2f} | {e.activations_gib:.2f} | "
                        f"{e.overhead_gib:.1f} | **{e.total_gib:.1f}** | {fits_on(e.total_gib)} |")
    return "\n".join(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=list(vram.EXAMPLES))
    p.add_argument("--formats", nargs="+", default=["bf16", "q8_0", "q4_k_m", "nf4"], choices=list(vram.WEIGHT_FORMATS))
    p.add_argument("--contexts", nargs="+", type=int, default=[4096, 32768, 131072])
    p.add_argument("--kv-dtype", default="fp16", choices=list(vram.KV_BYTES))
    p.add_argument("--prefill-chunk", type=int, default=512, help="tokens per forward pass during prefill")
    p.add_argument("--overhead", type=float, default=0.6, help="runtime overhead GiB (calibrate: Lesson 6.3)")
    a = p.parse_args()

    print("## KV cache per token and at 128K context (one sequence)\n")
    print(kv_table(a.models))
    for m in a.models:
        print("\n" + model_table(m, a.formats, a.contexts, a.kv_dtype, a.prefill_chunk, a.overhead))


if __name__ == "__main__":
    main()

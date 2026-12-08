"""Compute the numbers behind Module 16's decision tables (CPU-only, no model download, no GPU).

Every figure comes from llmlab.vram (Module 6): weights and KV are exact arithmetic for the stated format;
activations/overhead are heuristics; decode tok/s values are memory-bandwidth UPPER BOUNDS (real engines reach
roughly 50-85% of them, Module 13). Multi-GPU and CPU/GPU-hybrid rows add the simple models documented below.

Usage:
    python profile_table.py                         # profiles A-F x all hardware targets (lesson 16.2)
    python profile_table.py --sweep --hardware 24g  # memory-matched model-size vs bit-width sweep (lesson 16.1)
    python profile_table.py --sweep --hardware 8g --models Llama-3.1-8B --formats bf16 q8_0 q6_k q4_k_m q3_k_m
    python profile_table.py --hybrid                # CPU/GPU split examples (profile F)
"""
from __future__ import annotations

import argparse
import math

from llmlab import vram
from llmlab.vram import GiB

# Hardware targets. VRAM / bandwidth are datasheet values except the reference machine (measured copy bandwidth).
# usable_gib = memory the model may use: VRAM minus `--margin` for the desktop/driver, Apple unified memory at the
# default GPU wired limit (~70%, heuristic), CPU-only RAM minus OS + apps (heuristic).
HARDWARE = {
    "ref6g": dict(label="Reference: RTX 1000 Ada Laptop 6 GiB", vram=6, gpus=1, bw=134, kind="gpu"),
    "8g": dict(label="8 GiB GPU (e.g. RTX 4060, 272 GB/s)", vram=8, gpus=1, bw=272, kind="gpu"),
    "12g": dict(label="12 GiB GPU (e.g. RTX 3060 12GB, 360 GB/s)", vram=12, gpus=1, bw=360, kind="gpu"),
    "24g": dict(label="24 GiB GPU (e.g. RTX 4090, 1008 GB/s)", vram=24, gpus=1, bw=1008, kind="gpu"),
    "2x24g": dict(label="2 x 24 GiB (e.g. 2x RTX 3090, 936 GB/s each, PCIe)", vram=24, gpus=2, bw=936, kind="gpu"),
    "apple32": dict(label="Apple 32 GB unified (e.g. M4 Pro, 273 GB/s)", vram=29.8 * 0.70, gpus=1, bw=273,
                    kind="apple"),
    "cpu32": dict(label="CPU-only, 32 GB DDR5-5600 dual channel (89.6 GB/s peak)", vram=24, gpus=1, bw=89.6,
                  kind="cpu"),
}

# Extra architectures (config.json values from the Hugging Face Hub, fetched 2026-12-04).
_QWEN3 = dict(model_type="qwen3", vocab_size=151936, head_dim=128, num_attention_heads=32)
EXTRA = {
    "Qwen3-4B": vram.from_hf_config({**_QWEN3, "hidden_size": 2560, "num_hidden_layers": 36,
                                     "num_key_value_heads": 8, "intermediate_size": 9728,
                                     "tie_word_embeddings": True}, "Qwen3-4B"),
    "Qwen3-8B": vram.from_hf_config({**_QWEN3, "hidden_size": 4096, "num_hidden_layers": 36,
                                     "num_key_value_heads": 8, "intermediate_size": 12288}, "Qwen3-8B"),
    "Qwen3-30B-A3B (MoE)": vram.from_hf_config({**_QWEN3, "hidden_size": 2048, "num_hidden_layers": 48,
                                                "num_key_value_heads": 4, "intermediate_size": 6144,
                                                "moe_intermediate_size": 768, "num_experts": 128,
                                                "num_experts_per_tok": 8}, "Qwen3-30B-A3B (MoE)"),
}
MODELS = {**vram.EXAMPLES, **EXTRA}

# (profile, hardware, model, weight format, context, kv dtype, concurrent sequences, prefill chunk per sequence)
# Throughput rows use chunk x seqs ~= 4-8K tokens per step, like vLLM's max_num_batched_tokens budget.
PROFILES = [
    ("A max accuracy", "ref6g", "Qwen2.5-0.5B", "bf16", 32768, "fp16", 1, 512),
    ("A max accuracy", "8g", "Qwen3-4B", "q8_0", 16384, "fp16", 1, 512),
    ("A max accuracy", "12g", "Llama-3.1-8B", "q8_0", 8192, "fp16", 1, 512),
    ("A max accuracy", "24g", "Qwen3-8B", "bf16", 16384, "fp16", 1, 2048),
    ("A max accuracy", "2x24g", "Qwen2.5-32B", "q8_0", 16384, "fp16", 1, 2048),
    ("A max accuracy", "apple32", "Qwen2.5-14B", "q8_0", 8192, "fp16", 1, 512),
    ("A max accuracy", "cpu32", "Qwen3-8B", "q8_0", 8192, "fp16", 1, 512),
    ("B balanced", "ref6g", "Qwen3-4B", "q4_k_m", 8192, "fp16", 1, 512),
    ("B balanced", "8g", "Llama-3.1-8B", "q4_k_m", 16384, "fp16", 1, 512),
    ("B balanced", "12g", "Qwen2.5-14B", "q4_k_m", 8192, "fp16", 1, 512),
    ("B balanced", "24g", "Qwen2.5-32B", "q4_k_m", 16384, "q8_0", 1, 512),
    ("B balanced", "2x24g", "Llama-3.1-70B", "q4_k_m", 8192, "q8_0", 1, 512),
    ("B balanced", "apple32", "Qwen2.5-32B", "q4_k_m", 8192, "q8_0", 1, 512),
    ("B balanced", "cpu32", "Qwen3-30B-A3B (MoE)", "q4_k_m", 8192, "fp16", 1, 512),
    ("C min VRAM", "ref6g", "Llama-3.1-8B", "q3_k_m", 4096, "q8_0", 1, 512),
    ("C min VRAM", "8g", "Qwen2.5-14B", "q2_k", 4096, "q8_0", 1, 512),
    ("C min VRAM", "12g", "Qwen2.5-32B", "iq2_xxs", 4096, "q8_0", 1, 512),
    ("C min VRAM", "24g", "Llama-3.1-70B", "iq2_xxs", 4096, "q8_0", 1, 512),
    ("C min VRAM", "2x24g", "Llama-3.1-70B", "q3_k_m", 8192, "q8_0", 1, 512),
    ("C min VRAM", "apple32", "Llama-3.1-70B", "iq2_xxs", 4096, "q8_0", 1, 512),
    ("C min VRAM", "cpu32", "Qwen2.5-32B", "q4_k_m", 4096, "q8_0", 1, 512),
    ("D max throughput", "ref6g", "Qwen2.5-0.5B", "q8_0", 4096, "fp16", 16, 256),
    ("D max throughput", "8g", "Qwen3-4B", "awq-int4-g128", 4096, "fp8", 8, 512),
    ("D max throughput", "12g", "Llama-3.1-8B", "awq-int4-g128", 4096, "fp8", 8, 512),
    ("D max throughput", "24g", "Llama-3.1-8B", "fp8", 4096, "fp8", 24, 256),
    ("D max throughput", "2x24g", "Qwen2.5-32B", "awq-int4-g128", 4096, "fp8", 24, 256),
    ("D max throughput", "apple32", "Qwen3-8B", "q4_k_m", 4096, "fp16", 8, 512),
    ("D max throughput", "cpu32", "Qwen3-4B", "q4_k_m", 2048, "fp16", 4, 512),
    ("E long context", "ref6g", "Qwen2.5-0.5B", "q8_0", 131072, "q8_0", 1, 512),
    ("E long context", "8g", "Llama-3.1-8B", "q4_k_m", 32768, "q8_0", 1, 512),
    ("E long context", "12g", "Llama-3.1-8B", "q4_k_m", 65536, "q8_0", 1, 512),
    ("E long context", "24g", "Llama-3.1-8B", "q8_0", 131072, "q8_0", 1, 512),
    ("E long context", "2x24g", "Qwen2.5-32B", "q4_k_m", 131072, "q8_0", 1, 512),
    ("E long context", "apple32", "Qwen3-8B", "q4_k_m", 40960, "fp16", 1, 512),
    ("E long context", "cpu32", "Llama-3.1-8B", "q4_k_m", 65536, "q8_0", 1, 512),
]


def budget(hw: dict, margin: float) -> float:
    per_gpu = hw["vram"] - (margin if hw["kind"] == "gpu" else 0)
    return per_gpu * hw["gpus"]


def overhead(hw: dict) -> float:
    # CUDA context + libraries per GPU (heuristic, Module 6); CPU/Metal runtimes need less.
    return 0.6 * hw["gpus"] if hw["kind"] == "gpu" else 0.3


def bounds(spec, fmt, ctx, kv, batch, hw) -> tuple[float, float | None]:
    """(layer-split / single-device bound, tensor-parallel bound). TP: every GPU reads 1/n of the bytes in
    parallel, so the ideal bound scales with n -- before subtracting all-reduce time (Module 14)."""
    one = vram.decode_tok_s_upper_bound(spec, fmt, ctx, hw["bw"], kv, batch)
    return one, (one * hw["gpus"] if hw["gpus"] > 1 else None)


def max_batch(spec, fmt, ctx, kv, chunk, bud, ovh) -> int:
    b = 0
    while b < 1024 and vram.estimate(spec, fmt, ctx, b + 1, kv, chunk, ovh, budget_gib=bud).fits:
        b += 1
    return b


def profiles_table(margin: float) -> None:
    print("| profile | hardware | model | weights | ctx | KV | seqs | weights GiB | KV GiB | total GiB | usable GiB"
          " | fits | max ctx @1 seq | max seqs @ctx | decode bound tok/s (aggregate) |")
    print("|" + "---|" * 15)
    for prof, hw_key, model, fmt, ctx, kv, batch, chunk in PROFILES:
        hw, spec = HARDWARE[hw_key], MODELS[model]
        bud, ovh = budget(hw, margin), overhead(hw)
        e = vram.estimate(spec, fmt, ctx, batch, kv, chunk, ovh, budget_gib=bud)
        mctx = vram.max_context(spec, bud, weight_format=fmt, kv_dtype=kv, prefill_chunk=chunk,
                                runtime_overhead_gib=ovh)
        mb = max_batch(spec, fmt, ctx, kv, chunk, bud, ovh)
        one, tp = bounds(spec, fmt, ctx, kv, batch, hw)
        bound = f"{one:,.0f}" + (f" layer / {tp:,.0f} TP-ideal" if tp else "")
        print(f"| {prof} | {hw_key} | {model} | {fmt} | {ctx:,} | {kv} | {batch} | {e.weights_gib:.2f} | "
              f"{e.kv_cache_gib:.2f} | {e.total_gib:.2f} | {bud:.1f} | {'yes' if e.fits else 'NO'} | "
              f"{mctx:,} | {mb} | {bound} |")


def sweep(hw_key: str, models: list[str], formats: list[str], ctx: int, kv: str, margin: float) -> None:
    hw = HARDWARE[hw_key]
    bud, ovh = budget(hw, margin), overhead(hw)
    print(f"{hw['label']}: usable {bud:.1f} GiB, context {ctx:,}, KV {kv}, 1 sequence, prefill chunk 512\n")
    print("| model | format | bits/w | weights GiB | total GiB | fits | max ctx | decode bound tok/s |")
    print("|---|---|---|---|---|---|---|---|")
    for m in models:
        spec = MODELS[m]
        for fmt in formats:
            e = vram.estimate(spec, fmt, ctx, 1, kv, 512, ovh, budget_gib=bud)
            mctx = vram.max_context(spec, bud, weight_format=fmt, kv_dtype=kv, prefill_chunk=512,
                                    runtime_overhead_gib=ovh)
            one, _ = bounds(spec, fmt, ctx, kv, 1, hw)
            bpw = vram.WEIGHT_FORMATS[fmt].bits_per_weight
            print(f"| {m} | {fmt} | {bpw:g} | {e.weights_gib:.2f} | {e.total_gib:.2f} | "
                  f"{'yes' if e.fits else 'NO'} | {mctx:,} | {one:,.0f} |")


def hybrid_dense(spec, fmt, ctx, kv, vram_gib, gpu_bw, cpu_bw) -> dict:
    """llama.cpp -ngl N: N of L layers (weights + their KV) on the GPU, the rest in RAM.
    Per token the GPU streams its share and the CPU streams the rest, one after the other, so the times add
    (a harmonic mean of the two bandwidths, weighted by bytes). shortcut: ignores PCIe activation transfers and
    the output layer's placement; good to ~10-20%, calibrate with llama-bench -ngl sweeps."""
    L = spec.layers
    per_layer = (vram.weight_bytes(spec, fmt) + vram.kv_cache_bytes(spec, ctx, kv)) / L
    act = vram.activation_bytes(spec, 512)
    free = vram_gib * GiB - 0.6 * GiB - act
    ngl = max(0, min(L, math.floor(free / per_layer)))
    gpu_b, cpu_b = ngl * per_layer, (L - ngl) * per_layer
    t = gpu_b / (gpu_bw * 1e9) + cpu_b / (cpu_bw * 1e9)
    return dict(ngl=ngl, gpu_gib=gpu_b / GiB, cpu_gib=cpu_b / GiB, tok_s=1 / t)


def hybrid_moe_experts_on_cpu(spec, fmt, ctx, kv, gpu_bw, cpu_bw, n_exp, k, moe_inter) -> dict:
    """llama.cpp --cpu-moe: all routed-expert weights in RAM, attention/router/embeddings + KV on the GPU.
    Per token the CPU reads only the k ACTIVE experts per layer -- the reason MoE + CPU offload works."""
    bpw = vram.WEIGHT_FORMATS[fmt].bits_per_weight / 8
    expert_params = spec.layers * 3 * spec.hidden * moe_inter * n_exp
    active_expert = spec.layers * 3 * spec.hidden * moe_inter * k
    gpu_w = (spec.params - expert_params) * bpw
    kvb = vram.kv_cache_bytes(spec, ctx, kv)
    t = (gpu_w + kvb) / (gpu_bw * 1e9) + active_expert * bpw / (cpu_bw * 1e9)
    return dict(gpu_gib=(gpu_w + kvb) / GiB, cpu_gib=expert_params * bpw / GiB, tok_s=1 / t)


def hybrid_table(cpu_bw: float) -> None:
    print(f"CPU/GPU hybrid (profile F). CPU RAM bandwidth assumed {cpu_bw} GB/s (dual-channel DDR5-5600 peak).\n")
    print("| case | GPU | model | format | ctx | layers on GPU | GiB on GPU | GiB in RAM | decode bound tok/s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for hw_key, model, fmt in [("8g", "Qwen2.5-14B", "q4_k_m"), ("8g", "Qwen2.5-32B", "q4_k_m"),
                               ("12g", "Qwen2.5-32B", "q4_k_m"), ("24g", "Llama-3.1-70B", "q4_k_m"),
                               ("ref6g", "Llama-3.1-8B", "q4_k_m")]:
        hw, spec = HARDWARE[hw_key], MODELS[model]
        r = hybrid_dense(spec, fmt, 8192, "fp16", hw["vram"] - 0.5, hw["bw"], cpu_bw)
        print(f"| dense -ngl | {hw_key} | {model} | {fmt} | 8,192 | {r['ngl']}/{spec.layers} | {r['gpu_gib']:.1f} | "
              f"{r['cpu_gib']:.1f} | {r['tok_s']:.1f} |")
    spec = MODELS["Qwen3-30B-A3B (MoE)"]
    for hw_key in ("ref6g", "8g", "12g"):
        hw = HARDWARE[hw_key]
        r = hybrid_moe_experts_on_cpu(spec, "q4_k_m", 8192, "fp16", hw["bw"], cpu_bw, 128, 8, 768)
        fits = r["gpu_gib"] + 0.6 <= hw["vram"] - 0.5
        print(f"| MoE --cpu-moe | {hw_key} | Qwen3-30B-A3B | q4_k_m | 8,192 | all (experts in RAM)"
              f"{'' if fits else ' NO FIT'} | {r['gpu_gib']:.1f} | {r['cpu_gib']:.1f} | {r['tok_s']:.1f} |")
    r = vram.decode_tok_s_upper_bound(spec, "q4_k_m", 8192, cpu_bw)
    print(f"| MoE CPU-only | cpu32 | Qwen3-30B-A3B | q4_k_m | 8,192 | 0 | 0.0 | "
          f"{vram.weight_bytes(spec, 'q4_k_m') / GiB:.1f} | {r:.1f} |")


def _self_check() -> None:
    s = MODELS["Llama-3.1-8B"]
    r = hybrid_dense(s, "q4_k_m", 4096, "fp16", 100, 1000, 100)  # everything fits -> pure GPU bound
    assert r["ngl"] == s.layers and abs(r["tok_s"] - vram.decode_tok_s_upper_bound(s, "q4_k_m", 4096, 1000)) < 1e-6
    assert hybrid_dense(s, "q4_k_m", 4096, "fp16", 0.1, 1000, 100)["ngl"] == 0
    assert 3.2e9 < MODELS["Qwen3-30B-A3B (MoE)"].active_params < 3.5e9  # model card: 3.3B active


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", action="store_true", help="model x format sweep on one hardware target")
    p.add_argument("--hybrid", action="store_true", help="CPU/GPU offload table (profile F)")
    p.add_argument("--hardware", default="24g", choices=sorted(HARDWARE))
    p.add_argument("--models", nargs="+", default=["Qwen2.5-7B", "Qwen2.5-14B", "Qwen2.5-32B", "Llama-3.1-70B"],
                   choices=sorted(MODELS), metavar="MODEL")
    p.add_argument("--formats", nargs="+", default=["bf16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"],
                   choices=sorted(vram.WEIGHT_FORMATS), metavar="FMT")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--kv-dtype", default="fp16", choices=sorted(vram.KV_BYTES))
    p.add_argument("--margin", type=float, default=0.5, help="GiB per GPU left for desktop/driver (default 0.5)")
    p.add_argument("--cpu-bw", type=float, default=89.6, help="CPU RAM bandwidth GB/s for --hybrid")
    a = p.parse_args()
    _self_check()
    if a.sweep:
        sweep(a.hardware, a.models, a.formats, a.context, a.kv_dtype, a.margin)
    elif a.hybrid:
        hybrid_table(a.cpu_bw)
    else:
        for k, hw in HARDWARE.items():
            print(f"- {k}: {hw['label']}")
        print()
        profiles_table(a.margin)


if __name__ == "__main__":
    main()

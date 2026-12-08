"""Multi-GPU planner: per-GPU VRAM and a decode-speed model for tensor vs pipeline (layer) parallelism.

Memory terms come from llmlab.vram (exact arithmetic for weights and KV, heuristics for the rest).
Speed model (single sequence, decode, HEURISTIC -- an upper-bound style estimate, not a benchmark):
  one GPU      t = (W + KV) / BW_mem
  TP over t    t = (W + KV_per_gpu) / t / BW_mem ... per GPU, in parallel
                 + 2 * L * allreduce(batch * hidden * 2 bytes)        two all-reduces per layer
  PP over p    t = (W + KV) / BW_mem + (p-1) * hop                     stages run one after another
  ring all-reduce of N bytes on t GPUs: 2(t-1) * alpha + 2(t-1)/t * N / B_link
alpha (per-step latency) and B_link are the interconnect presets below; they are assumptions, override them.

Usage:
  python multi_gpu_plan.py                       # worked scenarios used in lessons 14.2 and 14.3
  python multi_gpu_plan.py --model Llama-3.1-70B --format q4_k_m --gpus 2 --vram 24 --mem-bw 936 --link pcie4x16
"""
from __future__ import annotations

import argparse

from llmlab import vram

GiB = 2**30
# name: (bandwidth GB/s per direction usable by a collective, per-step latency in microseconds) -- ASSUMPTIONS.
# PCIe 4.0 x16 is 31.5 GB/s raw per direction; ~22-25 achievable. Consumer GeForce cards usually have
# peer-to-peer disabled, so traffic bounces through host RAM (lower bandwidth, higher latency).
LINKS = {
    "pcie3x16": (12.0, 15.0),
    "pcie4x8-no-p2p": (10.0, 25.0),
    "pcie4x16": (22.0, 10.0),
    "pcie5x16": (45.0, 8.0),
    "nvlink-3090": (50.0, 5.0),     # RTX 3090 NVLink bridge: 112.5 GB/s total bidirectional (4 links)
    "nvlink3-a100": (240.0, 3.0),   # 600 GB/s total bidirectional = 300 per direction, ~80% achievable
    "nvlink4-h100": (360.0, 3.0),   # 900 GB/s total bidirectional = 450 per direction, ~80% achievable
}


def allreduce_s(n_bytes: float, gpus: int, link: str) -> float:
    if gpus == 1:
        return 0.0
    bw, alpha_us = LINKS[link]
    return 2 * (gpus - 1) * alpha_us * 1e-6 + 2 * (gpus - 1) / gpus * n_bytes / (bw * 1e9)


def plan(spec: vram.ModelSpec, fmt: str, context: int, batch: int, gpus: int, vram_gib: float,
         mem_bw: float, link: str, kv_dtype: str = "fp16", overhead_gib: float = 0.8) -> dict:
    W = vram.weight_bytes(spec, fmt)
    KV = vram.kv_cache_bytes(spec, context, kv_dtype, batch)
    act = vram.activation_bytes(spec, 512, batch)           # chunked prefill of 512 tokens (llama.cpp default ubatch 512)
    emb_one = spec.vocab * spec.hidden * vram.WEIGHT_FORMATS[fmt].bits_per_weight / 8 \
        if vram.WEIGHT_FORMATS[fmt].quantizes_embeddings else spec.vocab * spec.hidden * 2
    # TP: every linear layer (and vocab-parallel embedding/lm_head) is split t ways; KV heads split, or
    # replicated when there are fewer KV heads than GPUs.
    kv_frac = max(1 / gpus, 1 / spec.kv_heads)
    tp_gpu = W / gpus + KV * kv_frac + act + overhead_gib * GiB
    # PP (llama.cpp --split-mode layer): layers divided; stage 0 also holds the input embedding,
    # the last stage holds the output head. Report the worst stage.
    body = W - emb_one * (1 if spec.tied_embeddings else 2)
    pp_last = body / gpus + emb_one + KV / gpus + act + overhead_gib * GiB
    one = W + KV + act + overhead_gib * GiB

    mem_one = (W * (spec.active_params or spec.params) / spec.params + KV) / (mem_bw * 1e9)
    msg = batch * spec.hidden * 2                            # fp16 hidden state per sequence
    comm = 2 * spec.layers * allreduce_s(msg, gpus, link)
    t_tp = (W * (spec.active_params or spec.params) / spec.params / gpus + KV * kv_frac) / (mem_bw * 1e9) + comm
    t_pp = mem_one + (gpus - 1) * allreduce_s(msg, 2, link) / 2   # one point-to-point hop per stage boundary
    return {"weights_gib": W / GiB, "kv_gib": KV / GiB, "one_gpu_gib": one / GiB, "tp_per_gpu_gib": tp_gpu / GiB,
            "pp_worst_gpu_gib": pp_last / GiB, "fits_one": one <= vram_gib * GiB,
            "fits_tp": tp_gpu <= vram_gib * GiB, "fits_pp": pp_last <= vram_gib * GiB,
            "allreduce_bytes_per_token_per_layer": 2 * msg, "comm_ms_per_token": comm * 1e3,
            "tok_s_one": batch / mem_one, "tok_s_tp": batch / t_tp, "tok_s_pp": batch / t_pp}


def show(name, fmt, context, batch, gpus, vram_gib, mem_bw, link, kv_dtype="fp16"):
    spec = vram.EXAMPLES[name]
    r = plan(spec, fmt, context, batch, gpus, vram_gib, mem_bw, link, kv_dtype)
    yn = lambda b: "fits" if b else "DOES NOT FIT"  # noqa: E731
    print(f"\n## {name} {fmt}, context {context}, batch {batch}, {gpus} x {vram_gib} GiB @ {mem_bw} GB/s, link {link}")
    print(f"  weights {r['weights_gib']:.2f} GiB, KV {r['kv_gib']:.2f} GiB ({kv_dtype})")
    print(f"  one GPU          : {r['one_gpu_gib']:7.2f} GiB  {yn(r['fits_one'])}")
    print(f"  TP={gpus} per GPU     : {r['tp_per_gpu_gib']:7.2f} GiB  {yn(r['fits_tp'])}")
    print(f"  PP={gpus} worst stage : {r['pp_worst_gpu_gib']:7.2f} GiB  {yn(r['fits_pp'])}")
    print(f"  all-reduce payload {r['allreduce_bytes_per_token_per_layer']:,} B per token per layer "
          f"(2 x {r['allreduce_bytes_per_token_per_layer']//2:,}); TP comm {r['comm_ms_per_token']:.3f} ms/token")
    print(f"  decode upper bounds (tok/s, aggregate): one GPU {r['tok_s_one']:7.1f} (if it fit) | "
          f"TP {r['tok_s_tp']:7.1f} | PP {r['tok_s_pp']:7.1f}")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=vram.EXAMPLES)
    ap.add_argument("--format", default="q4_k_m", choices=vram.WEIGHT_FORMATS)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--vram", type=float, default=24, help="GiB per GPU")
    ap.add_argument("--mem-bw", type=float, default=936, help="GB/s per GPU (RTX 3090 = 936)")
    ap.add_argument("--link", choices=LINKS, default="pcie4x16")
    ap.add_argument("--kv-dtype", default="fp16", choices=vram.KV_BYTES)
    ap.add_argument("--alpha-us", type=float, help="override the link's per-step latency (microseconds)")
    a = ap.parse_args()
    if a.alpha_us is not None:
        LINKS[a.link] = (LINKS[a.link][0], a.alpha_us)
    if a.model:
        show(a.model, a.format, a.context, a.batch, a.gpus, a.vram, a.mem_bw, a.link, a.kv_dtype)
        return
    print("Interconnect presets (GB/s per direction, per-step latency us) -- assumptions:", LINKS)
    # 1. a 70B model that cannot fit one 24 GiB card
    for link in ("pcie4x16", "nvlink-3090"):
        show("Llama-3.1-70B", "q4_k_m", 8192, 1, 2, 24, 936, link)
    # 2. an 8B model that already fits: splitting it buys little on PCIe
    for link in ("pcie4x8-no-p2p", "nvlink4-h100"):
        show("Llama-3.1-8B", "bf16", 8192, 1, 2, 24, 936 if "pcie" in link else 3350, link)
    # 3. a tiny model: communication latency dominates
    show("Qwen2.5-0.5B", "bf16", 4096, 1, 2, 6, 192, "pcie4x8-no-p2p")
    # 4. 70B bf16 on 4 x H100 80 GB with 16 concurrent sequences
    show("Llama-3.1-70B", "bf16", 8192, 16, 4, 80, 3350, "nvlink4-h100")


if __name__ == "__main__":
    main()

"""Lesson 13.1 -- Measure a GPU's roofline and place real LLM kernels on it.

1. Measures the two ceilings (or reuses Module 3's saved measurements with --from-m03):
     peak bandwidth  B  (GB/s)       large device-to-device copy, bytes read + written
     peak compute    P  (TFLOP/s)    fp16 4096^3 matmul on tensor cores
2. Times a transformer linear layer (Qwen2.5-1.5B gate_proj: K=1536 -> N=8960) for M = 1..4096 tokens
   (M=1 is a decode GEMV; M=512+ is prefill GEMM), plus one decode-attention step over a 4096-token KV cache.
3. Computes each kernel's arithmetic intensity AI = FLOPs / bytes moved and plots achieved vs attainable
   performance  min(P, AI * B)  on log-log axes. Saves a PNG.

Run:
    python tools/gpu_lock_run.py python modules/13-performance-engineering/code/roofline.py
    python modules/13-performance-engineering/code/roofline.py --theory   # formulas only, no GPU
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

HERE = Path(__file__).resolve().parent


def gemm_flops(m: int, n: int, k: int) -> float:
    return 2.0 * m * n * k


def gemm_bytes(m: int, n: int, k: int, w_bytes: float = 2.0, a_bytes: float = 2.0) -> float:
    """Minimum traffic: read weights (k x n) once, read activations (m x k), write output (m x n)."""
    return w_bytes * k * n + a_bytes * (m * k + m * n)


def gemm_ai(m: int, n: int, k: int, w_bytes: float = 2.0, a_bytes: float = 2.0) -> float:
    return gemm_flops(m, n, k) / gemm_bytes(m, n, k, w_bytes, a_bytes)


def decode_attention_ai(q_heads: int, kv_heads: int, kv_bytes: float = 2.0) -> float:
    """One new token attending to n cached tokens: 4*Hq*n*d FLOPs over 2*Hkv*n*d*kv_bytes bytes -> n, d cancel."""
    return 4 * q_heads / (2 * kv_heads * kv_bytes)


def attainable_tflops(ai: float, peak_tflops: float, bw_gbs: float) -> float:
    return min(peak_tflops, ai * bw_gbs / 1000)


def ridge_point(peak_tflops: float, bw_gbs: float) -> float:
    """AI (FLOP/byte) where the bandwidth slope meets the compute ceiling."""
    return peak_tflops * 1000 / bw_gbs


def theory(peak=18.0, bw=165.0):
    print(f"Ridge point for P={peak} TFLOP/s, B={bw} GB/s: {ridge_point(peak, bw):.0f} FLOP/byte")
    print(f"{'M tokens':>9}{'AI fp16 W':>11}{'AI int4 W':>11}{'bound':>9}{'attainable TFLOP/s':>20}")
    for m in (1, 4, 16, 64, 128, 256, 1024, 4096):
        ai16, ai4 = gemm_ai(m, 8960, 1536), gemm_ai(m, 8960, 1536, w_bytes=0.5625)
        bound = "memory" if ai16 < ridge_point(peak, bw) else "compute"
        print(f"{m:>9}{ai16:11.1f}{ai4:11.1f}{bound:>9}{attainable_tflops(ai16, peak, bw):20.2f}")
    print(f"decode attention AI (Qwen2.5-1.5B: 12 q heads / 2 kv heads, fp16 KV): {decode_attention_ai(12, 2):.1f}")


def cuda_time_ms(fn, reps=20):
    import torch
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def measure(args):
    import torch
    import torch.nn.functional as F
    if not torch.cuda.is_available():
        raise SystemExit("Measuring needs a CUDA GPU. Use --theory for the formulas only.")
    dev = "cuda"
    if args.from_m03:
        from llmlab.measure import load_results
        mm, bwr = load_results("m03_matmul_tflops"), load_results("m03_bandwidth")
        if not mm or not bwr:
            raise SystemExit("No Module 3 results found; run without --from-m03 to measure here.")
        peak = max(r["result"].get("fp16", 0) for r in mm)
        bw = max(v for r in bwr for k, v in r["result"].items() if k.endswith("_1024MiB"))
        src = "Module 3 saved results"
    else:
        a = torch.randn(256 * 2**20, dtype=torch.float16, device=dev)   # 512 MiB, far larger than L2
        b = torch.empty_like(a)
        copy = 2 * a.numel() * 2 / (cuda_time_ms(lambda: b.copy_(a)) / 1e3) / 1e9      # read + write
        read = a.numel() * 2 / (cuda_time_ms(lambda: a.sum()) / 1e3) / 1e9             # read-only (a reduction)
        bw = max(copy, read)   # weight streaming is read-dominated, so the read ceiling is the relevant one
        print(f"bandwidth: copy {copy:.0f} GB/s, read-only {read:.0f} GB/s -> using {bw:.0f}")
        del a, b
        x = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
        peak = gemm_flops(4096, 4096, 4096) / (cuda_time_ms(lambda: x @ x) / 1e3) / 1e12
        del x
        src = "measured now"
    print(f"GPU: {torch.cuda.get_device_name()}  ceilings ({src}): B = {bw:.0f} GB/s, P = {peak:.1f} TFLOP/s fp16, "
          f"ridge = {ridge_point(peak, bw):.0f} FLOP/byte")
    K, N = 1536, 8960
    # 8 copies (8 x 26 MiB) cycled per call: one 26 MiB weight would stay resident in the 24 MiB L2 cache between
    # repeated calls and we would measure L2, not VRAM bandwidth. In a real model consecutive layers differ too.
    ws = [torch.randn(N, K, device=dev, dtype=torch.float16) for _ in range(8)]
    nxt = itertools.cycle(ws).__next__
    pts = []
    print(f"{'kernel':<26}{'AI':>8}{'ms':>9}{'TFLOP/s':>9}{'GB/s':>8}{'% of roof':>10}")
    for m in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]:
        xa = torch.randn(m, K, device=dev, dtype=torch.float16)
        ms = cuda_time_ms(lambda: F.linear(xa, nxt()), reps=40)
        tf = gemm_flops(m, N, K) / (ms / 1e3) / 1e12
        ai = gemm_ai(m, N, K)
        gbs = gemm_bytes(m, N, K) / (ms / 1e3) / 1e9
        roof = attainable_tflops(ai, peak, bw)
        pts.append((f"linear M={m}", ai, tf))
        print(f"{'linear M=' + str(m):<26}{ai:8.1f}{ms:9.3f}{tf:9.2f}{gbs:8.0f}{100 * tf / roof:10.0f}")
    # decode attention: 1 query token, 12 q heads / 2 kv heads, d=128, 4096 cached tokens
    n, d = 4096, 128
    q = torch.randn(1, 12, 1, d, device=dev, dtype=torch.float16)
    k = torch.randn(1, 2, n, d, device=dev, dtype=torch.float16)
    v = torch.randn_like(k)
    ms = cuda_time_ms(lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True))
    fl, by = 4 * 12 * n * d, 2 * 2 * n * d * 2
    ai, tf = fl / by, fl / (ms / 1e3) / 1e12
    pts.append(("decode attn n=4096", ai, tf))
    print(f"{'decode attn n=4096':<26}{ai:8.1f}{ms:9.3f}{tf:9.3f}{by / (ms / 1e3) / 1e9:8.0f}"
          f"{100 * tf / attainable_tflops(ai, peak, bw):10.0f}")
    plot(pts, peak, bw, torch.cuda.get_device_name(), Path(args.out))


def plot(pts, peak, bw, gpu, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, aqua, ink, grid = "#257de0", "#f47230", "#00b894", "#333333", "#dddddd"
    fig, ax = plt.subplots(figsize=(8, 5), dpi=130)
    xs = [2 ** (i / 8) for i in range(-24, 112)]
    ax.plot(xs, [attainable_tflops(x, peak, bw) for x in xs], color=ink, lw=2, label="attainable = min(P, AI x B)")
    lin = [(ai, tf) for name, ai, tf in pts if name.startswith("linear")]
    ax.plot([p[0] for p in lin], [p[1] for p in lin], "o-", color=blue, lw=2, ms=6,
            label="measured: linear 1536->8960, M = 1 ... 4096 tokens")
    for name, ai, tf in pts:
        m = name.split("=")[-1]
        if name.startswith("linear") and m in ("1", "16", "256", "4096"):
            ax.annotate(f"M={m}", (ai, tf), textcoords="offset points", xytext=(6, -12), fontsize=8, color=ink)
    att = [(ai, tf) for name, ai, tf in pts if name.startswith("decode")]
    ax.plot([a for a, _ in att], [t for _, t in att], "s", color=orange, ms=8, label="measured: decode attention (GQA 6:1)")
    r = ridge_point(peak, bw)
    ax.axvline(r, color=aqua, lw=1.5, ls="--", label=f"ridge point {r:.0f} FLOP/byte")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=10)
    ax.set_xlabel("arithmetic intensity (FLOP / byte moved)")
    ax.set_ylabel("performance (TFLOP/s)")
    ax.set_title(f"Roofline, fp16 - {gpu}\nB = {bw:.0f} GB/s, P = {peak:.1f} TFLOP/s", fontsize=10)
    ax.grid(True, which="both", color=grid, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theory", action="store_true")
    ap.add_argument("--from-m03", action="store_true", help="use Module 3's saved peak measurements")
    ap.add_argument("--out", default=str(HERE.parent / "img" / "roofline_reference.png"))
    args = ap.parse_args()
    if args.theory:
        theory()
    else:
        measure(args)


if __name__ == "__main__":
    main()

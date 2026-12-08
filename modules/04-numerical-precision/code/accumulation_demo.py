"""Lesson 4.3: accumulation precision, swamping, stochastic rounding, overflow and underflow.

1. Sum 100,000 values (each ~0.01) with an fp16 accumulator vs fp32 accumulator vs Kahan-compensated fp16.
2. The same in bf16; then stochastic rounding rescues a bf16 accumulator.
3. Dot products / matmuls: torch accumulates fp16 inputs in fp32 inside the kernel.
4. Overflow: the RMSNorm mean(x^2) of an activation row with a large outlier, in fp16 vs fp32.
5. Underflow: small probabilities and squared values flush to zero in fp16 but not in bf16.

Run:  python modules/04-numerical-precision/code/accumulation_demo.py         (CPU only; numpy + torch)
"""
import argparse
import random
import sys

try:
    import numpy as np
    import torch
except ImportError as e:
    sys.exit(f"Missing package ({e.name}): pip install numpy torch")

import numerics as nm


def seq_sum(values, dtype):
    """Sequential sum where the running total is stored in `dtype` after every addition (a naive kernel)."""
    acc = dtype(0)
    for v in values:
        acc = dtype(acc + dtype(v))
    return float(acc)


def kahan_sum(values, dtype):
    s, c = dtype(0), dtype(0)
    for v in values:
        y = dtype(dtype(v) - c)
        t = dtype(s + y)
        c = dtype(dtype(t - s) - y)
        s = t
    return float(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    x = rng.uniform(0.0, 0.02, args.n).astype(np.float16)  # mean 0.01, stored in fp16
    exact = float(np.sum(x.astype(np.float64)))

    print(f"== 1. Sum of {args.n:,} fp16 values in [0, 0.02] (exact = {exact:.4f}) ==")
    rows = [("fp16 accumulator (sequential)", seq_sum(x, np.float16)),
            ("fp32 accumulator (sequential)", seq_sum(x, np.float32)),
            ("fp16 + Kahan compensation", kahan_sum(x, np.float16)),
            ("torch.sum(fp16 tensor) [fp32 internally]", float(torch.from_numpy(x).sum()))]
    for name, v in rows:
        print(f"  {name:44s} {v:12.4f}   rel err {abs(v - exact) / exact * 100:7.3f}%")
    print(f"  why: at a running total of 64 the fp16 ULP is {nm.ulp(64.0, 'fp16')}; every increment (<= 0.02) is "
          f"less than half a ULP ({nm.ulp(64.0, 'fp16') / 2}), so total + x rounds back to total (swamping).")
    print("  torch.sum accumulates in fp32 but returns an fp16 result: 999.149 rounds to 999.0 (ULP at 512-1024 = 0.5).")

    print("\n== 2. bf16 accumulator, and stochastic rounding ==")
    xb = [float(v) for v in x]
    rne = 0.0
    for v in xb:
        rne = nm.round_to_format(rne + nm.round_to_format(v, "bf16"), "bf16")
    r = random.Random(args.seed)
    sr = 0.0
    for v in xb:
        t = sr + nm.round_to_format(v, "bf16")
        sr = nm.stochastic_round(t, nm.ulp(t, "bf16"), r)
    print(f"  bf16 accumulator, round-to-nearest-even: {rne:10.4f}   rel err {abs(rne - exact) / exact * 100:6.2f}%")
    print(f"  bf16 accumulator, stochastic rounding:   {sr:10.4f}   rel err {abs(sr - exact) / exact * 100:6.2f}%")

    print("\n== 3. Dot product of two length-4096 vectors (fp16 inputs) ==")
    a = torch.randn(4096, dtype=torch.float64)
    b = torch.randn(4096, dtype=torch.float64)
    ref = float(a @ b)
    a16, b16 = a.half(), b.half()
    naive16 = seq_sum((a16 * b16).numpy(), np.float16)
    print(f"  float64 reference                   {ref:10.4f}")
    print(f"  fp16 products, fp16 running sum     {naive16:10.4f}   abs err {abs(naive16 - ref):.4f}")
    print(f"  fp16 inputs, fp32 accumulate (torch) {float((a16.float() @ b16.float())):10.4f}   "
          f"abs err {abs(float(a16.float() @ b16.float()) - ref):.4f}")

    print("\n== 4. Overflow: RMSNorm statistic mean(x^2) on an activation row with an outlier ==")
    h = torch.randn(896) * 2
    h[123] = 300.0  # massive activations of a few hundred to thousands occur in real LLMs (see lesson)
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        hv = h.to(dt)
        ms = (hv * hv).mean()
        out = hv * torch.rsqrt(ms + 1e-6)
        print(f"  {str(dt):15s} x^2 max {float((hv * hv).max()):>10.4g}  mean(x^2) {float(ms):>10.4g}  "
              f"normalized outlier {float(out[123]):8.4f}  max|out| {float(out.abs().max()):8.4f}")
    print("  fp16: mean(x^2) = inf, rsqrt(inf) = 0, so the whole row is silently zeroed (no NaN, no error).")
    print("  -> HF's Qwen2RMSNorm/LlamaRMSNorm cast to float32 before this computation for exactly this reason.")

    print("\n== 5. Underflow: values below the smallest subnormal become 0 ==")
    for v in (1e-5, 1e-8, 1e-30):
        print(f"  {v:7.0e}: fp16 -> {float(torch.tensor(v).half()):.3e}   bf16 -> {float(torch.tensor(v).bfloat16()):.3e}"
              f"   fp8 e4m3 -> {float(torch.tensor(v).to(torch.float8_e4m3fn)):.3e}")


if __name__ == "__main__":
    main()

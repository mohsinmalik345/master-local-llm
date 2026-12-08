"""Measure the O(n^2) cost of attention: time and peak memory of naive (materialised scores) attention vs
PyTorch's fused scaled_dot_product_attention, as the sequence grows.  Lesson 2.2.

Shapes follow Qwen2.5-0.5B (14 query heads, head_dim 64), batch 1, fp16 on CUDA (fp32 on CPU).

Run (GPU job, so use the lab lock):
  python tools/gpu_lock_run.py python modules/02-transformer-architecture/code/attention_scaling.py
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from attention import attention, causal_mask
from llmlab.measure import cuda_memory, save_result, timer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192])
    ap.add_argument("--heads", type=int, default=14)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32
    H, d = args.heads, args.head_dim
    print(f"device {device}, dtype {dtype}, H={H}, d={d}, batch 1, causal")
    print(f"{'n':>6} {'scores MiB':>10} | {'naive ms':>9} {'naive peak MiB':>14} | {'SDPA ms':>8} {'SDPA peak MiB':>13} "
          f"| {'GFLOP':>6}")
    for n in args.lengths:
        q, k, v = (torch.randn(1, H, n, d, device=device, dtype=dtype) for _ in range(3))
        mask = causal_mask(n, n, device)
        scores_mib = H * n * n * dtype.itemsize / 2**20          # one [H, n, n] score matrix
        flops = 4 * H * n * n * d / 1e9                          # QK^T and PV, full matrices (causal could skip half)
        row = {"n": n}
        for name, fn in [("naive", lambda: attention(q, k, v, mask)),
                         ("sdpa", lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))]:
            try:
                fn()
                with cuda_memory() as mem, timer() as t:
                    for _ in range(args.reps):
                        fn()
                row[name] = (t["s"] / args.reps * 1e3, (mem.get("peak_gb", 0) - mem.get("start_gb", 0)) * 1024)
            except torch.OutOfMemoryError:
                row[name] = (float("nan"), float("nan"))
                torch.cuda.empty_cache()
        print(f"{n:6d} {scores_mib:10.1f} | {row['naive'][0]:9.2f} {row['naive'][1]:14.1f} | "
              f"{row['sdpa'][0]:8.2f} {row['sdpa'][1]:13.1f} | {flops:6.2f}")
        save_result("m02_attention_scaling", {"naive_ms": row["naive"][0], "naive_peak_mib": row["naive"][1],
                                              "sdpa_ms": row["sdpa"][0], "sdpa_peak_mib": row["sdpa"][1]},
                    {"n": n, "heads": H, "head_dim": d, "dtype": str(dtype), "device": device, "batch": 1,
                     "framework": f"torch {torch.__version__}"}, include_hardware=(n == args.lengths[0]))
        del q, k, v, mask
    print("(peak MiB = extra memory allocated during the call, above the inputs; on CPU memory is not tracked)")


if __name__ == "__main__":
    main()

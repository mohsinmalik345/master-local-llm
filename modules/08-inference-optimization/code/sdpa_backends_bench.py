"""Lesson 8.1 -- Measure every PyTorch SDPA backend (math / efficient / flash / cuDNN) at several sequence lengths.

torch.nn.functional.scaled_dot_product_attention dispatches to one of several kernels. The context manager
torch.nn.attention.sdpa_kernel(SDPBackend.X) restricts the choice so each backend can be measured alone.
A backend that cannot run the input (unsupported GPU/dtype/head_dim/mask, or not compiled into this wheel)
raises RuntimeError; we record that instead of hiding it.

Run (GPU, via the lock):
    python tools/gpu_lock_run.py python modules/08-inference-optimization/code/sdpa_backends_bench.py
    ... --seqs 1024 4096 --profile 4096        # also print the kernels torch.profiler sees
"""
from __future__ import annotations

import argparse
import contextlib
import warnings

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from llmlab.measure import save_result

warnings.filterwarnings("ignore", message=".*(kernel not used|runtime disabled|not compiled with).*")

BACKENDS = {"auto": None, "math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION,
            "flash": SDPBackend.FLASH_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION}


def attention_flops(b: int, h: int, n: int, d: int, causal: bool) -> float:
    """QK^T and PV are each 2*n*n*d FLOPs per head; causal does about half the work."""
    f = 4 * b * h * n * n * d
    return f / 2 if causal else f


def bench_one(backend, q, k, v, causal: bool, reps: int) -> dict:
    with sdpa_kernel(backend) if backend is not None else contextlib.nullcontext():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                F.scaled_dot_product_attention(q, k, v, is_causal=causal)  # warm-up (and capability check)
        except RuntimeError as e:
            return {"error": str(e).splitlines()[0][:90]}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        end.record()
        torch.cuda.synchronize()
        return {"ms": start.elapsed_time(end) / reps,
                "extra_mib": (torch.cuda.max_memory_allocated() - base) / 2**20}


def profile_backends(q, k, v, causal: bool):
    from torch.profiler import ProfilerActivity, profile
    for name, be in BACKENDS.items():
        if be is None:
            continue
        with sdpa_kernel(be):
            try:
                F.scaled_dot_product_attention(q, k, v, is_causal=causal)
            except RuntimeError:
                continue
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(5):
                    F.scaled_dot_product_attention(q, k, v, is_causal=causal)
                torch.cuda.synchronize()
        print(f"\n--- torch.profiler: backend={name} (5 calls) ---")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=6, max_name_column_width=60))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seqs", type=int, nargs="+", default=[512, 1024, 2048, 4096, 8192])
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--heads", type=int, default=14, help="Qwen2.5-0.5B has 14 query heads of dim 64")
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    ap.add_argument("--no-causal", action="store_true")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--profile", type=int, default=0, help="sequence length to profile with torch.profiler")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("This benchmark needs a CUDA GPU (SDPA backends other than 'math' are CUDA kernels). "
                         "On CPU, F.scaled_dot_product_attention uses a fused CPU kernel; time it with tiled_attention.py.")
    causal = not args.no_causal
    dtype = getattr(torch, args.dtype)
    print(f"GPU={torch.cuda.get_device_name()}  torch={torch.__version__}  dtype={args.dtype}  causal={causal}  "
          f"B={args.batch} H={args.heads} d={args.head_dim}")
    print(f"flash compiled into this wheel: {torch.backends.cuda.is_flash_attention_available()}  "
          f"cuDNN: {torch.backends.cudnn.version()}")
    print(f"{'seq':>6} {'backend':>9} {'ms':>9} {'TFLOP/s':>8} {'extra MiB':>10}  note")
    for n in args.seqs:
        shape = (args.batch, args.heads, n, args.head_dim)
        q, k, v = (torch.randn(shape, device="cuda", dtype=dtype) for _ in range(3))
        for name, be in BACKENDS.items():
            try:
                r = bench_one(be, q, k, v, causal, args.reps)
            except torch.OutOfMemoryError:
                r = {"error": "CUDA out of memory"}
                torch.cuda.empty_cache()
            if "error" in r:
                print(f"{n:>6} {name:>9} {'-':>9} {'-':>8} {'-':>10}  {r['error']}")
            else:
                tf = attention_flops(args.batch, args.heads, n, args.head_dim, causal) / (r["ms"] / 1e3) / 1e12
                print(f"{n:>6} {name:>9} {r['ms']:9.3f} {tf:8.2f} {r['extra_mib']:10.1f}")
                r["tflops"] = tf
            save_result("m08_sdpa_backends", r, {"seq": n, "backend": name, "dtype": args.dtype, "causal": causal,
                                                 "batch": args.batch, "heads": args.heads, "head_dim": args.head_dim},
                        include_hardware=False)
        del q, k, v
        torch.cuda.empty_cache()
    if args.profile:
        shape = (args.batch, args.heads, args.profile, args.head_dim)
        q, k, v = (torch.randn(shape, device="cuda", dtype=dtype) for _ in range(3))
        profile_backends(q, k, v, causal)


if __name__ == "__main__":
    main()

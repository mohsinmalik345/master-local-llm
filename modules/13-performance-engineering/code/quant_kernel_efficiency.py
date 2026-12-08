"""Lesson 13.1/13.4 -- Why 4-bit weights speed up decode but can SLOW DOWN prefill and large batches.

Times one linear layer (default 1536 -> 8960, Qwen2.5-1.5B gate_proj) for M = 1 ... 2048 tokens in:
  bf16           torch.nn.Linear (cuBLAS tensor cores)
  nf4 (bnb)      bitsandbytes Linear4bit, compute dtype bf16
  int8 (bnb)     bitsandbytes Linear8bitLt (LLM.int8(), threshold 6.0)
  dequant only   bitsandbytes.functional.dequantize_4bit of the same weight (the overhead a 4-bit GEMM pays)

At M=1 the layer is memory-bound: reading 4.1 bits/weight instead of 16 should win (up to ~3.9x less traffic).
At large M the layer is compute-bound: the 4-bit path must first dequantize to bf16 (extra work and traffic)
and then run the same bf16 GEMM, so it is slower than plain bf16.

Run:
    python tools/gpu_lock_run.py python modules/13-performance-engineering/code/quant_kernel_efficiency.py
"""
from __future__ import annotations

import argparse
import itertools

import torch

from llmlab.measure import save_result


def cuda_ms(fn, reps=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=1536)
    ap.add_argument("--n", type=int, default=8960)
    ap.add_argument("--copies", type=int, default=6, help="weight copies cycled to defeat L2 caching")
    ap.add_argument("--ms", type=int, nargs="+", default=[1, 4, 16, 64, 256, 1024, 2048])
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("bitsandbytes 4-bit kernels need a CUDA GPU here.")
    try:
        import bitsandbytes as bnb
        import bitsandbytes.functional as bnbf
    except ImportError:
        raise SystemExit("pip install bitsandbytes")
    torch.manual_seed(0)
    copies = args.copies

    def make():
        base = torch.nn.Linear(args.k, args.n, bias=False, dtype=torch.bfloat16, device="cuda")
        nf4 = bnb.nn.Linear4bit(args.k, args.n, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4")
        nf4.weight = bnb.nn.Params4bit(base.weight.data.cpu(), requires_grad=False, quant_type="nf4")
        i8 = bnb.nn.Linear8bitLt(args.k, args.n, bias=False, has_fp16_weights=False, threshold=6.0)
        i8.weight = bnb.nn.Int8Params(base.weight.data.cpu().half(), requires_grad=False, has_fp16_weights=False)
        return base, nf4.cuda(), i8.cuda()
    # several copies cycled per call so the weights cannot stay resident in the GPU's L2 cache (24 MiB here)
    layers = [make() for _ in range(copies)]
    nb, n4, n8 = (itertools.cycle([l[i] for l in layers]).__next__ for i in range(3))
    nf4 = layers[0][1]
    w4, qs = nf4.weight.data, nf4.weight.quant_state
    deq_ms = cuda_ms(lambda: bnbf.dequantize_4bit(w4, qs))
    bf16_bytes = args.k * args.n * 2
    print(f"layer {args.k}->{args.n}: bf16 weight {bf16_bytes / 2**20:.1f} MiB, nf4 payload "
          f"{w4.numel() / 2**20:.1f} MiB (+ absmax). dequantize_4bit alone: {deq_ms:.3f} ms")
    print(f"{'M':>6}{'bf16 ms':>9}{'nf4 ms':>9}{'int8 ms':>9}{'nf4/bf16':>9}{'int8/bf16':>10}  verdict")
    with torch.no_grad():
        for m in args.ms:
            x = torch.randn(m, args.k, device="cuda", dtype=torch.bfloat16)
            xh = x.half()
            tb = cuda_ms(lambda: nb()(x))
            t4 = cuda_ms(lambda: n4()(x))
            t8 = cuda_ms(lambda: n8()(xh))
            v = "4-bit faster" if t4 < tb else "4-bit SLOWER"
            print(f"{m:>6}{tb:9.3f}{t4:9.3f}{t8:9.3f}{t4 / tb:9.2f}{t8 / tb:10.2f}  {v}")
            save_result("m13_quant_kernels", {"bf16_ms": tb, "nf4_ms": t4, "int8_ms": t8, "dequant_ms": deq_ms},
                        {"k": args.k, "n": args.n, "m": m, "copies": copies, "bnb": bnb.__version__}, include_hardware=False)


if __name__ == "__main__":
    main()

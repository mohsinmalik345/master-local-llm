"""Lesson 8.3 -- Kernel-launch overhead and CUDA graphs, without torch.compile or Triton.

Builds a stack of 24 decoder-style MLP blocks with Qwen2.5-0.5B shapes (RMSNorm -> gate/up -> SiLU*up -> down ->
residual add), random bf16 weights, and runs ONE token (decode, M=1) or a prefill-sized batch through it:
  eager        every op is a separate kernel launched from Python
  CUDA graph   the same kernels recorded once with torch.cuda.CUDAGraph and replayed with one launch
Also counts the kernels per forward with torch.profiler.

Run:
    python tools/gpu_lock_run.py python modules/08-inference-optimization/code/cuda_graph_demo.py
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F


class Block(torch.nn.Module):
    def __init__(self, h: int, i: int):
        super().__init__()
        self.norm = torch.nn.Parameter(torch.ones(h))
        self.gate = torch.nn.Linear(h, i, bias=False)
        self.up = torch.nn.Linear(h, i, bias=False)
        self.down = torch.nn.Linear(i, h, bias=False)

    def forward(self, x):
        var = x.float().pow(2).mean(-1, keepdim=True)                 # RMSNorm written out: 5-6 small kernels
        y = (x.float() * torch.rsqrt(var + 1e-6)).to(x.dtype) * self.norm
        return x + self.down(F.silu(self.gate(y)) * self.up(y))


def time_ms(fn, reps=50):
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
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--hidden", type=int, default=896)
    ap.add_argument("--inter", type=int, default=4864)
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 16, 512])
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA graphs need an NVIDIA GPU.")
    torch.manual_seed(0)
    model = torch.nn.Sequential(*[Block(args.hidden, args.inter) for _ in range(args.layers)]).cuda().to(torch.bfloat16)
    weight_bytes = sum(p.numel() * 2 for p in model.parameters())
    print(f"{args.layers} MLP blocks, hidden {args.hidden}, intermediate {args.inter}: {weight_bytes / 2**20:.0f} MiB bf16 weights")
    from torch.profiler import ProfilerActivity, profile
    x1 = torch.randn(1, args.hidden, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), profile(activities=[ProfilerActivity.CUDA]) as prof:
        model(x1)
        torch.cuda.synchronize()
    n_kernels = sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
    print(f"kernels per forward: {n_kernels} ({n_kernels / args.layers:.0f} per block)")
    print(f"{'tokens':>7}{'eager ms':>10}{'graph ms':>10}{'speed-up':>9}{'weights-read floor ms':>23}")
    for m in args.tokens:
        static_x = torch.randn(m, args.hidden, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            eager = time_ms(lambda: model(static_x))
            s = torch.cuda.Stream()                      # warm up on a side stream before capture (PyTorch docs)
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    model(static_x)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static_y = model(static_x)
            graph = time_ms(g.replay)
            ref = model(static_x)
            g.replay()
            assert torch.allclose(static_y, ref), "graph replay must reproduce eager output"
        floor = weight_bytes / 165e9 * 1e3          # ~165 GB/s measured copy bandwidth (Module 3)
        print(f"{m:>7}{eager:10.3f}{graph:10.3f}{eager / graph:9.2f}{floor:23.3f}")


if __name__ == "__main__":
    main()

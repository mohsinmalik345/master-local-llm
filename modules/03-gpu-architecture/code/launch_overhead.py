"""Lesson 3.3: kernel launch overhead and asynchronous execution.

1. Queue 10,000 tiny kernels (x.add_(1) on 1 element): how long does the CPU take to *launch* each one, and how
   long until the GPU has *finished* them all?
2. The classic timing bug: timing GPU work with time.perf_counter() but without torch.cuda.synchronize().
3. CUDA graphs: record the same 10,000 launches once, replay them with a single launch.
4. What nvidia-smi "GPU-Util" means: tiny kernels and a 1-thread spin kernel (torch.cuda._sleep) vs. reality.

Run:  python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/launch_overhead.py
"""
import argparse
import subprocess
import sys
import time

try:
    import torch
except ImportError:
    sys.exit("PyTorch is not installed: pip install torch")

from llmlab.measure import save_result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernels", type=int, default=10_000)
    ap.add_argument("--kernels-per-token", type=int, default=1341,
                    help="kernels in one decode step (profile_forward.py counted 1341 for Qwen2.5-0.5B in HF eager)")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible: launch overhead is a GPU concept (on CPU every op runs synchronously).")
    n = args.kernels
    x = torch.zeros(1, device="cuda")
    for _ in range(100):
        x.add_(1)  # warm-up
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n):
        x.add_(1)
    t_launch = time.perf_counter() - t0
    torch.cuda.synchronize()
    t_total = time.perf_counter() - t0
    print(f"{n} tiny kernels: CPU spent {t_launch * 1e6 / n:.2f} us per launch; "
          f"all done after {t_total * 1e6 / n:.2f} us per kernel")

    big = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    big @ big  # warm-up: the first call creates the cuBLAS handle and picks an algorithm (~100 ms)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    y = big @ big
    t_nosync = time.perf_counter() - t0
    torch.cuda.synchronize()
    t_sync = time.perf_counter() - t0
    print(f"\n4096^2 fp16 matmul timed WITHOUT synchronize: {t_nosync * 1e3:.3f} ms (just the launch)")
    print(f"same matmul timed WITH synchronize:          {t_sync * 1e3:.3f} ms (the real work)")
    del y

    # CUDA graph: capture n launches once, replay with one launch.
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        x.add_(1)  # warm-up on side stream, required before capture
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        for _ in range(n):
            x.add_(1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    g.replay()
    torch.cuda.synchronize()
    t_graph = time.perf_counter() - t0
    print(f"\nCUDA graph replay of {n} kernels: {t_graph * 1e6 / n:.2f} us per kernel "
          f"({t_total / t_graph:.1f}x faster than eager launches)")

    def smi_util_while(work, seconds=3.0):
        smi = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits",
                                "-lms", "250"], stdout=subprocess.PIPE, text=True)
        time.sleep(0.5)
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            work()
        torch.cuda.synchronize()
        smi.terminate()
        util = [int(v) for v in smi.communicate()[0].split() if v.strip().isdigit()]
        busy = sorted(util[len(util) // 3:]) or [0]
        return busy[len(busy) // 2], util

    def tiny():
        for _ in range(1000):
            x.add_(1)  # 1 element, 1 thread of useful work per launch

    def spin():
        for _ in range(50):
            torch.cuda._sleep(1_000_000)  # private helper: ONE thread spinning ~1M cycles; nothing else runs
        torch.cuda.synchronize()

    med_tiny, s_tiny = smi_util_while(tiny)
    med_spin, s_spin = smi_util_while(spin)
    print(f"\nnvidia-smi GPU-Util, back-to-back 1-element add kernels: median {med_tiny}%  samples {s_tiny}")
    print(f"nvidia-smi GPU-Util, one 1-thread spin kernel at a time:  median {med_spin}%  samples {s_spin}")
    print("  -> 'util' = fraction of time at least one kernel was resident, not how much of the GPU it used "
          "(1 thread of 30,720).")

    per_token_kernels = args.kernels_per_token
    print(f"\nA decode step launching {per_token_kernels} kernels at {t_total * 1e6 / n:.1f} us "
          f"each spends >= {per_token_kernels * t_total / n * 1e3:.2f} ms/token on launches alone "
          f"(caps decode at ~{1 / (per_token_kernels * t_total / n):.0f} tok/s even if the math were free)")
    save_result("m03_launch_overhead", {"launch_us": t_launch * 1e6 / n, "eager_us": t_total * 1e6 / n,
                                        "graph_us": t_graph * 1e6 / n, "util_tiny": med_tiny, "util_spin": med_spin,
                                        "matmul_nosync_ms": t_nosync * 1e3,
                                        "matmul_sync_ms": t_sync * 1e3},
                {"kernels": n, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__})


if __name__ == "__main__":
    main()

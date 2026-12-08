"""Lesson 3.2: host<->device (PCIe) transfer bandwidth, pinned vs pageable memory.

Pageable memory: ordinary RAM that the OS may move or page out. The driver must first copy it into a pinned
staging buffer, then DMA it to the GPU -> slower, and the copy blocks the CPU.
Pinned (page-locked) memory: the GPU's DMA engine reads it directly -> faster and can overlap with compute
(tensor.to('cuda', non_blocking=True)).

Run:  python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/pcie_bench.py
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


def bw(fn, nbytes, iters=5):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return nbytes * iters / (time.perf_counter() - t0) / 1e9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size-mib", type=int, default=256)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible: there is no PCIe transfer to measure.")
    nbytes = args.size_mib * 2**20
    host_pageable = torch.empty(nbytes, dtype=torch.uint8)
    host_pinned = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    dev = torch.empty(nbytes, dtype=torch.uint8, device="cuda")

    r = {
        "h2d_pageable": bw(lambda: dev.copy_(host_pageable), nbytes),
        "h2d_pinned": bw(lambda: dev.copy_(host_pinned, non_blocking=True), nbytes),
        "d2h_pageable": bw(lambda: host_pageable.copy_(dev), nbytes),
        "d2h_pinned": bw(lambda: host_pinned.copy_(dev, non_blocking=True), nbytes),
    }
    try:  # the link trains down when idle; query it right after the transfers, while it is still up
        link = subprocess.run(["nvidia-smi", "--query-gpu=pcie.link.gen.current,pcie.link.width.current,"
                               "pcie.link.gen.max,pcie.link.width.max", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        link = "unknown"
    print(f"PCIe link right after the test (gen, width, max gen, max width): {link}")
    print(f"Transfer of {args.size_mib} MiB, GB/s (1e9 bytes/s):")
    for k, v in r.items():
        print(f"  {k:14s} {v:6.1f} GB/s")

    # Overlap: a pinned non_blocking copy returns immediately; the CPU is free while the DMA engine works.
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dev.copy_(host_pinned, non_blocking=True)
    t_return = time.perf_counter() - t0
    torch.cuda.synchronize()
    t_done = time.perf_counter() - t0
    print(f"\nnon_blocking pinned copy: call returned after {t_return * 1e3:.2f} ms, "
          f"transfer finished after {t_done * 1e3:.2f} ms")
    r.update(nb_return_ms=t_return * 1e3, nb_done_ms=t_done * 1e3)

    gb_model = 1.0  # what streaming 1 GB of offloaded weights per token would cost
    print(f"\nStreaming {gb_model} GB of offloaded weights per token at the pinned H2D rate: "
          f"{gb_model / r['h2d_pinned'] * 1e3:.0f} ms/token -> at most {r['h2d_pinned'] / gb_model:.1f} tok/s")
    save_result("m03_pcie", r, {"size_mib": args.size_mib, "gpu": torch.cuda.get_device_name(0),
                                "torch": torch.__version__})


if __name__ == "__main__":
    main()

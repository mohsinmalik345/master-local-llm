"""Lesson 13.3 -- PyTorch caching-allocator fragmentation, made visible.

Allocates a sequence of differently sized tensors (like a growing KV cache or variable-length prefills), frees every
other one, then asks for one large tensor. Shows allocated vs reserved memory, the allocator's inactive-split bytes
(fragmentation), what empty_cache() does, and whether expandable segments are supported on this platform.

Run:
    python tools/gpu_lock_run.py python modules/13-performance-engineering/code/fragmentation_demo.py
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python ... (Linux; see output for Windows)
"""
from __future__ import annotations

import argparse
import os

import torch

MiB = 2**20


def report(tag: str):
    s = torch.cuda.memory_stats()
    print(f"{tag:<44} allocated {s.get('allocated_bytes.all.current', 0) / MiB:7.0f} MiB | reserved "
          f"{s.get('reserved_bytes.all.current', 0) / MiB:7.0f} MiB | inactive-split {s.get('inactive_split_bytes.all.current', 0) / MiB:6.0f} MiB"
          f" | segments {s.get('segment.all.current', 0)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", type=int, default=24)
    ap.add_argument("--step-mib", type=int, default=8)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("The CUDA caching allocator only exists on CUDA devices.")
    print(f"PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')!r}")
    report("start")
    keep = []
    for i in range(args.chunks):   # tensors of 8, 16, 24 ... MiB, each a new size class
        keep.append(torch.empty((i + 1) * args.step_mib * MiB, dtype=torch.uint8, device="cuda"))
    report(f"after {args.chunks} growing allocations")
    for i in range(0, args.chunks, 2):
        keep[i] = None
    report("after freeing every other tensor")
    largest_free = max(((i + 1) * args.step_mib for i in range(0, args.chunks, 2)))
    want = largest_free + args.step_mib
    free_b, total_b = torch.cuda.mem_get_info()
    print(f"driver says {free_b / MiB:.0f} MiB free of {total_b / MiB:.0f}; cached-but-free blocks total "
          f"{(torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / MiB:.0f} MiB, largest {largest_free} MiB")
    big = torch.empty(want * MiB, dtype=torch.uint8, device="cuda")
    report(f"after one {want} MiB allocation (no hole fits)")
    del big
    torch.cuda.empty_cache()
    report("after empty_cache()")
    s = torch.cuda.memory_stats()
    print(f"allocator retries={s.get('num_alloc_retries', 0)} OOMs={s.get('num_ooms', 0)}")


if __name__ == "__main__":
    main()

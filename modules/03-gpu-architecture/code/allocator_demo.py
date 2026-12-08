"""Lesson 3.2: watch the PyTorch caching allocator: allocated vs reserved vs what the driver/nvidia-smi sees.

Steps
  1. small tensors are rounded up and packed into 2 MiB segments
  2. a big tensor gets its own segment; freeing it does NOT return memory to the driver
  3. fragmentation: free every other block, then ask for one block bigger than any hole -> reserved grows
  4. empty_cache() returns unused segments to the driver

Run:  python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/allocator_demo.py
Try:  set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (Linux only; Windows prints "not supported")
"""
import argparse
import os
import subprocess
import sys

try:
    import torch
except ImportError:
    sys.exit("PyTorch is not installed: pip install torch")

MiB = 2**20


def smi_used_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def report(label, base_free):
    torch.cuda.synchronize()
    free, _ = torch.cuda.mem_get_info()
    s = torch.cuda.memory_stats()
    print(f"{label:52s} alloc {torch.cuda.memory_allocated() / MiB:8.1f}  reserved "
          f"{torch.cuda.memory_reserved() / MiB:8.1f}  segments {s.get('segment.all.current', 0):4d}  "
          f"driver+ {(base_free - free) / MiB:8.1f}  smi {smi_used_mib()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block-mib", type=int, default=64, help="size of each block in the fragmentation test")
    ap.add_argument("--blocks", type=int, default=16)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible to PyTorch; this demo needs the CUDA caching allocator.")
    print("PYTORCH_CUDA_ALLOC_CONF =", os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
    torch.zeros(1, device="cuda")  # create the CUDA context first so it is not counted below
    torch.cuda.empty_cache()
    base_free, _ = torch.cuda.mem_get_info()
    print("columns: MiB; 'driver+' = growth of used memory seen by the driver since start; smi = nvidia-smi used\n")
    report("start (context exists)", base_free)

    tiny = torch.empty(1, device="cuda")  # 4 bytes requested
    report("1 float32 (4 B requested -> 512 B block, 2 MiB segment)", base_free)
    small = [torch.empty(100_000, device="cuda") for _ in range(10)]  # 400 KB each
    report("+10 x 400 KB tensors (small pool, packed in 2 MiB)", base_free)
    del tiny, small

    big = torch.empty(1024 * MiB // 4, device="cuda")
    report("+1 GiB tensor", base_free)
    del big
    report("del 1 GiB tensor (cached, not returned)", base_free)
    torch.cuda.empty_cache()
    report("empty_cache()", base_free)

    n = args.block_mib * MiB // 4
    # One contiguous segment, then views carved out of it, freed in a checkerboard pattern, would need the
    # allocator to split one segment; allocating separately is what real code does, so do that.
    blocks = [torch.empty(n, device="cuda") for _ in range(args.blocks)]
    report(f"+{args.blocks} x {args.block_mib} MiB blocks", base_free)
    for i in range(0, args.blocks, 2):
        blocks[i] = None
    report("freed every other block (holes of block size)", base_free)
    bigger = torch.empty(2 * n, device="cuda")
    report(f"+1 x {2 * args.block_mib} MiB: no hole fits -> new segment", base_free)
    s = torch.cuda.memory_stats()
    print(f"\ninactive_split_bytes (free bytes trapped inside segments): "
          f"{s.get('inactive_split_bytes.all.current', 0) / MiB:.1f} MiB")
    print(f"reserved - allocated (cache, includes fragmentation): "
          f"{(torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / MiB:.1f} MiB")
    del blocks, bigger
    torch.cuda.empty_cache()
    report("cleanup + empty_cache()", base_free)
    print("\nShort allocator summary (torch.cuda.memory_summary(abbreviated=True)) first lines:")
    print("\n".join(torch.cuda.memory_summary(abbreviated=True).splitlines()[:12]))


if __name__ == "__main__":
    main()

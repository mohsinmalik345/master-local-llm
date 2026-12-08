"""Lesson 3.1/3.2: print what the GPU is made of and how its memory is being used right now.

Shows: device properties (SMs, warp size, registers, shared memory, L2), driver/compute view of VRAM,
PyTorch caching-allocator statistics, and the nvidia-smi view, side by side.

Run:  python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/gpu_inspect.py
"""
import argparse
import subprocess
import sys

try:
    import torch
except ImportError:
    sys.exit("PyTorch is not installed: pip install torch (see ENVIRONMENT_SETUP.md)")

from llmlab.hardware import ARCH_BY_CC

MiB = 2**20


def nvidia_smi_query() -> str:
    fields = "name,driver_model.current,memory.total,memory.used,utilization.gpu,clocks.sm,clocks.max.sm," \
             "clocks.mem,clocks.max.mem,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current," \
             "power.draw,temperature.gpu"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv"], capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() or out.stderr.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"nvidia-smi not available: {e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--alloc-mib", type=int, default=256, help="allocate this much to show allocator stats")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible to PyTorch. On Apple use torch.mps (see lesson 3.2); on CPU nothing to inspect.")

    d = args.device
    p = torch.cuda.get_device_properties(d)
    cc = (p.major, p.minor)
    print("== Device properties (torch.cuda.get_device_properties) ==")
    rows = [("name", p.name), ("compute capability", f"{p.major}.{p.minor} ({ARCH_BY_CC.get(cc, '?')})"),
            ("SMs (multi_processor_count)", p.multi_processor_count), ("warp size", p.warp_size),
            ("max threads per SM", p.max_threads_per_multi_processor),
            ("max resident warps per SM", p.max_threads_per_multi_processor // p.warp_size),
            ("32-bit registers per SM", p.regs_per_multiprocessor),
            ("register file per SM (KiB)", p.regs_per_multiprocessor * 4 // 1024),
            ("shared memory per SM (KiB)", p.shared_memory_per_multiprocessor // 1024),
            ("shared memory per block, opt-in (KiB)", p.shared_memory_per_block_optin // 1024),
            ("L2 cache (MiB)", p.L2_cache_size / MiB), ("total memory (MiB)", p.total_memory // MiB),
            ("integrated (shares system RAM)", p.is_integrated)]
    for k, v in rows:
        print(f"  {k:40s} {v}")
    print(f"  {'total registers on chip (MiB)':40s} {p.regs_per_multiprocessor * 4 * p.multi_processor_count / MiB:.2f}")

    print("\n== Driver view: torch.cuda.mem_get_info (whole GPU, all processes) ==")
    free, total = torch.cuda.mem_get_info(d)
    print(f"  free {free / MiB:8.0f} MiB   total {total / MiB:8.0f} MiB   used {(total - free) / MiB:8.0f} MiB")

    x = torch.empty(args.alloc_mib * MiB, dtype=torch.uint8, device=d)
    free2, _ = torch.cuda.mem_get_info(d)
    s = torch.cuda.memory_stats(d)
    print(f"\n== After allocating one {args.alloc_mib} MiB tensor ==")
    print(f"  memory_allocated   {torch.cuda.memory_allocated(d) / MiB:8.1f} MiB  (bytes in live tensors)")
    print(f"  memory_reserved    {torch.cuda.memory_reserved(d) / MiB:8.1f} MiB  (bytes the caching allocator holds)")
    print(f"  driver 'used' grew {(free - free2) / MiB:8.1f} MiB  (first CUDA use also creates the context)")
    for key in ["num_alloc_retries", "num_ooms", "allocation.all.current", "segment.all.current",
                "active_bytes.all.peak", "inactive_split_bytes.all.current"]:
        print(f"  stats[{key!r}] = {s.get(key)}")
    del x
    print(f"\n  after del: allocated {torch.cuda.memory_allocated(d) / MiB:.1f} MiB, "
          f"reserved {torch.cuda.memory_reserved(d) / MiB:.1f} MiB  <- the cache keeps the block")
    torch.cuda.empty_cache()
    print(f"  after empty_cache: reserved {torch.cuda.memory_reserved(d) / MiB:.1f} MiB")

    print("\n== nvidia-smi ==")
    print(nvidia_smi_query())


if __name__ == "__main__":
    main()

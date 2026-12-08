"""Lesson 3.2: measure GPU memory bandwidth with a copy kernel and a read-only kernel at several sizes.

copy:      b.copy_(a)        reads N bytes + writes N bytes  -> counts 2N bytes moved
read-only: a.sum()           reads N bytes, writes one number -> counts N bytes (the access pattern of decode:
                             weights are only read)
Small buffers fit in the L2 cache (24 MiB on the reference GPU), so they report more than VRAM can deliver.

Run:  python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/bandwidth_bench.py
"""
import argparse
import sys

try:
    import torch
except ImportError:
    sys.exit("PyTorch is not installed: pip install torch")

from llmlab.measure import save_result


def timed(fn, iters):
    fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / 1000 / iters


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes-mib", default="1,4,16,64,256,1024")
    ap.add_argument("--datasheet-gbs", type=float, default=192.0,
                    help="datasheet bandwidth for the %% column (RTX 1000 Ada Laptop: 192 GB/s)")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible. (CPU RAM bandwidth can be measured with numpy; see lesson 3.2 exercise.)")
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}, L2 = {p.L2_cache_size / 2**20:.0f} MiB, datasheet {args.datasheet_gbs} GB/s\n")
    print(f"{'size MiB':>9} {'copy GB/s':>10} {'%sheet':>7} {'read GB/s':>10} {'%sheet':>7}")
    results = {}
    for mib in (int(x) for x in args.sizes_mib.split(",")):
        n = mib * 2**20 // 2
        a = torch.ones(n, dtype=torch.float16, device="cuda")
        b = torch.empty_like(a)
        iters = max(10, 4096 // mib)
        t_copy = timed(lambda: b.copy_(a), iters)
        t_read = timed(lambda: a.sum(dtype=torch.float32), iters)
        copy_gbs = 2 * n * 2 / t_copy / 1e9
        read_gbs = n * 2 / t_read / 1e9
        results[f"copy_{mib}MiB"], results[f"read_{mib}MiB"] = copy_gbs, read_gbs
        print(f"{mib:9d} {copy_gbs:10.1f} {100 * copy_gbs / args.datasheet_gbs:6.0f}% "
              f"{read_gbs:10.1f} {100 * read_gbs / args.datasheet_gbs:6.0f}%")
        del a, b
        torch.cuda.empty_cache()
    save_result("m03_bandwidth", results, {"gpu": p.name, "datasheet_gbs": args.datasheet_gbs,
                                           "torch": torch.__version__, "dtype": "fp16"})


if __name__ == "__main__":
    main()

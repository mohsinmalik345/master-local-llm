"""Lesson 3.3: measure matmul throughput (TFLOPS) per data type, plus the effect of shape alignment and of M
(the number of tokens processed together).

A matmul of (M x K) @ (K x N) performs 2*M*N*K floating-point operations (one multiply + one add per term).
TFLOPS = 2*M*N*K / seconds / 1e12.

dtypes: fp32 (CUDA cores), tf32 (fp32 inputs on tensor cores), fp16, bf16, fp8 e4m3 (torch._scaled_mm, needs
compute capability >= 8.9), int8 (torch._int_mm). Unsupported ones are reported, not faked.

Run:  python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/matmul_tflops.py
"""
import argparse
import statistics
import subprocess
import sys
import time

try:
    import torch
except ImportError:
    sys.exit("PyTorch is not installed: pip install torch")

from llmlab.measure import save_result


def bench(fn, min_seconds):
    """Mean seconds per call, timed with CUDA events over at least min_seconds of back-to-back calls."""
    for _ in range(3):
        fn()  # warm-up: cuBLAS picks an algorithm, clocks ramp up
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    calls, t0 = 0, time.perf_counter()
    start.record()
    while time.perf_counter() - t0 < min_seconds:
        for _ in range(10):
            fn()
        calls += 10
        torch.cuda.synchronize()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 1000 / calls


class ClockSampler:
    """Poll nvidia-smi every 100 ms in the background. Laptop GPUs change clocks with power/thermal limits,
    so a TFLOPS number means little without the SM clock it ran at."""

    def __enter__(self):
        try:
            self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,power.draw",
                                       "--format=csv,noheader,nounits", "-lms", "100"],
                                      stdout=subprocess.PIPE, text=True)
            time.sleep(0.5)  # nvidia-smi start-up
        except OSError:
            self.p = None
        return self

    def __exit__(self, *exc):
        samples = []
        if self.p:
            self.p.terminate()
            for line in self.p.communicate()[0].splitlines():
                try:
                    samples.append(tuple(float(x) for x in line.split(",")))
                except ValueError:
                    pass
        busy = samples[len(samples) // 3:] or [(float("nan"), float("nan"))]  # skip ramp-up samples
        self.mhz = statistics.median(s[0] for s in busy)
        self.watts = statistics.median(s[1] for s in busy)


def make_fn(dtype, m, n, k):
    """Return a zero-arg callable that runs one (m,k)@(k,n) product in the given mode, or raise."""
    if dtype in ("fp32", "tf32"):
        torch.backends.cuda.matmul.allow_tf32 = dtype == "tf32"
        a, b = torch.randn(m, k, device="cuda"), torch.randn(k, n, device="cuda")
        return lambda: a @ b
    if dtype in ("fp16", "bf16"):
        dt = torch.float16 if dtype == "fp16" else torch.bfloat16
        a, b = torch.randn(m, k, device="cuda", dtype=dt), torch.randn(k, n, device="cuda", dtype=dt)
        return lambda: a @ b
    if dtype == "fp8":
        a = torch.randn(m, k, device="cuda").to(torch.float8_e4m3fn)
        b = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn).t()  # _scaled_mm wants column-major B
        one = torch.tensor(1.0, device="cuda")
        return lambda: torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
    if dtype == "int8":
        a = torch.randint(-128, 127, (m, k), device="cuda", dtype=torch.int8)
        b = torch.randint(-128, 127, (k, n), device="cuda", dtype=torch.int8)
        return lambda: torch._int_mm(a, b)  # int32 accumulate/output
    raise ValueError(dtype)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, default=4096, help="M=N=K for the square test")
    ap.add_argument("--seconds", type=float, default=1.5, help="minimum timed duration per measurement")
    ap.add_argument("--dtypes", default="fp32,tf32,fp16,bf16,fp8,int8")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU: this benchmark measures GPU tensor cores. (On Apple, adapt with device='mps'.)")
    p = torch.cuda.get_device_properties(0)
    sms = p.multi_processor_count
    print(f"GPU: {p.name}  cc {p.major}.{p.minor}  SMs {sms}  torch {torch.__version__}\n")

    s = args.size
    results = {}
    print(f"Square matmul {s}x{s} @ {s}x{s}  ({2 * s**3 / 1e9:.0f} GFLOP per call)")
    for dt in args.dtypes.split(","):
        try:
            fn = make_fn(dt, s, s, s)
            with ClockSampler() as clk:
                sec = bench(fn, args.seconds)
        except Exception as e:  # unsupported dtype/arch: report, never fake
            print(f"  {dt:5s} not available here: {type(e).__name__}: {str(e).splitlines()[0][:100]}")
            continue
        tflops = 2 * s**3 / sec / 1e12
        per_clk = tflops * 1e12 / (sms * clk.mhz * 1e6)
        results.update({dt: tflops, f"{dt}_sm_mhz": clk.mhz, f"{dt}_watts": clk.watts})
        print(f"  {dt:5s} {sec * 1e3:7.2f} ms  {tflops:6.2f} {'TOPS  ' if dt == 'int8' else 'TFLOPS'}  "
              f"SM clock ~{clk.mhz:.0f} MHz, {clk.watts:.1f} W  -> {per_clk:5.0f} ops per clock per SM")
    torch.backends.cuda.matmul.allow_tf32 = False

    print("\nShape alignment (fp16): multiples of 64 vs off-by-one sizes")
    for m, n, k in [(s, s, s), (s, s, s - 1), (s, s - 1, s - 1), (s + 1, s + 1, s + 1)]:
        sec = bench(make_fn("fp16", m, n, k), args.seconds / 2)
        t = 2 * m * n * k / sec / 1e12
        results[f"fp16_{m}x{n}x{k}"] = t
        print(f"  M={m} N={n} K={k}: {sec * 1e3:7.2f} ms  {t:6.2f} TFLOPS")

    w = 2 * s  # weight bigger than the L2 cache, so every call really streams it from VRAM
    print(f"\nM tokens x fp16 weight {w}x{w} ({w * w * 2 / 2**20:.0f} MiB, larger than L2): "
          f"the weight is read once per call")
    for m in (1, 8, 64, 256, 1024, 4096):
        sec = bench(make_fn("fp16", m, w, w), args.seconds / 2)
        t = 2 * m * w * w / sec / 1e12
        gbs = (w * w * 2) / sec / 1e9
        results[f"fp16_M{m}"] = t
        print(f"  M={m:5d}: {sec * 1e3:8.3f} ms  {t:6.2f} TFLOPS   weight bytes / time = {gbs:6.1f} GB/s")

    save_result("m03_matmul_tflops", results, {"size": s, "seconds": args.seconds, "gpu": p.name,
                                                "torch": torch.__version__})


if __name__ == "__main__":
    main()

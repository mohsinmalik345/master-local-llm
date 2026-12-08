"""Lesson 13.2 -- Benchmark methodology, demonstrated: what goes wrong when you skip each rule.

Parts (each prints its own section):
  sync      timing an async GPU op without torch.cuda.synchronize() (wrong) vs with it vs CUDA events
  warmup    the first calls (cuBLAS heuristics, allocator, clock ramp-up) vs steady state
  stats     N repetitions -> mean, median, stdev, 95% confidence interval (Student t), min
  thermal   a sustained load while sampling SM clock, temperature, power and throttle reasons via nvidia-smi
  clocks    can we lock clocks here? (nvidia-smi -lgc; needs admin, often unsupported on laptops/WDDM)

Run:
    python tools/gpu_lock_run.py python modules/13-performance-engineering/code/bench_methodology.py
    ... --parts stats thermal --thermal-seconds 40
"""
from __future__ import annotations

import argparse
import math
import statistics
import subprocess
import threading
import time

import torch

from llmlab.measure import save_result

# two-sided 95% Student-t critical values for small n-1 (scipy is not a dependency)
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       14: 2.145, 19: 2.093, 24: 2.064, 29: 2.045, 39: 2.023, 49: 2.010}


def t95(df: int) -> float:
    if df in T95:
        return T95[df]
    keys = sorted(T95)
    for k in keys:
        if k >= df:
            return T95[k]
    return 1.96


def summarize(xs: list[float]) -> dict:
    """Mean, median, stdev, 95% CI half-width of the mean (t-distribution), min, max, coefficient of variation."""
    n = len(xs)
    mean = statistics.fmean(xs)
    sd = statistics.stdev(xs) if n > 1 else 0.0
    half = t95(n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "median": statistics.median(xs), "stdev": sd, "ci95": half,
            "min": min(xs), "max": max(xs), "cv_pct": 100 * sd / mean if mean else float("nan")}


def smi(query: str) -> list[str]:
    out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=10)
    return [x.strip() for x in out.stdout.strip().split(",")]


def part_sync(x):
    print("\n== sync: timing x @ x (4096^2 fp16) ==")
    for _ in range(3):
        x @ x
    torch.cuda.synchronize()
    t0 = time.perf_counter(); x @ x; wrong = time.perf_counter() - t0        # returns at launch, not completion
    torch.cuda.synchronize()
    t0 = time.perf_counter(); x @ x; torch.cuda.synchronize(); right = time.perf_counter() - t0
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(); x @ x; e.record(); torch.cuda.synchronize()
    print(f"no sync      : {wrong * 1e3:8.3f} ms   <- measures only the kernel LAUNCH")
    print(f"with sync    : {right * 1e3:8.3f} ms")
    print(f"CUDA events  : {s.elapsed_time(e):8.3f} ms   <- GPU-side time, excludes Python/launch overhead")


def part_warmup(x):
    print("\n== warmup: first 8 calls of a NEW shape (4095 x 4097 fp16 matmul), ms each ==")
    y = torch.randn(4095, 4097, device="cuda", dtype=torch.float16)
    z = torch.randn(4097, 4095, device="cuda", dtype=torch.float16)
    ts = []
    for _ in range(8):
        torch.cuda.synchronize(); t0 = time.perf_counter(); y @ z; torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    print("  " + "  ".join(f"{t:.2f}" for t in ts))
    print(f"  first / median(rest) = {ts[0] / statistics.median(ts[1:]):.1f}x")


def part_stats(x, reps: int):
    print(f"\n== stats: {reps} repetitions of 20 matmuls each (TFLOP/s per repetition) ==")
    flops = 2 * x.shape[0] ** 3 * 20
    vals = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(20):
            x @ x
        e.record(); torch.cuda.synchronize()
        vals.append(flops / (s.elapsed_time(e) / 1e3) / 1e12)
    r = summarize(vals)
    print(f"  n={r['n']} mean={r['mean']:.2f} median={r['median']:.2f} stdev={r['stdev']:.2f} "
          f"95% CI = {r['mean']:.2f} +/- {r['ci95']:.2f}  min={r['min']:.2f} max={r['max']:.2f} CV={r['cv_pct']:.1f}%")
    save_result("m13_bench_stats", r, {"op": "fp16 matmul 4096^3 x20", "reps": reps}, include_hardware=False)
    return r


def part_thermal(x, seconds: float):
    print(f"\n== thermal: {seconds:.0f} s sustained fp16 matmul; nvidia-smi sampled every 2 s ==")
    samples, stop = [], threading.Event()
    q = "clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_event_reasons.active"

    def sampler():
        while not stop.is_set():
            try:
                samples.append((time.perf_counter(), smi(q)))
            except (OSError, subprocess.SubprocessError):
                pass
            stop.wait(2.0)
    th = threading.Thread(target=sampler, daemon=True)
    flops = 2 * x.shape[0] ** 3 * 10
    rates = []
    t_start = time.perf_counter()
    th.start()
    while time.perf_counter() - t_start < seconds:
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(10):
            x @ x
        e.record(); torch.cuda.synchronize()
        rates.append((time.perf_counter() - t_start, flops / (s.elapsed_time(e) / 1e3) / 1e12))
    stop.set(); th.join()
    print(f"  {'t s':>5}{'SM MHz':>8}{'mem MHz':>8}{'temp C':>7}{'power W':>8}  throttle-reasons  TFLOP/s(window)")
    for ts, f in samples:
        t = ts - t_start
        window = [r for tt, r in rates if t - 2 <= tt <= t]
        tf = statistics.fmean(window) if window else float("nan")
        print(f"  {t:5.0f}{f[0]:>8}{f[1]:>8}{f[2]:>7}{f[3]:>8}  {f[4]:<16} {tf:6.2f}")
    first = statistics.fmean(r for t, r in rates if t < 5)
    last = statistics.fmean(r for t, r in rates if t > seconds - 5)
    print(f"  mean TFLOP/s first 5 s = {first:.2f}, last 5 s = {last:.2f}  ({100 * (last / first - 1):+.1f}%)")


def part_clocks():
    print("\n== clocks: try to lock SM clocks (nvidia-smi -lgc) ==")
    out = subprocess.run(["nvidia-smi", "-lgc", "1500,1500"], capture_output=True, text=True, timeout=20)
    print(f"  exit={out.returncode}: {(out.stdout + out.stderr).strip()[:300]}")
    if out.returncode == 0:
        subprocess.run(["nvidia-smi", "-rgc"], capture_output=True, text=True, timeout=20)
        print("  (reset with nvidia-smi -rgc)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+", default=["sync", "warmup", "stats", "thermal", "clocks"])
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--thermal-seconds", type=float, default=30)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("This lab needs a CUDA GPU. The statistics helper (summarize) works anywhere.")
    print(f"GPU: {torch.cuda.get_device_name()}  idle state: SM/mem MHz, temp, W = "
          f"{smi('clocks.sm,clocks.mem,temperature.gpu,power.draw')}")
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    for p in args.parts:
        if p == "sync":
            part_sync(x)
        elif p == "warmup":
            part_warmup(x)
        elif p == "stats":
            part_stats(x, args.reps)
        elif p == "thermal":
            part_thermal(x, args.thermal_seconds)
        elif p == "clocks":
            part_clocks()


if __name__ == "__main__":
    main()

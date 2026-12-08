"""Lessons 4.1/4.2: the same values in every data type -- bit pattern, decoded value, and error.

Part 1: format limits (max, smallest normal/subnormal, machine epsilon, decimal digits) from the emulator,
        cross-checked against torch.finfo where torch has the dtype.
Part 2: a handful of values (typical weights, an activation outlier, a tiny gradient-like value) in
        fp32/fp16/bf16/fp8 e4m3/fp8 e5m2 with bit patterns.
Part 3: a block of 32 real-looking weights quantized to int8/int4/int3/int2 (absmax), MXFP4 and NVFP4.

Run:  python modules/04-numerical-precision/code/dtype_tour.py            (CPU only, < 2 s)
"""
import argparse
import math
import random

import numerics as nm


def part1():
    print("== Part 1: format limits ==")
    print(f"{'format':10s} {'bits':>4s} {'max':>12s} {'min normal':>12s} {'min subnormal':>14s} {'epsilon':>10s} "
          f"{'~decimal digits':>15s}")
    for f in nm.FORMATS.values():
        digits = (f.man_bits + 1) * math.log10(2)
        print(f"{f.name:10s} {f.bits:4d} {f.max_normal:12.4g} {f.min_normal:12.4g} {f.min_subnormal:14.4g} "
              f"{f.epsilon:10.4g} {digits:15.1f}")
    try:
        import torch
        print("\ncross-check with torch.finfo:")
        for name, dt in [("fp16", torch.float16), ("bf16", torch.bfloat16), ("fp8_e4m3", torch.float8_e4m3fn),
                         ("fp8_e5m2", torch.float8_e5m2)]:
            fi = torch.finfo(dt)
            f = nm.FORMATS[name]
            ok = (fi.max, fi.tiny, fi.eps) == (f.max_normal, f.min_normal, f.epsilon)
            print(f"  {name:9s} torch max={fi.max:<10g} tiny={fi.tiny:<10.4g} eps={fi.eps:<8g} -> "
                  f"{'matches' if ok else 'MISMATCH'}")
    except ImportError:
        print("(torch not installed: skipping finfo cross-check)")


def part2():
    print("\n== Part 2: the same values in every float format (round-to-nearest-even) ==")
    values = [0.0123, -0.4375, 3.14159265, 1000.5, 70000.0, 1e-6]
    for x in values:
        print(f"\nx = {x!r}")
        for fmt in ["fp32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2"]:
            v = nm.round_to_format(x, fmt)
            bits = nm.encode_bits(x, fmt) if fmt != "fp32" else nm.fp32_bits(x)
            if math.isfinite(v):
                rel = abs(v - x) / abs(x) * 100
                err = f"rel err {rel:9.4f}%"
            else:
                err = "OVERFLOW"
            print(f"  {fmt:9s} {bits:36s} -> {v!r:>24s}  {err}")


def part3(seed):
    print("\n== Part 3: one block of 32 weights, integer and microscaled 4-bit formats ==")
    rng = random.Random(seed)
    w = [rng.gauss(0, 0.02) for _ in range(32)]
    w[7] = 0.15  # one outlier, ~7.5 sigma: common in real LLM weight rows
    print("weights: std 0.02 Gaussian + one outlier of 0.15 at index 7")
    print(f"{'format':22s} {'levels':>6s} {'bits/w':>6s} {'scale':>10s} {'max abs err':>11s} {'SQNR dB':>8s}  "
          f"first 4 dequantized")
    print(f"{'(original)':22s} {'':6s} {'':6s} {'':10s} {'':11s} {'':8s}  {[round(v, 5) for v in w[:4]]}")
    for bits in (8, 4, 3, 2):
        codes, scale, deq = nm.quantize_symmetric(w, bits)
        lo, hi = nm.int_range(bits)
        bpw = bits + 16 / 32  # one fp16 scale per 32 weights
        print(f"{'int' + str(bits) + ' absmax (block 32)':22s} {hi - lo + 1:6d} {bpw:6.2f} {scale:10.3g} "
              f"{max(abs(a - b) for a, b in zip(w, deq)):11.5f} {nm.sqnr_db(w, deq):8.1f}  "
              f"{[round(v, 5) for v in deq[:4]]}   codes {codes[:4]}")
    without = w[:7] + w[8:]
    _, _, deq = nm.quantize_symmetric(without, 4)
    print(f"{'int4, outlier removed':22s} {15:6d} {4.5:6.2f} {'':10s} {max(abs(a - b) for a, b in zip(without, deq)):11.5f} "
          f"{nm.sqnr_db(without, deq):8.1f}  <- the outlier set the scale for everyone")
    for label, kind, blk, bpw in [("MXFP4 (E2M1, E8M0/32)", "e8m0", 32, 4.25), ("NVFP4 (E2M1, E4M3/16)", "e4m3", 16, 4.5)]:
        deq = nm.mx_block_quantize(w, block=blk, scale_kind=kind)
        print(f"{label:22s} {15:6d} {bpw:6.2f} {'':10s} {max(abs(a - b) for a, b in zip(w, deq)):11.5f} "
              f"{nm.sqnr_db(w, deq):8.1f}  {[round(v, 5) for v in deq[:4]]}")
    print("\nE2M1 (FP4) representable magnitudes:", nm.E2M1_VALUES)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    part1()
    part2()
    part3(args.seed)


if __name__ == "__main__":
    main()

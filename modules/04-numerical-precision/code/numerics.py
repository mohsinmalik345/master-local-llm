"""Module 4 helpers: emulate number formats in plain Python so every bit is visible.

Nothing here is fast; it is meant to be read. Floats are emulated exactly with round-to-nearest-even (RNE),
which is what hardware casts (torch .to(dtype)) do. Tests: tests/test_numerics.py.

Format notation ExMy: 1 sign bit, x exponent bits, y mantissa (fraction) bits, exponent bias 2**(x-1)-1.
"""
from __future__ import annotations

import math
import random
import struct
from dataclasses import dataclass


@dataclass(frozen=True)
class FloatFormat:
    name: str
    exp_bits: int
    man_bits: int
    ieee_specials: bool = True   # True: top exponent = inf/NaN (IEEE 754). False: OCP E4M3 / E2M1 style
    has_nan: bool = True          # E2M1 (FP4) has neither inf nor NaN

    @property
    def bias(self) -> int:
        return 2 ** (self.exp_bits - 1) - 1

    @property
    def bits(self) -> int:
        return 1 + self.exp_bits + self.man_bits

    @property
    def max_normal(self) -> float:
        top = 2**self.exp_bits - 1
        if self.ieee_specials:  # top exponent reserved -> largest exponent is top-1, full mantissa
            return (2 - 2.0**-self.man_bits) * 2.0 ** (top - 1 - self.bias)
        if self.has_nan:        # OCP E4M3: only S.1111.111 is NaN, so the top mantissa code is lost
            return (2 - 2.0 ** (1 - self.man_bits)) * 2.0 ** (top - self.bias)
        return (2 - 2.0**-self.man_bits) * 2.0 ** (top - self.bias)

    @property
    def min_normal(self) -> float:
        return 2.0 ** (1 - self.bias)

    @property
    def min_subnormal(self) -> float:
        return 2.0 ** (1 - self.bias - self.man_bits)

    @property
    def epsilon(self) -> float:
        """Machine epsilon: gap between 1.0 and the next representable number."""
        return 2.0**-self.man_bits


FORMATS = {f.name: f for f in [
    FloatFormat("fp32", 8, 23), FloatFormat("fp16", 5, 10), FloatFormat("bf16", 8, 7),
    FloatFormat("tf32", 8, 10),
    FloatFormat("fp8_e4m3", 4, 3, ieee_specials=False), FloatFormat("fp8_e5m2", 5, 2),
    FloatFormat("fp6_e2m3", 2, 3, ieee_specials=False, has_nan=False),
    FloatFormat("fp6_e3m2", 3, 2, ieee_specials=False, has_nan=False),
    FloatFormat("fp4_e2m1", 2, 1, ieee_specials=False, has_nan=False),
]}


def round_to_format(x: float, fmt: FloatFormat | str, saturate: bool = False) -> float:
    """Nearest representable value of `fmt` (round-to-nearest, ties-to-even).

    Overflow: IEEE formats -> +-inf; formats without inf -> NaN (as torch's float8_e4m3fn cast does) unless
    saturate=True, which clamps to +-max (what quantization kernels usually do; FP4 always saturates).
    """
    f = FORMATS[fmt] if isinstance(fmt, str) else fmt
    if math.isnan(x):
        return math.nan
    if x == 0 or math.isinf(x):
        if math.isinf(x) and not f.ieee_specials:
            return math.copysign(f.max_normal, x) if (saturate or not f.has_nan) else math.nan
        return x
    sign = -1.0 if x < 0 else 1.0
    a = abs(x)
    e = max(math.floor(math.log2(a)), 1 - f.bias)    # exponent of the binade (subnormals share the minimum)
    step = 2.0 ** (e - f.man_bits)                    # spacing of representable numbers in this binade (ULP)
    q = a / step
    r = math.floor(q)
    frac = q - r
    if frac > 0.5 or (frac == 0.5 and r % 2 == 1):    # round half to even
        r += 1
    y = r * step
    if y > f.max_normal:
        # exact IEEE rule: values >= max + ulp/2 overflow to inf; for no-inf formats treat the same way
        if f.ieee_specials:
            return sign * math.inf
        return sign * f.max_normal if (saturate or not f.has_nan) else math.nan
    return sign * y


def ulp(x: float, fmt: FloatFormat | str) -> float:
    """Unit in the last place: spacing of representable numbers at |x| (x assumed in range)."""
    f = FORMATS[fmt] if isinstance(fmt, str) else fmt
    e = max(math.floor(math.log2(abs(x))) if x else 1 - f.bias, 1 - f.bias)
    return 2.0 ** (e - f.man_bits)


def encode_bits(x: float, fmt: FloatFormat | str) -> str:
    """Bit string 'S EEEE MMM' of the RNE-rounded value of x in fmt (finite values; inf/NaN for IEEE formats)."""
    f = FORMATS[fmt] if isinstance(fmt, str) else fmt
    v = round_to_format(x, f, saturate=not f.has_nan)
    s = "1" if (v < 0 or (v == 0 and math.copysign(1, v) < 0)) else "0"
    if math.isnan(v):
        e_field = "1" * f.exp_bits
        m_field = "1" * f.man_bits if not f.ieee_specials else "1" + "0" * (f.man_bits - 1)
        return f"{s} {e_field} {m_field}"
    if math.isinf(v):
        return f"{s} {'1' * f.exp_bits} {'0' * f.man_bits}"
    a = abs(v)
    if a < f.min_normal:  # subnormal (or zero): exponent field 0, value = m * min_subnormal
        return f"{s} {'0' * f.exp_bits} {int(round(a / f.min_subnormal)):0{f.man_bits}b}"
    e = math.floor(math.log2(a))
    m = int(round((a / 2.0**e - 1) * 2**f.man_bits))
    return f"{s} {e + f.bias:0{f.exp_bits}b} {m:0{f.man_bits}b}"


def decode_bits(bits: str, fmt: FloatFormat | str) -> float:
    """Inverse of encode_bits: value of a 'S EEEE MMM' bit string (spaces optional)."""
    f = FORMATS[fmt] if isinstance(fmt, str) else fmt
    b = bits.replace(" ", "")
    assert len(b) == f.bits, f"{fmt}: expected {f.bits} bits, got {len(b)}"
    s = -1.0 if b[0] == "1" else 1.0
    e = int(b[1:1 + f.exp_bits], 2)
    m = int(b[1 + f.exp_bits:], 2)
    top = 2**f.exp_bits - 1
    if f.ieee_specials and e == top:
        return s * math.inf if m == 0 else math.nan
    if not f.ieee_specials and f.has_nan and e == top and m == 2**f.man_bits - 1:
        return math.nan
    if e == 0:
        return s * m * f.min_subnormal
    return s * (1 + m / 2**f.man_bits) * 2.0 ** (e - f.bias)


def fp32_bits(x: float) -> str:
    """The real IEEE 754 binary32 encoding (via struct), for cross-checking the emulator."""
    (u,) = struct.unpack(">I", struct.pack(">f", x))
    b = f"{u:032b}"
    return f"{b[0]} {b[1:9]} {b[9:]}"


# ---------------------------------------------------------------------------------------------- integers
def int_range(bits: int, symmetric: bool = True) -> tuple[int, int]:
    """Signed integer code range. symmetric drops the most negative code (-8 for int4) so +-max match."""
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    return (lo + 1 if symmetric else lo), hi


def quantize_symmetric(values: list[float], bits: int, scale: float | None = None):
    """absmax symmetric quantization: q = round(x / scale), scale = max|x| / qmax. Returns (codes, scale, dequant)."""
    lo, hi = int_range(bits)
    scale = scale if scale is not None else (max(abs(v) for v in values) / hi or 1.0)
    codes = [min(hi, max(lo, round_half_even(v / scale))) for v in values]
    return codes, scale, [c * scale for c in codes]


def quantize_asymmetric(values: list[float], bits: int):
    """min-max (affine) quantization with an integer zero point: x ~ (q - z) * scale, q in [0, 2^bits - 1]."""
    qmax = 2**bits - 1
    lo, hi = min(values), max(values)
    scale = (hi - lo) / qmax or 1.0
    z = round_half_even(-lo / scale)
    codes = [min(qmax, max(0, round_half_even(v / scale) + z)) for v in values]
    return codes, scale, z, [(c - z) * scale for c in codes]


def round_half_even(x: float) -> int:
    return int(round(x))  # Python's round() is round-half-to-even


def stochastic_round(x: float, step: float, rng: random.Random) -> float:
    """Round x to a multiple of `step`, up with probability equal to the distance from the lower multiple.
    Unbiased: E[result] = x. Used in low-precision training; RNE is biased when many tiny updates are added."""
    lo = math.floor(x / step) * step
    return lo + step if rng.random() < (x - lo) / step else lo


# ------------------------------------------------------------------------------------- block (micro) scaling
E2M1_VALUES = sorted({round_to_format(m * 2.0**e, "fp4_e2m1") for e in range(-1, 3) for m in (1, 1.5)} | {0.0})


def mx_block_quantize(values: list[float], elem: str = "fp4_e2m1", block: int = 32, scale_kind: str = "e8m0"):
    """Emulate microscaling: each block of `block` values shares one scale.

    scale_kind='e8m0' (OCP MX): scale is a power of two, 2**(floor(log2(amax)) - emax_elem) (spec's choice).
    scale_kind='e4m3' (NVFP4): scale = amax / max_elem, itself rounded to FP8 E4M3 (per-tensor FP32 scale
    omitted here; it only matters when block scales would leave E4M3's range).
    Returns dequantized values.
    """
    f = FORMATS[elem]
    emax_elem = math.floor(math.log2(f.max_normal))
    out = []
    for i in range(0, len(values), block):
        blk = values[i:i + block]
        amax = max(abs(v) for v in blk)
        if amax == 0:
            out += [0.0] * len(blk)
            continue
        if scale_kind == "e8m0":
            scale = 2.0 ** (math.floor(math.log2(amax)) - emax_elem)
        else:
            scale = round_to_format(amax / f.max_normal, "fp8_e4m3", saturate=True)
        out += [round_to_format(v / scale, f, saturate=True) * scale for v in blk]
    return out


def sqnr_db(ref: list[float], approx: list[float]) -> float:
    """Signal-to-quantization-noise ratio in dB: 10*log10(sum x^2 / sum (x - x_hat)^2). +6 dB ~ one more bit."""
    sig = sum(v * v for v in ref)
    noise = sum((a - b) ** 2 for a, b in zip(ref, approx))
    return math.inf if noise == 0 else 10 * math.log10(sig / noise)

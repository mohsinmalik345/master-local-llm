"""Known-answer tests for modules/04-numerical-precision/code/numerics.py (CPU only, < 5 s).
Run: python -m pytest tests/test_numerics.py -q"""
import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules" / "04-numerical-precision" / "code"))
import numerics as nm  # noqa: E402


@pytest.mark.parametrize("fmt,max_,eps,min_sub", [
    ("fp32", 3.4028234663852886e38, 2**-23, 2**-149),
    ("fp16", 65504.0, 2**-10, 2**-24),
    ("bf16", 3.3895313892515355e38, 2**-7, 2**-133),
    ("fp8_e4m3", 448.0, 2**-3, 2**-9),
    ("fp8_e5m2", 57344.0, 2**-2, 2**-16),
    ("fp4_e2m1", 6.0, 0.5, 0.5),
])
def test_format_limits(fmt, max_, eps, min_sub):
    f = nm.FORMATS[fmt]
    assert f.max_normal == max_
    assert f.epsilon == eps
    assert f.min_subnormal == min_sub


def test_matches_ieee_fp32_encoding():
    for x in [1.0, -2.5, 0.1, 3.14159, 1e-40, 65504.0]:
        assert nm.encode_bits(x, "fp32") == nm.fp32_bits(x)


def test_round_trip_and_known_bits():
    assert nm.encode_bits(1.0, "fp16") == "0 01111 0000000000"
    assert nm.encode_bits(-2.0, "bf16") == "1 10000000 0000000"
    assert nm.encode_bits(448.0, "fp8_e4m3") == "0 1111 110"
    assert math.isnan(nm.decode_bits("0 1111 111", "fp8_e4m3"))
    assert nm.decode_bits("0 11111 00", "fp8_e5m2") == math.inf
    for x in [0.1, -3.3, 1e-6, 300.0]:
        for fmt in ["fp16", "bf16", "fp8_e4m3", "fp8_e5m2"]:
            v = nm.round_to_format(x, fmt)
            assert nm.decode_bits(nm.encode_bits(x, fmt), fmt) == v


def test_rounding_matches_torch_casts():
    torch = pytest.importorskip("torch")
    rng = random.Random(0)
    xs = [rng.gauss(0, 1) * 10 ** rng.uniform(-6, 4) for _ in range(2000)] + [65519.0, 65520.0, 464.0, 1e-8]
    t = torch.tensor(xs, dtype=torch.float64)
    for fmt, dt in [("fp16", torch.float16), ("bf16", torch.bfloat16),
                    ("fp8_e4m3", torch.float8_e4m3fn), ("fp8_e5m2", torch.float8_e5m2)]:
        ref = t.to(torch.float32).to(dt).to(torch.float64).tolist()
        ours = [nm.round_to_format(float(torch.tensor(x, dtype=torch.float32)), fmt) for x in xs]
        bad = [(x, a, b) for x, a, b in zip(xs, ours, ref) if not (a == b or (math.isnan(a) and math.isnan(b)))]
        assert not bad, f"{fmt}: {bad[:3]}"


def test_overflow_behaviour():
    assert nm.round_to_format(70000.0, "fp16") == math.inf
    assert math.isnan(nm.round_to_format(500.0, "fp8_e4m3"))
    assert nm.round_to_format(500.0, "fp8_e4m3", saturate=True) == 448.0
    assert nm.round_to_format(100.0, "fp4_e2m1") == 6.0


def test_int_quantization():
    codes, scale, deq = nm.quantize_symmetric([-1.0, 0.5, 1.0], 8)
    assert codes == [-127, 64, 127] and scale == pytest.approx(1 / 127)
    assert nm.int_range(4) == (-7, 7) and nm.int_range(2, symmetric=False) == (-2, 1)
    codes, scale, z, deq = nm.quantize_asymmetric([0.0, 1.0, 3.0], 2)
    assert codes == [0, 1, 3] and deq == pytest.approx([0.0, 1.0, 3.0])


def test_block_scaling_and_sqnr():
    rng = random.Random(1)
    x = [rng.gauss(0, 1) for _ in range(256)]
    mx = nm.mx_block_quantize(x, block=32, scale_kind="e8m0")
    nv = nm.mx_block_quantize(x, block=16, scale_kind="e4m3")
    assert 5 < nm.sqnr_db(x, mx) < 25 and nm.sqnr_db(x, nv) > nm.sqnr_db(x, mx) - 1
    assert nm.sqnr_db(x, x) == math.inf


def test_stochastic_rounding_is_unbiased():
    rng = random.Random(2)
    vals = [nm.stochastic_round(0.3, 1.0, rng) for _ in range(20000)]
    assert sum(vals) / len(vals) == pytest.approx(0.3, abs=0.02)

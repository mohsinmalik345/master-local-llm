"""Known-answer tests for modules/05-quantization/code/quantlib.py (CPU only, no model loads, < 10 s).
Run: python -m pytest tests/test_quantization.py -q"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules" / "05-quantization" / "code"))
import quantlib as ql  # noqa: E402


def test_worked_example_symmetric_and_asymmetric():
    # The 8-number example from lesson 5.1, section 4.
    x = torch.tensor([[-0.62, -0.15, 0.0, 0.08, 0.21, 0.33, 0.47, 1.10]])
    s, z, qmin, qmax = ql.quant_params(x, 4, symmetric=True)
    assert s.item() == pytest.approx(1.10 / 7)
    q = ql.quantize(x, s, z, qmin, qmax)
    assert q.tolist() == [[-4, -1, 0, 1, 1, 2, 3, 7]]
    s, z, qmin, qmax = ql.quant_params(x, 4, symmetric=False)
    assert s.item() == pytest.approx(1.72 / 15)
    assert z.item() == 5
    assert ql.quantize(x, s, z, qmin, qmax).tolist() == [[0, 4, 5, 6, 7, 8, 9, 15]]


def test_error_shrinks_with_bits_and_granularity():
    torch.manual_seed(0)
    w = torch.randn(64, 256) * torch.logspace(-1, 1, 64)[:, None]      # rows with very different ranges
    err = {(b, g): ql.error_stats(w, ql.fake_quant(w, b, True, g, 32))["mse"]
           for b in (8, 4, 3) for g in ("tensor", "channel", "group")}
    for g in ("tensor", "channel", "group"):
        assert err[(8, g)] < err[(4, g)] < err[(3, g)]
    for b in (8, 4, 3):
        assert err[(b, "group")] < err[(b, "channel")] < err[(b, "tensor")]
    # 8-bit per-channel symmetric: SQNR should be ~ 6.02*8 dB minus a crest-factor penalty, i.e. > 35 dB
    assert ql.error_stats(w, ql.fake_quant(w, 8, True, "channel"))["sqnr_db"] > 35


def test_effective_bits_matches_llmlab_formats():
    from llmlab.vram import WEIGHT_FORMATS
    shape = (4096, 4096)
    assert ql.effective_bits(4, "group", shape, 128, symmetric=False) == pytest.approx(
        WEIGHT_FORMATS["gptq-int4-g128"].bits_per_weight, abs=1e-3)


def test_nf4_codebook_matches_bitsandbytes_table():
    bnb_nf4 = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
               -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
               0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
               0.7229568362236023, 1.0]
    assert torch.allclose(ql.nf4_codebook(), torch.tensor(bnb_nf4), atol=1e-6)


def test_nf4_roundtrip_and_double_quant():
    torch.manual_seed(0)
    w = torch.randn(32, 128) * 0.02
    code = ql.nf4_codebook()
    idx, absmax = ql.codebook_quantize(w, code, 64)
    assert idx.max() <= 15 and absmax.shape == (64, 1)
    w_hat = ql.codebook_dequantize(idx, absmax, code, w.shape)
    assert ql.error_stats(w, w_hat)["rel_err"] < 0.12
    dq = ql.double_quant_absmax(absmax)
    assert torch.allclose(dq, absmax, rtol=0.02)


def test_ggml_q8_0_and_q4_0_match_gguf_reference():
    gq = pytest.importorskip("gguf.quants")
    from gguf.constants import GGMLQuantizationType as T
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((4, 64)) * 0.05).astype(np.float32)
    assert np.array_equal(ql.q8_0_encode(x).reshape(4, -1), gq.quantize(x, T.Q8_0))
    assert np.array_equal(ql.q4_0_encode(x).reshape(4, -1), gq.quantize(x, T.Q4_0))
    np.testing.assert_allclose(ql.q4_0_decode(ql.q4_0_encode(x)),
                               gq.dequantize(gq.quantize(x, T.Q4_0), T.Q4_0).reshape(-1))
    np.testing.assert_allclose(ql.q8_0_decode(ql.q8_0_encode(x)),
                               gq.dequantize(gq.quantize(x, T.Q8_0), T.Q8_0).reshape(-1))


def test_q4_k_decoder_matches_gguf_on_random_blocks():
    gq = pytest.importorskip("gguf.quants")
    from gguf.constants import GGMLQuantizationType as T
    rng = np.random.default_rng(1)
    raw = rng.integers(0, 256, size=(8, 144), dtype=np.uint8)
    raw[:, 0:2] = np.array([0.01], dtype=np.float16).view(np.uint8)    # d    (avoid random NaN/inf halves)
    raw[:, 2:4] = np.array([0.003], dtype=np.float16).view(np.uint8)   # dmin
    np.testing.assert_allclose(ql.q4_k_decode(raw), gq.dequantize(raw, T.Q4_K).reshape(-1), rtol=1e-6)


def test_gptq_and_awq_beat_round_to_nearest():
    torch.manual_seed(0)
    n_in, n_out = 128, 64
    # strongly correlated (low-rank + noise) inputs with a few large channels, like real LLM activations
    x = torch.randn(2048, 16) @ torch.randn(16, n_in) + 0.3 * torch.randn(2048, n_in)
    x[:, :4] *= 8
    w = torch.randn(n_out, n_in) * 0.05
    rtn = ql.layer_output_rel_err(w, ql.fake_quant(w, 3, False, "group", 32), x)
    gptq = ql.layer_output_rel_err(w, ql.gptq_quantize(w, ql.hessian(x), 3, 32), x)
    awq_w, alpha, _ = ql.awq_search(w, x, 3, 32, grid=10)
    assert gptq < 0.5 * rtn                        # measured: 0.033 vs 0.177
    assert ql.layer_output_rel_err(w, awq_w, x) <= rtn + 1e-9 and 0 <= alpha <= 1


def test_llm_int8_decomposition_reduces_error_with_outliers():
    torch.manual_seed(0)
    x = torch.randn(64, 256)
    x[:, 7] *= 40                                    # one systematic outlier feature, like real LLMs
    w = torch.randn(128, 256) * 0.05
    y = x @ w.T
    plain = (ql.int8_vectorwise_matmul(x, w) - y).norm() / y.norm()
    mixed, n_cols = ql.llm_int8_matmul(x, w, 6.0)
    assert n_cols >= 1
    assert (mixed - y).norm() / y.norm() < plain


def test_fp8_and_hqq_reasonable():
    torch.manual_seed(0)
    w = torch.randn(64, 256) * 0.02
    assert ql.error_stats(w, ql.fake_fp8(w))["rel_err"] < 0.05           # E4M3: 3 mantissa bits
    rtn = ql.error_stats(w, ql.fake_quant(w, 4, False, "group", 64))["mse"]
    hqq = ql.error_stats(w, ql.hqq_fake_quant(w, 4, 64))["mse"]
    assert hqq < 1.5 * rtn   # HQQ minimises an Lp (p<1) loss, not MSE: it should stay close to RTN's MSE


def test_windows_score_every_token_once():
    spans = list(ql.windows(2048, 512, 256))
    scored = [t for b, e in spans for t in range(e - 256, e)]
    assert scored == list(range(256, 2048))

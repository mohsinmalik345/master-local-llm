"""Fast CPU tests for Module 1 (fundamentals) and Module 2 (transformer architecture) code.
No downloads, no model loads.  Run: python -m pytest tests/test_fundamentals.py -q
"""
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
M01 = ROOT / "modules" / "01-llm-fundamentals" / "code"
M02 = ROOT / "modules" / "02-transformer-architecture" / "code"


def load(path: Path, name: str, deps: dict | None = None):
    """Import a lesson script under a unique name; `deps` temporarily provides modules it imports by plain name."""
    saved = {k: sys.modules.get(k) for k in deps or {}}
    sys.modules.update(deps or {})
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


bpe = load(M01 / "bpe_from_scratch.py", "m01_bpe")
sampling = load(M01 / "sampling.py", "m01_sampling")
tiny = load(M01 / "tiny_lm.py", "m01_tiny_lm", {"sampling": sampling})
attn = load(M02 / "attention.py", "m02_attention")
rope = load(M02 / "rope.py", "m02_rope")
actn = load(M02 / "activations_norms.py", "m02_activations")
block = load(M02 / "qwen2_block_from_scratch.py", "m02_block")


# ---------------------------------------------------------------- Module 1 --------------------------------
def test_bpe_round_trip_and_generalisation():
    corpus = " ".join(["low"] * 5 + ["lower"] * 2 + ["newest"] * 6 + ["widest"] * 3)
    tok = bpe.BPETokenizer(bpe.train_bpe(corpus, 50))
    for text in ["lowest newer", "naïve 東京 🙂", "12345", ""]:
        assert tok.decode(tok.encode(text)) == text
    assert len(tok.encode("lowest")) <= 2          # 'low' + 'est' learned although 'lowest' is unseen
    assert tok.vocab_size == 256 + len(tok.ranks)


def test_stable_softmax():
    z = torch.tensor([1000.0, 999.0, 998.0])
    assert torch.isnan(sampling.naive_softmax(z)).all()
    p = sampling.softmax(z)
    assert torch.allclose(p, torch.softmax(z, 0)) and abs(p.sum().item() - 1) < 1e-6
    assert torch.allclose(sampling.softmax(torch.tensor([2.0, 1.0, 0.1])), torch.tensor([0.659, 0.242, 0.099]), atol=1e-3)


def test_filters_on_worked_example():
    z = torch.tensor([3.0, 2.0, 1.0, 0.0, -1.0])
    kept = lambda l: (~torch.isinf(l)).nonzero().flatten().tolist()  # noqa: E731
    assert kept(sampling.top_k_filter(z, 2)) == [0, 1]
    assert kept(sampling.top_p_filter(z, 0.9)) == [0, 1, 2]
    assert kept(sampling.top_p_filter(z, 0.8)) == [0, 1]
    assert kept(sampling.top_p_filter(z / 0.5, 0.8)) == [0]
    pen = sampling.apply_repetition_penalty(z, [0, 4], 1.3)
    assert pen[0].item() == pytest.approx(3 / 1.3) and pen[4].item() == pytest.approx(-1.3)


def test_generate_stops_on_stop_token_and_greedy_is_argmax():
    def fake_logits(ids):  # always prefers token (last + 1) % 5
        l = torch.full((5,), -10.0)
        l[(ids[-1] + 1) % 5] = 10.0
        return l
    out = sampling.generate(fake_logits, [0], 10, stop_ids={3}, greedy=True)
    assert out == [1, 2, 3]
    g = torch.Generator().manual_seed(0)
    assert sampling.sample_next(torch.tensor([0.0, 5.0, 1.0]), greedy=True) == 1
    assert sampling.sample_next(torch.tensor([0.0, 50.0, 1.0]), temperature=1.0, generator=g) == 1


def test_tiny_lm_grammar_and_model_shapes():
    text = tiny.make_corpus(500, seed=1)
    assert all(tiny.check_line(l)[1] for l in text.splitlines())
    assert tiny.check_line("alice has 3 apples. bob gives him 4 more. now alice has 7 apples.") == ("arith", False)
    assert 0.15 < tiny.entropy_floor(text) < 0.19
    m = tiny.TinyGPT(vocab=38, block_size=16, d=32, n_layer=2, n_head=4)
    logits = m(torch.randint(0, 38, (2, 16)))
    assert logits.shape == (2, 16, 38)
    assert abs(F.cross_entropy(logits.reshape(-1, 38), torch.randint(0, 38, (32,))).item() - math.log(38)) < 0.3


# ---------------------------------------------------------------- Module 2 --------------------------------
def test_attention_matches_torch_sdpa_and_is_causal():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 7, 16) for _ in range(3))
    ours = attn.attention(q, k, v, attn.causal_mask(7, 7))
    assert torch.allclose(ours, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-5)
    m = attn.causal_mask(2, 5)                          # 2 new queries after 3 cached tokens
    assert m.tolist() == [[True] * 4 + [False], [True] * 5]


def test_gqa_cache_and_mha_equivalence():
    torch.manual_seed(0)
    gqa = attn.GroupedQueryAttention(32, n_heads=4, n_kv_heads=2).eval()
    x = torch.randn(1, 6, 32)
    full, (k, _) = gqa(x)
    assert k.shape == (1, 2, 6, 8)                      # cache holds only H_kv heads
    pre, cache = gqa(x[:, :4])
    o5, cache = gqa(x[:, 4:5], cache)
    o6, cache = gqa(x[:, 5:6], cache)
    assert torch.allclose(full, torch.cat([pre, o5, o6], 1), atol=1e-5)
    rep = attn.repeat_kv(torch.arange(4.0).view(1, 2, 2, 1), 2)
    assert rep[0, :, 0, 0].tolist() == [0.0, 0.0, 2.0, 2.0]


def test_rope_relative_property_and_layouts():
    d, inv = 16, rope.inv_frequencies(16, 10000.0)
    q, k = torch.randn(d, dtype=torch.float64), torch.randn(d, dtype=torch.float64)
    s = lambda m, n: float(rope.rope_half(q[None], torch.tensor([m]), inv)[0] @ rope.rope_half(k[None], torch.tensor([n]), inv)[0])  # noqa: E731
    assert s(7, 3) == pytest.approx(s(107, 103), abs=1e-9)
    x = torch.randn(3, d, dtype=torch.float64)
    pos = torch.arange(3)
    assert torch.allclose(rope.rope_half(x, pos, inv).norm(dim=-1), x.norm(dim=-1))
    perm = torch.cat([torch.arange(0, d, 2), torch.arange(1, d, 2)])
    assert torch.allclose(rope.rope_pairs(x, pos, inv)[:, perm], rope.rope_half(x[:, perm], pos, inv))


def test_activations_and_norms():
    x = torch.linspace(-4, 4, 101)
    assert torch.allclose(actn.gelu_erf(x), F.gelu(x), atol=1e-6)
    assert torch.allclose(actn.silu(x), F.silu(x), atol=1e-6)
    y = torch.randn(4, 32) * 3 + 1
    g = torch.rand(32) + 0.5
    assert torch.allclose(actn.rms_norm(y, g), torch.nn.functional.rms_norm(y, (32,), g, 1e-6), atol=1e-5)
    assert torch.allclose(actn.layer_norm(y, g, torch.zeros(32)), F.layer_norm(y, (32,), g, None, 1e-5), atol=1e-5)


def test_qwen2_layer_matches_reference_formulas():
    """Our functional Qwen2 layer == an nn.Module composition of the same ops with random weights (GQA 4q/2kv)."""
    torch.manual_seed(0)

    class Cfg:
        hidden_size, num_attention_heads, num_key_value_heads, intermediate_size, rms_norm_eps = 32, 4, 2, 48, 1e-6
    D, H, Hkv, d, I = 32, 4, 2, 8, 48
    w = {"input_layernorm.weight": torch.rand(D) + 0.5, "post_attention_layernorm.weight": torch.rand(D) + 0.5,
         "self_attn.q_proj.weight": torch.randn(H * d, D) * 0.2, "self_attn.q_proj.bias": torch.randn(H * d) * 0.1,
         "self_attn.k_proj.weight": torch.randn(Hkv * d, D) * 0.2, "self_attn.k_proj.bias": torch.randn(Hkv * d) * 0.1,
         "self_attn.v_proj.weight": torch.randn(Hkv * d, D) * 0.2, "self_attn.v_proj.bias": torch.randn(Hkv * d) * 0.1,
         "self_attn.o_proj.weight": torch.randn(D, H * d) * 0.2, "mlp.gate_proj.weight": torch.randn(I, D) * 0.2,
         "mlp.up_proj.weight": torch.randn(I, D) * 0.2, "mlp.down_proj.weight": torch.randn(D, I) * 0.2}
    T = 5
    x = torch.randn(1, T, D)
    cos, sin = block.rope_cos_sin(T, d, 10000.0, "cpu", torch.float32)
    ours = block.qwen2_layer(x, w, Cfg, cos, sin)
    # Reference: same math via torch.nn.functional + the attention module from lesson 2.2's code
    h = F.rms_norm(x, (D,), w["input_layernorm.weight"], 1e-6)
    q = F.linear(h, w["self_attn.q_proj.weight"], w["self_attn.q_proj.bias"]).view(1, T, H, d).transpose(1, 2)
    k = F.linear(h, w["self_attn.k_proj.weight"], w["self_attn.k_proj.bias"]).view(1, T, Hkv, d).transpose(1, 2)
    v = F.linear(h, w["self_attn.v_proj.weight"], w["self_attn.v_proj.bias"]).view(1, T, Hkv, d).transpose(1, 2)
    pos, inv = torch.arange(T), rope.inv_frequencies(d, 10000.0)
    q, k = rope.rope_half(q.double(), pos, inv).float(), rope.rope_half(k.double(), pos, inv).float()
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).transpose(1, 2).reshape(1, T, D)
    x2 = x + F.linear(a, w["self_attn.o_proj.weight"])
    h2 = F.rms_norm(x2, (D,), w["post_attention_layernorm.weight"], 1e-6)
    ref = x2 + F.linear(F.silu(F.linear(h2, w["mlp.gate_proj.weight"])) * F.linear(h2, w["mlp.up_proj.weight"]),
                        w["mlp.down_proj.weight"])
    assert torch.allclose(ours, ref, atol=1e-5)

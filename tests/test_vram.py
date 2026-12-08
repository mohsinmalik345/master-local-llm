"""Known-answer tests for llmlab.vram. Run: python -m pytest tests -q"""
import pytest

from llmlab import vram

QWEN05_CONFIG = {  # Qwen/Qwen2.5-0.5B-Instruct config.json (relevant keys)
    "model_type": "qwen2", "hidden_size": 896, "intermediate_size": 4864, "num_attention_heads": 14,
    "num_hidden_layers": 24, "num_key_value_heads": 2, "vocab_size": 151936, "tie_word_embeddings": True,
    "sliding_window": 32768, "use_sliding_window": False,
}


def test_param_count_from_config_matches_published():
    spec = vram.from_hf_config(QWEN05_CONFIG)
    # Published count 494,032,768 includes q/k/v biases (24 layers x 1152); the config formula omits biases.
    assert spec.params == pytest.approx(494_032_768, abs=24 * 1152)
    assert spec.sliding_layers == 0


def test_kv_cache_per_token_known_values():
    ex = vram.EXAMPLES
    # Llama-3.1-8B: 2 * 32 layers * 8 kv heads * 128 dim * 2 bytes = 128 KiB per token
    assert vram.kv_cache_bytes(ex["Llama-3.1-8B"], 1) == 131072
    # Llama-2-7B (MHA, 32 kv heads) at 4096 tokens = 2 GiB
    assert vram.kv_cache_bytes(ex["Llama-2-7B (MHA)"], 4096) == 2 * 2**30
    # Llama-3.1-70B at 128K tokens = 40 GiB
    assert vram.kv_cache_bytes(ex["Llama-3.1-70B"], 131072) == 40 * 2**30


def test_kv_scales_linearly_with_batch_and_dtype():
    s = vram.EXAMPLES["Llama-3.1-8B"]
    base = vram.kv_cache_bytes(s, 8192)
    assert vram.kv_cache_bytes(s, 8192, batch=4) == 4 * base
    assert vram.kv_cache_bytes(s, 8192, kv_dtype="fp8") == base / 2


def test_mla_and_sliding_window_adjustments():
    ds = vram.EXAMPLES["DeepSeek-V3 (MoE+MLA)"]
    assert vram.kv_cache_bytes(ds, 1) == 61 * 576 * 2
    mistral = vram.from_hf_config({**QWEN05_CONFIG, "model_type": "mistral", "use_sliding_window": True,
                                   "sliding_window": 4096, "tie_word_embeddings": False})
    assert mistral.sliding_layers == 24
    assert vram.kv_cache_bytes(mistral, 32768) == vram.kv_cache_bytes(mistral, 4096)


def test_weight_formats():
    s = vram.EXAMPLES["Llama-3.1-8B"]
    assert vram.weight_bytes(s, "bf16") == s.params * 2
    # bitsandbytes keeps embeddings + lm_head (2 x 128256 x 4096) in 16-bit
    nf4 = vram.weight_bytes(s, "nf4")
    assert nf4 == pytest.approx((s.params - s.embedding_params) * 4.127 / 8 + s.embedding_params * 2)
    assert vram.weight_bytes(s, "q4_k_m") < vram.weight_bytes(s, "q8_0") < vram.weight_bytes(s, "fp16")


def test_estimate_fit_and_max_context():
    s = vram.EXAMPLES["Llama-3.1-8B"]
    e = vram.estimate(s, "q4_k_m", context=8192, budget_gib=8)
    assert e.fits and e.headroom_gib > 0
    assert not vram.estimate(s, "bf16", context=8192, budget_gib=8).fits
    ctx = vram.max_context(s, 8, weight_format="q4_k_m", prefill_chunk=512)
    assert vram.estimate(s, "q4_k_m", context=ctx, prefill_chunk=512, budget_gib=8).fits
    assert not vram.estimate(s, "q4_k_m", context=ctx + 512, prefill_chunk=512, budget_gib=8).fits


def test_decode_roofline():
    s = vram.EXAMPLES["Llama-3.1-8B"]
    # 1000 GB/s over ~16 GB of bf16 weights -> ~62 tok/s upper bound at short context
    assert 55 < vram.decode_tok_s_upper_bound(s, "bf16", 1, 1000) < 65

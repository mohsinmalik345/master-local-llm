"""VRAM estimator for decoder-only transformer inference.

All results are ESTIMATES. The weight and KV-cache terms are exact arithmetic given the inputs; the activation,
runtime-overhead and fragmentation terms are engineering heuristics that you should calibrate on your own hardware
(Module 6, lesson 3 shows how). Units: GiB = 2**30 bytes (the unit nvidia-smi's MiB column is based on).

Core formulas (Module 6):
  weight_bytes = quantized_params * bits_per_weight / 8 + unquantized_params * 2
  kv_bytes     = 2 * layers * seq_len * kv_heads * head_dim * bytes_per_element * batch
                 (the 2 is one K tensor plus one V tensor; MLA and sliding-window models adjust this)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

GiB = 2**30


@dataclass(frozen=True)
class WeightFormat:
    name: str
    bits_per_weight: float          # effective bits INCLUDING scales/zero-points/block metadata
    quantizes_embeddings: bool      # False -> embedding + lm_head stay in 16-bit (bitsandbytes, GPTQ, AWQ)
    note: str = ""


# Effective bits per weight. Block formats: bits = (payload + metadata bytes) * 8 / block size.
# GGUF "_M"/"_S" mixes use several block types per model; their values are typical file-level averages
# for Llama-class models and vary by architecture -- measure the real file size when you have it.
WEIGHT_FORMATS = {f.name: f for f in [
    WeightFormat("fp32", 32, True, "full precision"),
    WeightFormat("fp16", 16, True), WeightFormat("bf16", 16, True),
    WeightFormat("fp8", 8.0, False, "E4M3 weights + per-tensor/channel scales (negligible)"),
    WeightFormat("int8", 8.0, False, "bitsandbytes LLM.int8(): per-row scales; outlier columns computed in fp16"),
    WeightFormat("nf4", 4.127, False, "bitsandbytes NF4, block 64, double-quantized absmax (4 + 8/64 + 32/16384)"),
    WeightFormat("nf4-nodq", 4.5, False, "bitsandbytes NF4 without double quant (4 + 32/64)"),
    WeightFormat("fp4", 4.127, False, "bitsandbytes FP4, same block layout as NF4"),
    WeightFormat("gptq-int4-g128", 4.156, False, "4-bit + fp16 scale + 4-bit zero per 128 weights"),
    WeightFormat("awq-int4-g128", 4.156, False, "same storage layout class as GPTQ g128"),
    WeightFormat("gptq-int8-g128", 8.156, False),
    WeightFormat("q8_0", 8.5, True, "32 int8 + one fp16 scale per block (34 bytes / 32 weights)"),
    WeightFormat("q6_k", 6.5625, True, "256-weight super-block, 210 bytes"),
    WeightFormat("q5_k_m", 5.7, True, "mostly Q5_K (5.5 bpw) with some Q6_K tensors -- approximate"),
    WeightFormat("q5_k_s", 5.54, True, "approximate"),
    WeightFormat("q5_0", 5.5, True, "22 bytes / 32 weights"),
    WeightFormat("q4_k_m", 4.85, True, "mostly Q4_K (4.5 bpw) with some Q6_K tensors -- approximate"),
    # shortcut: small tied-embedding models (e.g. Qwen2.5-0.5B GGUF) measure ~38% larger (q8_0 ~22%): the
    # embedding is stored twice and 896-wide rows cannot use K-quants. Read the real GGUF size for such models.
    WeightFormat("q4_k_s", 4.58, True, "approximate"),
    WeightFormat("q4_0", 4.5, True, "16 bytes of nibbles + fp16 scale per 32 weights"),
    WeightFormat("q4_1", 5.0, True, "adds an fp16 min per block"),
    WeightFormat("iq4_xs", 4.25, True, "non-linear 4-bit, 256 super-block"),
    WeightFormat("q3_k_m", 3.91, True, "approximate mix of Q3_K/Q4_K/Q5_K"),
    WeightFormat("q2_k", 2.96, True, "approximate mix; pure Q2_K blocks are 2.625 bpw"),
    WeightFormat("iq2_xxs", 2.06, True, "needs an importance matrix; large quality loss on small models"),
]}

# Bytes per KV-cache element. llama.cpp q8_0/q4_0 include their per-32-element fp16 scale.
KV_BYTES = {"fp32": 4.0, "fp16": 2.0, "bf16": 2.0, "fp8": 1.0, "int8": 1.0, "q8_0": 1.0625,
            "int4": 0.5, "q4_0": 0.5625}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params: float               # total parameters (exact if you have it; see from_hf_config)
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    intermediate: int = 0
    tied_embeddings: bool = False
    active_params: float | None = None    # MoE: parameters used per token (affects speed, not memory)
    kv_dim_override: int | None = None    # MLA: cached elements per token per layer (replaces 2*kv_heads*head_dim)
    sliding_window: int | None = None
    sliding_layers: int = 0               # how many of `layers` use the sliding window

    @property
    def embedding_params(self) -> float:
        return self.vocab * self.hidden * (1 if self.tied_embeddings else 2)

    def kv_elements_per_token(self, seq_len: int) -> float:
        """K+V elements cached for one sequence of length seq_len, summed over layers."""
        per_layer = self.kv_dim_override or 2 * self.kv_heads * self.head_dim
        full_layers = self.layers - self.sliding_layers
        sliding_len = min(seq_len, self.sliding_window) if self.sliding_window else seq_len
        return per_layer * (full_layers * seq_len + self.sliding_layers * sliding_len)


@dataclass
class Estimate:
    weights_gib: float
    kv_cache_gib: float
    activations_gib: float
    overhead_gib: float
    total_gib: float
    budget_gib: float | None = None
    breakdown: dict = field(default_factory=dict)

    @property
    def fits(self) -> bool | None:
        return None if self.budget_gib is None else self.total_gib <= self.budget_gib

    @property
    def headroom_gib(self) -> float | None:
        return None if self.budget_gib is None else self.budget_gib - self.total_gib


def weight_bytes(spec: ModelSpec, fmt: str | WeightFormat) -> float:
    f = WEIGHT_FORMATS[fmt] if isinstance(fmt, str) else fmt
    if f.quantizes_embeddings:
        return spec.params * f.bits_per_weight / 8
    quantized = max(spec.params - spec.embedding_params, 0)
    return quantized * f.bits_per_weight / 8 + spec.embedding_params * 2


def kv_cache_bytes(spec: ModelSpec, seq_len: int, kv_dtype: str = "fp16", batch: int = 1) -> float:
    return spec.kv_elements_per_token(seq_len) * KV_BYTES[kv_dtype] * batch


def activation_bytes(spec: ModelSpec, tokens_in_flight: int, batch: int = 1, act_bytes: int = 2,
                     attention: str = "sdpa") -> float:
    """HEURISTIC peak transient memory for one forward pass over `tokens_in_flight` tokens per sequence.

    Live tensors in one layer are roughly: residual stream + norm output + Q/K/V/attn-out (~4*hidden) plus the
    gated MLP's two up-projections and their product (~3*intermediate). Logits are counted for the last token
    only (Transformers and llama.cpp compute prompt logits only where needed). 'eager' attention also
    materialises a heads x n x n fp32 score matrix -- the reason long prompts OOM without SDPA/FlashAttention.
    Known gap: llama.cpp reserves a compute buffer incl. logits per micro-batch, measured ~17x this estimate
    for Qwen2.5-0.5B (Module 6 lesson 6.3). Calibrate runtime_overhead_gib (~0.95 GiB measured there).
    """
    n = tokens_in_flight * batch
    inter = spec.intermediate or 4 * spec.hidden
    per_token = (4 * spec.hidden + 3 * inter) * act_bytes
    logits = batch * spec.vocab * 4
    scores = batch * spec.heads * tokens_in_flight**2 * 4 if attention == "eager" else 0
    return n * per_token + logits + scores


def estimate(spec: ModelSpec, weight_format: str = "bf16", context: int = 4096, batch: int = 1,
             kv_dtype: str = "fp16", prefill_chunk: int | None = None, runtime_overhead_gib: float = 0.6,
             fragmentation: float = 0.05, attention: str = "sdpa", budget_gib: float | None = None) -> Estimate:
    """Estimate inference VRAM.

    context            tokens per sequence the KV cache must hold (prompt + generated)
    batch              concurrent sequences (batch size x concurrent requests)
    prefill_chunk      tokens processed per forward pass during prefill (None = whole prompt, as in plain
                       Transformers; llama.cpp default micro-batch is 512; vLLM uses chunked prefill)
    runtime_overhead   CUDA context + kernel libraries (cuBLAS, etc.). ~0.3-1.0 GiB; calibrate it (Module 6)
    fragmentation      fraction added to dynamic allocations for allocator caching/fragmentation
    """
    w = weight_bytes(spec, weight_format)
    kv = kv_cache_bytes(spec, context, kv_dtype, batch)
    act = activation_bytes(spec, prefill_chunk or context, batch, attention=attention)
    frag = fragmentation * (kv + act)
    total = w + kv + act + frag + runtime_overhead_gib * GiB
    return Estimate(weights_gib=w / GiB, kv_cache_gib=kv / GiB, activations_gib=(act + frag) / GiB,
                    overhead_gib=runtime_overhead_gib, total_gib=total / GiB, budget_gib=budget_gib,
                    breakdown={"weight_format": weight_format, "kv_dtype": kv_dtype, "context": context,
                               "batch": batch, "kv_bytes_per_token": kv_cache_bytes(spec, 1, kv_dtype)
                               if not spec.sliding_layers else None})


def max_context(spec: ModelSpec, budget_gib: float, **kwargs) -> int:
    """Largest context (multiple of 256) whose estimate fits in budget_gib; 0 if even 256 does not fit."""
    lo, hi = 0, 256
    while estimate(spec, context=hi, budget_gib=budget_gib, **kwargs).fits and hi < 2**24:
        lo, hi = hi, hi * 2
    while hi - lo > 256:
        mid = (lo + hi) // 2 // 256 * 256
        if estimate(spec, context=mid, budget_gib=budget_gib, **kwargs).fits:
            lo = mid
        else:
            hi = mid
    return lo


def decode_tok_s_upper_bound(spec: ModelSpec, weight_format: str, context: int, bandwidth_gbs: float,
                             kv_dtype: str = "fp16", batch: int = 1) -> float:
    """Memory-bandwidth roofline for single-stream decode: every generated token must read all active
    weights once plus the whole KV cache. Real engines reach roughly 50-85% of this bound (Module 13)."""
    active_fraction = (spec.active_params or spec.params) / spec.params
    bytes_per_step = weight_bytes(spec, weight_format) * active_fraction + kv_cache_bytes(spec, context, kv_dtype, batch)
    return batch * bandwidth_gbs * 1e9 / bytes_per_step


def from_hf_config(config: dict | str | Path, name: str = "model", params: float | None = None) -> ModelSpec:
    """Build a ModelSpec from a Hugging Face config.json (dict or path).

    Handles: GQA/MQA (num_key_value_heads), explicit head_dim, tied embeddings, nested text_config
    (multimodal models), sliding-window layers (layer_types / sliding_window), MLA (kv_lora_rank), simple MoE.
    If `params` is not given it is computed from the config -- exact for Llama/Qwen/Mistral-style dense models,
    approximate for MoE and exotic architectures. Prefer the exact count from the model card when available.
    """
    if not isinstance(config, dict):
        config = json.loads(Path(config).read_text(encoding="utf-8"))
    c = config.get("text_config", config)
    h, L = c["hidden_size"], c["num_hidden_layers"]
    H = c["num_attention_heads"]
    Hkv = c.get("num_key_value_heads") or H
    d = c.get("head_dim") or h // H
    V = c["vocab_size"]
    inter = c.get("intermediate_size", 4 * h)
    tied = bool(c.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))

    kv_override = None
    if c.get("kv_lora_rank"):  # DeepSeek-style Multi-head Latent Attention caches one compressed latent + rope key
        kv_override = c["kv_lora_rank"] + c.get("qk_rope_head_dim", 0)

    layer_types = c.get("layer_types") or []
    sliding_layers = sum(t == "sliding_attention" for t in layer_types)
    window = c.get("sliding_window")
    if window and not layer_types and c.get("use_sliding_window", True) and c.get("model_type") == "mistral":
        sliding_layers = L
    if not window:
        sliding_layers = 0

    n_exp = c.get("num_local_experts") or c.get("num_experts") or c.get("n_routed_experts")
    attn = h * H * d + 2 * h * Hkv * d + H * d * h
    if n_exp:
        moe_i = c.get("moe_intermediate_size") or inter
        shared = c.get("n_shared_experts") or 0
        k = c.get("num_experts_per_tok", 2)
        mlp_total = 3 * h * moe_i * (n_exp + shared) + h * n_exp
        mlp_active = 3 * h * moe_i * (k + shared)
    else:
        mlp_total = mlp_active = 3 * h * inter
    emb = V * h * (1 if tied else 2)
    computed = L * (attn + mlp_total + 2 * h) + emb + h
    active = L * (attn + mlp_active + 2 * h) + emb + h if n_exp else None
    return ModelSpec(name=name, params=params or computed, layers=L, hidden=h, heads=H, kv_heads=Hkv,
                     head_dim=d, vocab=V, intermediate=inter, tied_embeddings=tied, active_params=active,
                     kv_dim_override=kv_override, sliding_window=window if sliding_layers else None,
                     sliding_layers=sliding_layers)


# Reference architectures (values from each model's config.json on the Hugging Face Hub).
EXAMPLES = {s.name: s for s in [
    ModelSpec("Qwen2.5-0.5B", 494_032_768, 24, 896, 14, 2, 64, 151936, 4864, tied_embeddings=True),
    ModelSpec("Llama-2-7B (MHA)", 6.74e9, 32, 4096, 32, 32, 128, 32000, 11008),
    ModelSpec("Mistral-7B-v0.1", 7.24e9, 32, 4096, 32, 8, 128, 32000, 14336),
    ModelSpec("Qwen2.5-7B", 7.62e9, 28, 3584, 28, 4, 128, 152064, 18944),
    ModelSpec("Llama-3.1-8B", 8.03e9, 32, 4096, 32, 8, 128, 128256, 14336),
    ModelSpec("Qwen2.5-14B", 14.77e9, 48, 5120, 40, 8, 128, 152064, 13824),
    ModelSpec("Qwen2.5-32B", 32.76e9, 64, 5120, 40, 8, 128, 152064, 27648),
    ModelSpec("Llama-3.1-70B", 70.55e9, 80, 8192, 64, 8, 128, 128256, 28672),
    ModelSpec("Llama-3.1-405B", 405.85e9, 126, 16384, 128, 8, 128, 128256, 53248),
    ModelSpec("DeepSeek-V3 (MoE+MLA)", 671e9, 61, 7168, 128, 128, 128, 129280, 18432,
              active_params=37e9, kv_dim_override=512 + 64),
]}

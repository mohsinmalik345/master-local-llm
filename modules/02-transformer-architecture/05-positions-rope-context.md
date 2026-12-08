# Lesson 2.5 — Positions, RoPE & context windows

> **Track notes:** `rope.py` is CPU-only (any track). `prefill_vs_decode.py` loads the model (NVIDIA GPU via the
> lab lock; CPU works with shorter `--prompt-lengths`). **Prerequisites:** Lessons 2.2–2.3. **Effort:** 2–2.5 hours.

## 1. Learning objectives

1. Explain why attention needs positional information and compare absolute (sinusoidal, learned), ALiBi and RoPE.
2. Derive RoPE's rotation math, its frequencies and its relative-position property; implement it and match
   Hugging Face.
3. Explain context windows and the extension methods (position interpolation, NTK-aware, YaRN) at overview level.
4. Distinguish **prefill** and **decode**, and read real measurements of both.

## 2. Conceptual explanation

Attention is **permutation-invariant**: shuffle the keys and the weighted sum is unchanged. Without positional
information "dog bites man" = "man bites dog". Options:

| Method | How | Used by | Identify |
|---|---|---|---|
| Sinusoidal absolute | add fixed sin/cos vectors to embeddings | original transformer | no weights, added at input |
| Learned absolute | add a learned `[max_len, D]` table | GPT-2 (`wpe`, 1,024), BERT (512) | `position_embeddings` tensor; hard length limit |
| ALiBi | add `−m_h·(i−j)` bias to attention scores per head | BLOOM, MPT | `alibi` in config; no weights |
| **RoPE** | **rotate q and k** by position-dependent angles | Llama, Qwen, Mistral, Gemma, DeepSeek | `rope_theta`, no position weights |

**RoPE** (Su et al., 2021) splits each q/k head vector into d/2 two-dimensional pairs and rotates pair i by angle
`m·ωᵢ` at position m. Because rotations compose, `⟨R_m q, R_n k⟩` depends only on `m − n`: attention sees *relative*
positions, with nothing added to the residual stream and no weights.

A **context window** is the maximum number of tokens the model was trained (or extended) to attend over:
Qwen2.5-0.5B's `max_position_embeddings` is 32,768. Beyond it, rotation angles reach values never seen in training
and quality collapses unless an extension method rescales them.

## 3. Internal mechanics

Hugging Face/Qwen pair coordinate i with i + d/2 ("rotate_half") rather than adjacent coordinates — a fixed
permutation of the paper's layout, equivalent once weights are trained in that layout:

```python
inv_freq = 1 / theta ** (arange(0, d, 2) / d)                 # [d/2]
ang = positions[:, None] * inv_freq[None]                     # [T, d/2]
cos, sin = cat([ang, ang]).cos(), cat([ang, ang]).sin()       # [T, d]
q = q * cos + rotate_half(q) * sin                            # rotate_half(x) = cat(-x[d/2:], x[:d/2])
```

RoPE is applied to q and k **after** the projections and **before** the KV cache stores k (Lesson 2.2's diagram).
In transformers 5 the config lives in `config.rope_parameters` (`rope_type`, `rope_theta`, `factor`, …); the model
cards of Qwen2.5-7B and larger enable YaRN for 128 K (the 0.5B card lists 32,768 tokens and no YaRN) by adding a `rope_scaling` entry with `type: yarn, factor: 4.0,
original_max_position_embeddings: 32768`.

## 4. Mathematics

Pair i of a vector at position m: `ωᵢ = θ^(−2i/d)`, i = 0 … d/2−1, and

```
[x'₂ᵢ, x'₂ᵢ₊₁] = [[cos mωᵢ, −sin mωᵢ], [sin mωᵢ, cos mωᵢ]] · [x₂ᵢ, x₂ᵢ₊₁]
```

Relative property: `(R_m q)ᵀ(R_n k) = qᵀ R_mᵀ R_n k = qᵀ R_{n−m} k`. Rotation preserves norms.

**Wavelength** of pair i = `2π/ωᵢ` tokens. With θ = 10⁶ and d = 64 (Qwen): pair 0 turns every 6.3 tokens (fine,
local position), pair 31 every ~4.1 M tokens (coarse, long-range). θ = 10,000 (Llama-2) gives a longest wavelength of
47 K tokens; raising θ is the simplest way to support longer contexts.

**Extension to s× the trained length (s = 4: 32 K → 128 K):**
- **Position interpolation (PI)**: `ω'ᵢ = ωᵢ / s` for all pairs — positions squeezed into the trained range; blurs
  local resolution; needs fine-tuning.
- **NTK-aware**: raise the base, `θ' = θ·s^(d/(d−2))` — high-frequency pairs nearly unchanged, low-frequency pairs
  scaled by ~1/s.
- **YaRN** (Peng et al., 2023): high-frequency pairs untouched, low-frequency pairs interpolated by 1/s, a ramp in
  between, plus an attention temperature factor (`0.1·ln s + 1` = 1.1386 for s = 4).

**Prefill vs decode.** Prefill processes the P-token prompt in one pass (compute-bound: ~2N·P FLOPs plus
`4·H·d·P²·L` for attention); decode produces one token per pass (bandwidth-bound: reads all weights + the KV cache).
TTFT ≈ prefill time; inter-token latency ≈ decode step time.

## 5. Practical implementation

```bash
cd modules/02-transformer-architecture/code && python rope.py
```

Output on the reference machine:

```
1. rope_half vs transformers apply_rotary_pos_emb: max |diff| = 0.0e+00
2. |q| before 7.479818, after rotation 7.479818
3. score(m=5, n=2) = -0.493097   score(m=1005, n=1002) = -0.493097   score(m=105, n=2) = -8.441300
4. rope_pairs and rope_half agree up to a permutation: max |diff| = 0.0e+00

5. head_dim 64, theta 1e+06: wavelength (tokens per full turn) of selected pairs
   pair  0: omega = 1.000e+00 rad/token, wavelength =            6.3 tokens
   pair  8: omega = 3.162e-02 rad/token, wavelength =          198.7 tokens
   pair 16: omega = 1.000e-03 rad/token, wavelength =        6,283.2 tokens
   pair 24: omega = 3.162e-05 rad/token, wavelength =      198,691.8 tokens
   pair 31: omega = 1.540e-06 rad/token, wavelength =    4,080,185.1 tokens
   theta    10,000: longest wavelength         47,117 tokens
   theta 1,000,000: longest wavelength      4,080,185 tokens

6. extending 32768 -> 131072 tokens (s = 4): new omega / old omega per pair
   pair   PI (linear)   NTK-aware   YaRN (transformers)
   (our PI vs transformers 'linear': max |diff| = 3.4e-09; YaRN attention_factor = 1.1386)
      0         0.250       1.000        1.000
      8         0.250       0.699        1.000
     16         0.250       0.489        0.583
     24         0.250       0.342        0.250
     31         0.250       0.250        0.250
```

(Some rows abridged.) Check 3 is the relative property: positions (5, 2) and (1005, 1002) give identical scores.
Table 6 shows the three strategies' different treatment of high- vs low-frequency pairs.

**Prefill vs decode on the real model** (`prefill_vs_decode.py`, default `--attn sdpa`; output on the reference
machine, bf16):

```
 prompt  TTFT ms prefill tok/s decode tok/s  ms/token KV cache MiB  peak GiB
     32     49.6           646         22.0     45.50          1.1      0.94
    256     45.4         5,636         23.1     43.29          3.8      0.95
   1024    203.5         5,032         24.3     41.20         12.8      1.10
   4096   2466.1         1,661         24.1     41.53         48.8      3.10
   8192  83669.3            98         16.1     62.21         96.8      9.33
```

- Decode speed is flat (~22–24 tok/s) from 32 to 4,096 tokens: weights dominate bytes read; the KV cache is tiny.
- TTFT grows with prompt length, but **4,096 → 8,192 explodes to 84 s and 9.3 GiB peak on a 6 GiB GPU**. Diagnosis
  (verified on this machine): transformers' `sdpa` path passes `enable_gqa=True` when there is no padding mask;
  the PyTorch 2.8 Windows wheel has no FlashAttention kernel, and the memory-efficient kernel rejects `enable_gqa`, so
  SDPA falls back to the **math** backend, which materialises the n² score matrix (2.1 GiB extra at 4,096 tokens).
  At 8,192 it overflows VRAM into shared system memory (Lesson 2.2). Repeating K/V heads explicitly lets the
  memory-efficient kernel run (measured standalone: 0.007 GiB extra instead of 2.09 GiB at 4,096 tokens).
- The script's `--attn sdpa_repeat_kv` option registers such an attention function with transformers'
  `AttentionInterface`. **Not yet run on the reference machine** — run it and compare the 8,192 row.

## 6. Performance implications

- RoPE costs ~3 element-wise ops per q/k element per layer: negligible FLOPs, but a separate kernel unless fused.
- Context length drives KV memory linearly (12 KiB/token here), attention compute quadratically in prefill and
  linearly per decode step.
- Extended contexts (YaRN etc.) can lower short-context quality slightly; static YaRN in some runtimes applies the
  scaling regardless of prompt length — enable it only when you need long contexts.
- Check which attention backend actually runs: a silent fallback cost 40× here.

## 7. Experiments

1. Run `prefill_vs_decode.py --attn sdpa_repeat_kv` and `--attn eager`; compare TTFT and peak at 4,096/8,192.
2. Set `rope_theta` to 10,000 in a copy of the config and measure perplexity on a 4 K text vs the original.
3. Prompt the model with 40 K tokens with and without YaRN config and inspect output quality.

## 8. Common mistakes

- Mixing adjacent-pair and rotate-half layouts when porting weights.
- Applying RoPE after caching k, or using wrong position ids with a cache (new tokens must continue from S).
- Exceeding `max_position_embeddings` without an extension method.
- Assuming `sdpa` means FlashAttention.

## 9. Best practices

- Read `rope_theta`, `rope_scaling`/`rope_parameters` and `max_position_embeddings` before setting a context length.
- Measure TTFT across prompt lengths, with peak memory, before deploying long-context features.

## 10. Knowledge checks

1. Prove RoPE scores depend only on m − n.
2. Wavelength of pair 16 for θ = 10⁶, d = 64?
3. Why does decode speed barely change between 32 and 4,096 tokens for Qwen 0.5B?

<details>
<summary>Answers</summary>

1. Rotation matrices satisfy `R_mᵀ R_n = R_{n−m}`, so `(R_m q)ᵀ(R_n k) = qᵀ R_{n−m} k`.
2. ω₁₆ = 10⁶^(−32/64) = 10⁻³ → 2π/10⁻³ ≈ 6,283 tokens.
3. Each step reads ~0.99 GB of weights but only 0.4–48 MiB of KV cache; the cache is <5 % of bytes.
</details>

## References

- Su et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding.* https://arxiv.org/abs/2104.09864
- Press, Smith, Lewis (2021). *Train Short, Test Long* (ALiBi). https://arxiv.org/abs/2108.12409
- Chen et al. (2023). *Extending Context Window via Positional Interpolation.* https://arxiv.org/abs/2306.15595
- Peng et al. (2023). *YaRN.* https://arxiv.org/abs/2309.00071
- Qwen2.5-7B-Instruct model card (YaRN config). https://huggingface.co/Qwen/Qwen2.5-7B-Instruct

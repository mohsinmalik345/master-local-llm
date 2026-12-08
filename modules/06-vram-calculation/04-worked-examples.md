# Lesson 6.4 — Worked examples 0.5B → 671B

> **Track notes:** Everything here is arithmetic: `vram_tables.py` and Project 3's `vram_calc.py` run on any machine
> without a GPU. The only measured rows (Qwen2.5-0.5B) come from Lesson 6.3 on the reference laptop.
> **Prerequisites:** Lessons 6.1–6.3. **Effort:** 1.5 hours (longer if you do every exercise by hand first).

## 1. Learning objectives

1. Estimate the inference memory of any dense, MoE or MLA model from 7B to 671B parameters, at BF16, Q8_0, Q4_K_M
   and NF4, at 4K, 32K and 128K tokens — and say which GPU class it needs.
2. Recognise the three regimes — *overhead-dominated*, *weight-dominated*, *KV-dominated* — and which lever
   (quantize weights, quantize KV, shorten context, fewer users, more GPUs) helps in each.
3. Read and sanity-check a generated memory table instead of trusting it.
4. Answer Checkpoint 2's first question without running anything.

> **These are estimates.** Weight and KV columns are exact arithmetic for the stated format (to the accuracy of the
> format's bits-per-weight; K-quant mixes are Llama-class averages). The activation and overhead columns are the
> heuristics of `llmlab.vram`, calibrated on one machine in Lesson 6.3. Real deployments differ by engine, kernel,
> driver, and by the extra buffers of multi-GPU setups. Keep ≥ 10% headroom.

## 2. Conceptual explanation

### 2.1 Three regimes

```
          overhead-dominated        weight-dominated               KV-dominated
          (≤ 1B, short context)     (7B–405B, ≤ 8K context)        (any size, long context × many users)
 ┌─────────────────────────┐ ┌───────────────────────────────┐ ┌───────────────────────────────┐
 │ ctx+runtime ████████     │ │ weights ███████████████████   │ │ weights █████                  │
 │ weights     ██████       │ │ KV      █                     │ │ KV      ████████████████████   │
 │ compute buf ████         │ │ rest    █                     │ │ rest    ██                     │
 └─────────────────────────┘ └───────────────────────────────┘ └───────────────────────────────┘
 lever: none worth it        lever: quantize weights           lever: quantize KV, fewer tokens,
 (it already fits)           (BF16 → Q8 → Q4)                  GQA/MLA models, paged/prefix caching
```

Qwen2.5-0.5B on the reference laptop sits in the first regime: 0.92 GiB of weights next to ~1 GiB of CUDA context
and 0.3 GiB of llama.cpp compute buffer. Llama-3.1-70B at 4K is in the second: 40 GiB of Q4_K_M weights, 1.25 GiB of
KV. Llama-3.1-8B at 128K is in the third: 16 GiB of FP16 KV next to 4.5 GiB of weights.

### 2.2 The models

| Model | Params | Layers | Query / KV heads × dim | KV per token (FP16) | Notes |
|---|---|---|---|---|---|
| Qwen2.5-7B | 7.62 B | 28 | 28 / 4 × 128 | 56 KiB | GQA-7, small cache for its size |
| Llama-3.1-8B | 8.03 B | 32 | 32 / 8 × 128 | 128 KiB | 128K-token vocab (big embeddings) |
| Qwen2.5-14B | 14.77 B | 48 | 40 / 8 × 128 | 192 KiB | |
| Qwen2.5-32B | 32.76 B | 64 | 40 / 8 × 128 | 256 KiB | |
| Llama-3.1-70B | 70.55 B | 80 | 64 / 8 × 128 | 320 KiB | |
| Llama-3.1-405B | 405.85 B | 126 | 128 / 8 × 128 | 504 KiB | |
| DeepSeek-V3 | 671 B (37 B active) | 61 | 128 heads, MLA latent 512 + 64 | 68.6 KiB | MoE + MLA; native FP8 weights |

All values from each model's `config.json` (stored in `llmlab.vram.EXAMPLES`).

## 3. Internal mechanics

### 3.1 How the tables are produced

`code/vram_tables.py` loops over models × formats × contexts and calls `llmlab.vram.estimate()` with:

- `kv_dtype="fp16"` (change with `--kv-dtype q8_0`),
- `prefill_chunk=512` — the prompt is processed 512 tokens at a time, as llama.cpp (`-ub 512`) and vLLM (chunked
  prefill) do. Plain Transformers processes the whole prompt at once; then the activation column grows with
  context (use `--prefill-chunk` equal to the context to see it),
- `runtime_overhead=0.6 GiB` — the default. Lesson 6.3 measured ≈0.9–1.0 GiB for a PyTorch process on the reference
  Windows laptop; use your own calibrated value with `--overhead`,
- `fragmentation=5%` of the dynamic memory (KV + activations),
- `batch=1`: one sequence. Multiply the KV column by the number of concurrent sequences (or use P3 with
  `--concurrent`).

"Smallest fit" picks the first of 8 / 12 / 16 / 24 / 48 / 80 GiB, 2×80, 4×80, 8×80 GiB whose capacity is ≥ the
total. Multi-GPU rows assume a perfect split with no per-GPU overhead — real tensor parallelism replicates the
runtime overhead and some buffers on every GPU (Module 14).

### 3.2 What changes per format

| Format | bits/weight used | Embeddings quantized? | Typical engine |
|---|---|---|---|
| bf16 | 16 | — | Transformers, vLLM |
| q8_0 | 8.5 | yes | llama.cpp / Ollama |
| q4_k_m | ≈4.85 (Llama-class average) | yes (mixed Q4_K/Q6_K) | llama.cpp / Ollama |
| nf4 | ≈4.127 (double-quant) | **no** — embedding + lm_head stay BF16 | Transformers + bitsandbytes |

This is why NF4 is *larger* than Q4_K_M for Llama-3.1-8B (5.3 vs 4.5 GiB: its 1.05 B embedding/lm_head parameters
stay in BF16) but *smaller* for the 32B–671B models, where embeddings are a tiny fraction and 4.127 < 4.85 bits.

## 4. Mathematics

### 4.1 Checkpoint 2, by hand: Llama-3.1-8B, Q4_K_M, 16K context, 8 GiB GPU

```
weights   = 8.03e9 × 4.85 / 8                         = 4.868e9 B  = 4.53 GiB
KV (FP16) = 2 × 32 × 16,384 × 8 × 128 × 2              = 2.147e9 B  = 2.00 GiB
activations, 512-token chunk:
            512 × (4·4096 + 3·14336) × 2 B + 128,256 × 4 B ≈ 61.3 MB  ≈ 0.06 GiB
fragmentation 5% × (2.00 + 0.06)                                    ≈ 0.10 GiB
runtime   (default)                                                 = 0.60 GiB
total                                                               ≈ 7.29 GiB
```

**Verdict: it fits 8 GiB, with ~0.7 GiB headroom — too tight for comfort.** If your calibrated runtime overhead is
1.0 GiB (as on the reference Windows laptop under PyTorch) the headroom shrinks to 0.3 GiB; a desktop compositor using
0.5 GiB of the same GPU then makes it fail. Options: q8_0 KV (KV 1.06 GiB → total ≈ 6.3 GiB) or 12K context.
`python projects/p3-vram-calculator/vram_calc.py estimate --example "Llama-3.1-8B" --weights q4_k_m --context 16384 --budget 8`
prints the same arithmetic.

### 4.2 Why 671B needs less KV than 8B

```
DeepSeek-V3 (MLA):  61 × (512 + 64) × 2 B        = 70,272 B/token  → 128K tokens = 8.58 GiB
Llama-3.1-8B (GQA): 2 × 32 × 8 × 128 × 2 B       = 131,072 B/token → 128K tokens = 16.0 GiB
Llama-3.1-405B:     2 × 126 × 8 × 128 × 2 B      = 516,096 B/token → 128K tokens = 63.0 GiB
```

### 4.3 MoE: memory for 671 B, bandwidth for 37 B

DeepSeek-V3 in Q4_K_M needs ≈379 GiB for weights — all 256 routed experts per layer must be resident — but each
decoded token reads only ≈37 B × 4.85 / 8 ≈ 22 GB of them. On 8 × H100 (8 × 3.35 TB/s) that is a roofline of
hundreds of tokens/s per sequence; on a CPU with 400 GB/s of DDR5 it is still ≈18 tok/s. That asymmetry is why
large MoE models are popular for CPU+GPU hybrid inference (expert offloading).

## 5. Practical implementation

```bash
python modules/06-vram-calculation/code/vram_tables.py
```

Output on the reference machine (generated, not edited):

#### KV cache per token and at 128K context (one sequence)

| Model | layers | kv_heads x head_dim | KV/token fp16 | 128K ctx fp16 | 128K ctx q8_0 | 128K ctx q4_0 |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | 28 | 4 x 128 | 56 KiB | 7.0 GiB | 3.7 GiB | 2.0 GiB |
| Llama-3.1-8B | 32 | 8 x 128 | 128 KiB | 16.0 GiB | 8.5 GiB | 4.5 GiB |
| Qwen2.5-14B | 48 | 8 x 128 | 192 KiB | 24.0 GiB | 12.8 GiB | 6.8 GiB |
| Qwen2.5-32B | 64 | 8 x 128 | 256 KiB | 32.0 GiB | 17.0 GiB | 9.0 GiB |
| Llama-3.1-70B | 80 | 8 x 128 | 320 KiB | 40.0 GiB | 21.2 GiB | 11.2 GiB |
| Llama-3.1-405B | 126 | 8 x 128 | 504 KiB | 63.0 GiB | 33.5 GiB | 17.7 GiB |
| DeepSeek-V3 (MoE+MLA) | 61 | latent 576 | 69 KiB | 8.6 GiB | 4.6 GiB | 2.4 GiB |

**Qwen2.5-7B** (7.6B params, KV fp16, prefill chunk 512, runtime overhead 0.6 GiB)

| Weights | Context | Weights GiB | KV GiB | Act.+frag GiB | Overhead GiB | **Total GiB** | Smallest fit |
|---|---|---|---|---|---|---|---|
| bf16 | 4K | 14.2 | 0.22 | 0.08 | 0.6 | **15.1** | 16 GiB |
| bf16 | 32K | 14.2 | 1.75 | 0.16 | 0.6 | **16.7** | 24 GiB |
| bf16 | 128K | 14.2 | 7.00 | 0.42 | 0.6 | **22.2** | 24 GiB |
| q8_0 | 4K | 7.5 | 0.22 | 0.08 | 0.6 | **8.4** | 12 GiB |
| q8_0 | 32K | 7.5 | 1.75 | 0.16 | 0.6 | **10.0** | 12 GiB |
| q8_0 | 128K | 7.5 | 7.00 | 0.42 | 0.6 | **15.6** | 16 GiB |
| q4_k_m | 4K | 4.3 | 0.22 | 0.08 | 0.6 | **5.2** | 8 GiB |
| q4_k_m | 32K | 4.3 | 1.75 | 0.16 | 0.6 | **6.8** | 8 GiB |
| q4_k_m | 128K | 4.3 | 7.00 | 0.42 | 0.6 | **12.3** | 16 GiB |
| nf4 | 4K | 5.2 | 0.22 | 0.08 | 0.6 | **6.1** | 8 GiB |
| nf4 | 32K | 5.2 | 1.75 | 0.16 | 0.6 | **7.7** | 8 GiB |
| nf4 | 128K | 5.2 | 7.00 | 0.42 | 0.6 | **13.2** | 16 GiB |

**Llama-3.1-8B** (8.0B params, KV fp16, prefill chunk 512, runtime overhead 0.6 GiB)

| Weights | Context | Weights GiB | KV GiB | Act.+frag GiB | Overhead GiB | **Total GiB** | Smallest fit |
|---|---|---|---|---|---|---|---|
| bf16 | 4K | 15.0 | 0.50 | 0.08 | 0.6 | **16.1** | 24 GiB |
| bf16 | 32K | 15.0 | 4.00 | 0.26 | 0.6 | **19.8** | 24 GiB |
| bf16 | 128K | 15.0 | 16.00 | 0.86 | 0.6 | **32.4** | 48 GiB |
| q8_0 | 4K | 7.9 | 0.50 | 0.08 | 0.6 | **9.1** | 12 GiB |
| q8_0 | 32K | 7.9 | 4.00 | 0.26 | 0.6 | **12.8** | 16 GiB |
| q8_0 | 128K | 7.9 | 16.00 | 0.86 | 0.6 | **25.4** | 48 GiB |
| q4_k_m | 4K | 4.5 | 0.50 | 0.08 | 0.6 | **5.7** | 8 GiB |
| q4_k_m | 32K | 4.5 | 4.00 | 0.26 | 0.6 | **9.4** | 12 GiB |
| q4_k_m | 128K | 4.5 | 16.00 | 0.86 | 0.6 | **22.0** | 24 GiB |
| nf4 | 4K | 5.3 | 0.50 | 0.08 | 0.6 | **6.5** | 8 GiB |
| nf4 | 32K | 5.3 | 4.00 | 0.26 | 0.6 | **10.2** | 12 GiB |
| nf4 | 128K | 5.3 | 16.00 | 0.86 | 0.6 | **22.8** | 24 GiB |

**Qwen2.5-14B** (14.8B params, KV fp16, prefill chunk 512, runtime overhead 0.6 GiB)

| Weights | Context | Weights GiB | KV GiB | Act.+frag GiB | Overhead GiB | **Total GiB** | Smallest fit |
|---|---|---|---|---|---|---|---|
| bf16 | 4K | 27.5 | 0.75 | 0.10 | 0.6 | **29.0** | 48 GiB |
| bf16 | 32K | 27.5 | 6.00 | 0.36 | 0.6 | **34.5** | 48 GiB |
| bf16 | 128K | 27.5 | 24.00 | 1.26 | 0.6 | **53.4** | 80 GiB |
| q8_0 | 4K | 14.6 | 0.75 | 0.10 | 0.6 | **16.1** | 24 GiB |
| q8_0 | 32K | 14.6 | 6.00 | 0.36 | 0.6 | **21.6** | 24 GiB |
| q8_0 | 128K | 14.6 | 24.00 | 1.26 | 0.6 | **40.5** | 48 GiB |
| q4_k_m | 4K | 8.3 | 0.75 | 0.10 | 0.6 | **9.8** | 12 GiB |
| q4_k_m | 32K | 8.3 | 6.00 | 0.36 | 0.6 | **15.3** | 16 GiB |
| q4_k_m | 128K | 8.3 | 24.00 | 1.26 | 0.6 | **34.2** | 48 GiB |
| nf4 | 4K | 9.2 | 0.75 | 0.10 | 0.6 | **10.7** | 12 GiB |
| nf4 | 32K | 9.2 | 6.00 | 0.36 | 0.6 | **16.2** | 24 GiB |
| nf4 | 128K | 9.2 | 24.00 | 1.26 | 0.6 | **35.1** | 48 GiB |

**Qwen2.5-32B** (32.8B params, KV fp16, prefill chunk 512, runtime overhead 0.6 GiB)

| Weights | Context | Weights GiB | KV GiB | Act.+frag GiB | Overhead GiB | **Total GiB** | Smallest fit |
|---|---|---|---|---|---|---|---|
| bf16 | 4K | 61.0 | 1.00 | 0.15 | 0.6 | **62.8** | 80 GiB |
| bf16 | 32K | 61.0 | 8.00 | 0.50 | 0.6 | **70.1** | 80 GiB |
| bf16 | 128K | 61.0 | 32.00 | 1.70 | 0.6 | **95.3** | 2x80 GiB |
| q8_0 | 4K | 32.4 | 1.00 | 0.15 | 0.6 | **34.2** | 48 GiB |
| q8_0 | 32K | 32.4 | 8.00 | 0.50 | 0.6 | **41.5** | 48 GiB |
| q8_0 | 128K | 32.4 | 32.00 | 1.70 | 0.6 | **66.7** | 80 GiB |
| q4_k_m | 4K | 18.5 | 1.00 | 0.15 | 0.6 | **20.3** | 24 GiB |
| q4_k_m | 32K | 18.5 | 8.00 | 0.50 | 0.6 | **27.6** | 48 GiB |
| q4_k_m | 128K | 18.5 | 32.00 | 1.70 | 0.6 | **52.8** | 80 GiB |
| nf4 | 4K | 17.9 | 1.00 | 0.15 | 0.6 | **19.6** | 24 GiB |
| nf4 | 32K | 17.9 | 8.00 | 0.50 | 0.6 | **27.0** | 48 GiB |
| nf4 | 128K | 17.9 | 32.00 | 1.70 | 0.6 | **52.2** | 80 GiB |

**Llama-3.1-70B** (70.5B params, KV fp16, prefill chunk 512, runtime overhead 0.6 GiB)

| Weights | Context | Weights GiB | KV GiB | Act.+frag GiB | Overhead GiB | **Total GiB** | Smallest fit |
|---|---|---|---|---|---|---|---|
| bf16 | 4K | 131.4 | 1.25 | 0.18 | 0.6 | **133.4** | 2x80 GiB |
| bf16 | 32K | 131.4 | 10.00 | 0.62 | 0.6 | **142.6** | 2x80 GiB |
| bf16 | 128K | 131.4 | 40.00 | 2.12 | 0.6 | **174.1** | 4x80 GiB |
| q8_0 | 4K | 69.8 | 1.25 | 0.18 | 0.6 | **71.8** | 80 GiB |
| q8_0 | 32K | 69.8 | 10.00 | 0.62 | 0.6 | **81.0** | 2x80 GiB |
| q8_0 | 128K | 69.8 | 40.00 | 2.12 | 0.6 | **112.5** | 2x80 GiB |
| q4_k_m | 4K | 39.8 | 1.25 | 0.18 | 0.6 | **41.9** | 48 GiB |
| q4_k_m | 32K | 39.8 | 10.00 | 0.62 | 0.6 | **51.1** | 80 GiB |
| q4_k_m | 128K | 39.8 | 40.00 | 2.12 | 0.6 | **82.6** | 2x80 GiB |
| nf4 | 4K | 36.8 | 1.25 | 0.18 | 0.6 | **38.8** | 48 GiB |
| nf4 | 32K | 36.8 | 10.00 | 0.62 | 0.6 | **48.0** | 80 GiB |
| nf4 | 128K | 36.8 | 40.00 | 2.12 | 0.6 | **79.5** | 80 GiB |

**Llama-3.1-405B** (405.9B params, KV fp16, prefill chunk 512, runtime overhead 0.6 GiB)

| Weights | Context | Weights GiB | KV GiB | Act.+frag GiB | Overhead GiB | **Total GiB** | Smallest fit |
|---|---|---|---|---|---|---|---|
| bf16 | 4K | 756.0 | 1.97 | 0.32 | 0.6 | **758.8** | > 8x80 GiB |
| bf16 | 32K | 756.0 | 15.75 | 1.01 | 0.6 | **773.3** | > 8x80 GiB |
| bf16 | 128K | 756.0 | 63.00 | 3.38 | 0.6 | **822.9** | > 8x80 GiB |
| q8_0 | 4K | 401.6 | 1.97 | 0.32 | 0.6 | **404.5** | 8x80 GiB |
| q8_0 | 32K | 401.6 | 15.75 | 1.01 | 0.6 | **419.0** | 8x80 GiB |
| q8_0 | 128K | 401.6 | 63.00 | 3.38 | 0.6 | **468.6** | 8x80 GiB |
| q4_k_m | 4K | 229.1 | 1.97 | 0.32 | 0.6 | **232.0** | 4x80 GiB |
| q4_k_m | 32K | 229.1 | 15.75 | 1.01 | 0.6 | **246.5** | 4x80 GiB |
| q4_k_m | 128K | 229.1 | 63.00 | 3.38 | 0.6 | **296.1** | 4x80 GiB |
| nf4 | 4K | 200.8 | 1.97 | 0.32 | 0.6 | **203.7** | 4x80 GiB |
| nf4 | 32K | 200.8 | 15.75 | 1.01 | 0.6 | **218.2** | 4x80 GiB |
| nf4 | 128K | 200.8 | 63.00 | 3.38 | 0.6 | **267.8** | 4x80 GiB |

**DeepSeek-V3 (MoE+MLA)** (671.0B params, KV fp16, prefill chunk 512, runtime overhead 0.6 GiB)

| Weights | Context | Weights GiB | KV GiB | Act.+frag GiB | Overhead GiB | **Total GiB** | Smallest fit |
|---|---|---|---|---|---|---|---|
| bf16 | 4K | 1249.8 | 0.27 | 0.10 | 0.6 | **1250.8** | > 8x80 GiB |
| bf16 | 32K | 1249.8 | 2.14 | 0.19 | 0.6 | **1252.8** | > 8x80 GiB |
| bf16 | 128K | 1249.8 | 8.58 | 0.51 | 0.6 | **1259.5** | > 8x80 GiB |
| q8_0 | 4K | 664.0 | 0.27 | 0.10 | 0.6 | **664.9** | > 8x80 GiB |
| q8_0 | 32K | 664.0 | 2.14 | 0.19 | 0.6 | **666.9** | > 8x80 GiB |
| q8_0 | 128K | 664.0 | 8.58 | 0.51 | 0.6 | **673.7** | > 8x80 GiB |
| q4_k_m | 4K | 378.9 | 0.27 | 0.10 | 0.6 | **379.8** | 8x80 GiB |
| q4_k_m | 32K | 378.9 | 2.14 | 0.19 | 0.6 | **381.8** | 8x80 GiB |
| q4_k_m | 128K | 378.9 | 8.58 | 0.51 | 0.6 | **388.5** | 8x80 GiB |
| nf4 | 4K | 324.9 | 0.27 | 0.10 | 0.6 | **325.9** | 8x80 GiB |
| nf4 | 32K | 324.9 | 2.14 | 0.19 | 0.6 | **327.9** | 8x80 GiB |
| nf4 | 128K | 324.9 | 8.58 | 0.51 | 0.6 | **334.6** | 8x80 GiB |

### 5.1 Reading the tables critically

- **Qwen2.5-7B vs Llama-3.1-8B at 128K**: 7 GiB vs 16 GiB of KV — the 7B's 4 KV heads × 28 layers beat the 8B's
  8 × 32. Q4_K_M Qwen2.5-7B with a full 128K context fits a 16 GiB card; Llama-3.1-8B needs 24 GiB.
- **NF4 vs Q4_K_M**: NF4 loses at 7–14B (BF16 embeddings), wins at ≥ 32B.
- **Llama-3.1-70B Q4_K_M at 4K = 41.9 GiB**: fits a 48 GiB card (A6000, L40S) or 2 × 24 GiB with tensor/pipeline
  splitting; at 32K the extra 10 GiB of KV pushes it to 80 GiB-class hardware unless the KV is quantized
  (`--kv-dtype q8_0` → 5.3 GiB).
- **405B**: even Q4_K_M needs ~232 GiB → 4 × 80 GiB at short context, 8 × 80 GiB at 128K.
- **671B**: BF16 (1.22 TiB) does not fit one 8 × 80 GiB node; DeepSeek ships FP8 weights (≈627 GiB with
  `--weights fp8`, Project 3), which just fits 8 × 80 GiB at short context — exactly how it is served on H100 nodes
  in practice — while Q4_K_M (≈380 GiB) needs 8 × 80 GiB (just over 4 × 80) or a large-RAM CPU server.
- **Activation column**: small everywhere *because of the 512-token prefill chunk*. With whole-prompt prefill
  (Transformers, `--prefill-chunk 131072`) the 128K rows gain tens of GiB of activations — the reason long-context
  serving engines all chunk prefill.

### 5.2 Calibrated small-model check

For the one model we can actually run here, Lesson 6.3 compared the same estimator with measurements: weights and KV
matched exactly (FP16 GGUF / BF16 safetensors), the activation heuristic tracked Transformers' measured peak within
~10% once the Windows SDPA fallback was avoided, and the two terms that needed calibration were the runtime overhead
(PyTorch context ≈ 0.9 GiB on this machine, not 0.6) and llama.cpp's compute buffer (≈ `ubatch × vocab × 4 bytes`,
≈300 MiB here, because llama.cpp reserves logits for a whole micro-batch). Apply those corrections when you trust the
tables for real hardware.

## 6. Performance implications

Memory says *whether* it runs; bandwidth says *how fast*. For each fitting configuration,
`vram.decode_tok_s_upper_bound(spec, fmt, context, bandwidth_gbs)` gives the single-stream ceiling:

| Configuration | Bytes read per token | RTX 4090 (1,008 GB/s) | H100 SXM (3,350 GB/s) |
|---|---|---|---|
| Llama-3.1-8B Q4_K_M, 4K ctx | 4.87 GB + 0.54 GB KV | ≤ 186 tok/s | ≤ 620 tok/s |
| Llama-3.1-8B Q4_K_M, 128K ctx | 4.87 GB + 17.2 GB KV | ≤ 46 tok/s | ≤ 152 tok/s |
| Llama-3.1-70B Q4_K_M, 4K ctx | 42.8 GB + 1.3 GB | (does not fit) | ≤ 76 tok/s |

(Upper bounds, computed from the formula; real engines reach roughly 50–85% of them — Module 13.) The 128K row shows
the KV-dominated regime: the cache, not the weights, sets the speed.

## 7. Experiments

1. Re-run `vram_tables.py --kv-dtype q8_0` and `--kv-dtype q4_0`. Which models move to a smaller GPU class at 32K?
2. Run `vram_tables.py --prefill-chunk 131072 --models "Llama-3.1-8B"` and explain the activation column.
3. Pick a model you want to run. Use Project 3 with `--hf <repo>` to produce its table for your GPU, then (if you can)
   load it and compare with `nvidia-smi`. Record the error; feed it back into `--overhead`.
4. Add Mistral-7B-v0.1 (sliding window 4096) to `--models` and explain why its 32K and 128K KV equal its 4K KV.

## 8. Common mistakes

- Reading the "batch 1" KV column as the server's KV: multiply by concurrent sequences.
- Assuming "fits on 2 × 24 GiB" because the total is 41.9 GiB: tensor parallelism replicates overhead and needs
  balanced splits; layer splitting leaves one GPU fuller than the other.
- Comparing NF4 and Q4_K_M by nominal bits (4 vs 4) instead of the embedding rule.
- Forgetting MoE models need all experts in memory.
- Trusting a table without checking one row by hand. Always check one row.

## 9. Best practices

- Check one row by hand (section 4.1) before trusting any calculator, including this one.
- Size for the configured maximum context × maximum concurrent users, then add ≥ 10% headroom.
- Quantize weights first (largest term) until quality suffers, then KV (Lesson 7.3), then reduce context.
- Prefer models with small KV per token for long-context or multi-user serving.
- Keep the calibrated overhead for each machine/engine pair in your notes.

## 10. Knowledge checks

1. Llama-3.1-70B in NF4 at 32K context: weights, KV, total, smallest GPU class? (Use the table, then verify the
   weights by hand.)
2. Why is Qwen2.5-14B Q8_0 at 4K *not* a fit for 16 GiB, and what single change fixes it?
3. Which regime is DeepSeek-V3 Q4_K_M at 128K in, and why?
4. A team wants Llama-3.1-8B for 20 concurrent users at 8K tokens on one 24 GiB GPU. Feasible with FP16 KV? With q8_0?
5. *Exercise:* add an `--users` option to `vram_tables.py` that multiplies the KV and activation terms (hint:
   `estimate(..., batch=users)`), and regenerate the 8B table for 8 users.
6. *Exercise:* add a column with `decode_tok_s_upper_bound` for a bandwidth you pass on the command line.

<details><summary>Answers</summary>

1. Table: weights 36.8 GiB, KV 10.0 GiB, total 48.0 GiB → 80 GiB class (48 GiB is exceeded by a hair). By hand:
   N_emb = 2 × 128,256 × 8,192 = 2.10 B; (70.55 − 2.10) × 4.127/8 + 2.10 × 2 = 35.31 + 4.20 = 39.5 GB = 36.8 GiB.
2. Weights alone are 14.6 GiB; total 16.07 GiB exceeds 16 by 0.07. q8_0 KV (−0.35 GiB) makes it fit — barely, which
   in practice means "use Q6_K or Q5_K_M weights instead".
3. Weight-dominated: 379 GiB of weights vs 8.6 GiB of KV — MLA keeps even 128K tokens small.
4. FP16: 20 × 1 GiB = 20 GiB KV + 4.5 GiB weights + overhead > 24 GiB → no (the P3/7.2 table says 16 users max).
   q8_0: 20 × 0.53 = 10.6 GiB → ≈ 16 GiB total → yes.
5. Pass `batch=a.users` to `vram.estimate` in `model_table`.
6. `vram.decode_tok_s_upper_bound(s, f, c, a.bandwidth, kv_dtype=a.kv_dtype)` per row.
</details>

## References

- Meta, Llama 3.1 model cards (architecture values), https://huggingface.co/meta-llama/Llama-3.1-8B
- Qwen2.5 technical report, https://arxiv.org/abs/2412.15115
- DeepSeek-V3 technical report, https://arxiv.org/abs/2412.19437
- Dettmers et al., *QLoRA* (NF4), https://arxiv.org/abs/2305.14314
- llama.cpp quantization overview, https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md
- `llmlab/vram.py` and `modules/06-vram-calculation/code/vram_tables.py` in this repository.

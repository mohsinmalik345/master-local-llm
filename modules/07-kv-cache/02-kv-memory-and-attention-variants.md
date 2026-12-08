# Lesson 7.2 — KV memory & attention variants

> **Track notes:** `kv_sizes.py` is pure arithmetic (any machine). The measured numbers quoted from Lesson 7.5 come
> from the reference NVIDIA laptop; Apple/CPU readers can reproduce the llama.cpp parts with the Metal/CPU build.
> **Prerequisites:** Lesson 7.1, Lesson 6.1 (the KV formula), M02 Lesson 2.3 (MHA/MQA/GQA).
> **Effort:** 2 hours.

## 1. Learning objectives

1. Compute bytes per token of KV cache for any model and scale it to any context, batch and number of users.
2. Explain why decode slows down as the context grows, and predict by how much from bytes moved per step.
3. Compare MHA, MQA, GQA and MLA by cache size, by bandwidth per decode step and by quality trade-off.
4. Turn a GPU budget into "how many concurrent users at what context" for a given model and KV precision.

## 2. Conceptual explanation

### 2.1 The cache is a per-token tax

Lesson 7.1 showed what the cache stores: for every past token, in every layer, one key vector and one value vector
per KV head. Every new token adds exactly the same number of bytes:

```
bytes per token = 2 × layers × kv_heads × head_dim × bytes_per_element
```

and the total is that tax times the number of tokens held, summed over sequences:

```
KV(t) = bytes_per_token × Σ_sequences tokens_held(sequence)
```

Three consequences an engineer must internalise:

1. **Linear in context.** Doubling the context doubles the cache. There is no economy of scale.
2. **Linear in users.** Each concurrent sequence has its own cache (unless prefixes are shared — Lesson 7.3).
3. **Independent of the prompt's content.** A 4,000-token prompt of whitespace costs the same as a 4,000-token
   novel.

### 2.2 Memory over the life of one request

```
KV bytes
  ▲
  │                                         ┌──── request finishes: freed (or kept for prefix reuse)
  │                                     ●───┘
  │                                 ●
  │                             ●            decode: + bytes_per_token every step (a staircase of tiny steps)
  │                         ●
  │                     ●
  │  ┌──────────────────┘
  │  │ prefill: the whole prompt's K/V written at once
  └──┴────────────────────────────────────────────────────────► time
     t0 (prompt arrives)
```

Engines differ in what they *reserve*: Transformers' `DynamicCache` grows exactly like the figure (plus
`torch.cat` copies); llama.cpp reserves the full `-c` up front; vLLM reserves 16-token blocks on demand from a pool
that was reserved up front (Lesson 7.3).

### 2.3 Batch and concurrency

A **batch** is several sequences processed in one forward pass. Decoding is memory-bound (M03): one step for one
sequence reads all weights (GBs) to do very little arithmetic. A batch of `B` sequences reads the weights **once**
and does `B` times the arithmetic, so aggregate tokens/s rises almost linearly with `B` — until either compute
saturates or **the KV cache runs out of memory**. In serving, the KV cache, not compute, usually decides the maximum
batch. That makes the KV tax the central number of capacity planning (M15).

But each sequence must also read *its own* KV cache every step. At long contexts, KV reads dominate the weight
reads and batching helps less: the weights are shared across the batch, the caches are not.

### 2.4 Why decode slows down as context grows

Every decode step of every sequence reads:

```
bytes_step = weight_bytes (shared by the batch) + Σ_sequences KV_bytes(sequence)
```

With memory bandwidth `BW`, the roofline (best possible) single-sequence speed is

```
tok/s ≤ BW / (weight_bytes + bytes_per_token × context)
```

Qwen2.5-0.5B (BF16 weights 0.92 GiB, 12 KiB/token) on the reference GPU (~134 GB/s measured copy bandwidth):

| Context | Weight bytes | KV bytes | Roofline tok/s |
|---|---|---|---|
| 0 | 0.99 GB | 0 | 135 |
| 8K | 0.99 GB | 0.10 GB | 123 |
| 32K | 0.99 GB | 0.40 GB | 96 |

For a model with a heavy cache the effect is much larger: Llama-2-7B (MHA, 512 KiB/token) at 32K reads 16 GiB of KV
per token, **more than its 12.6 GiB of FP16 weights**. In addition to bytes, attention does `O(context)` arithmetic
per new token, and kernels become less efficient at long contexts; Lesson 7.5 measures the real curve.

### 2.5 The four attention layouts

All four compute attention with many **query** heads; they differ in how many distinct **key/value** heads are
computed and cached.

```
MHA  (multi-head)       Q: ■■■■■■■■   K/V: ■■■■■■■■     every query head has its own K/V head
GQA  (grouped-query)    Q: ■■■■■■■■   K/V: ■ ■ ■ ■ ...  groups of g query heads share one K/V head
                             └┬┘└┬┘        ▲ ▲
MQA  (multi-query)      Q: ■■■■■■■■   K/V: ■            all query heads share one K/V head
MLA  (multi-head latent) Q: ■■■■■■■■  cache: ▬ (one compressed latent c, width r) → K,V reconstructed per head
```

- **MHA** (Vaswani et al., 2017): `kv_heads = heads`. Largest cache, the reference quality.
- **MQA** (Shazeer, 2019): `kv_heads = 1`. Cache shrinks by `heads×` (32× for a 32-head model). Some quality loss
  and training instability at scale; used by PaLM, Falcon-7B, Gemma-2B.
- **GQA** (Ainslie et al., 2023): `kv_heads = heads / g`, typically 8 KV heads (Llama-3, Mistral, Qwen2.5-14B+) or
  even 2–4 (Qwen2.5-0.5B: 2, Qwen2.5-7B: 4). Quality close to MHA, cache `g×` smaller. The default today.
- **MLA** (DeepSeek-V2, 2024): caches a **latent** vector `c_t = W_DKV · h_t` of width `r = kv_lora_rank` (512)
  plus a small decoupled RoPE key (64), shared across heads. At attention time the per-head keys and values are
  `W_UK · c_t` and `W_UV · c_t`; those up-projections can be *absorbed* into the query and output projections, so
  attention can run directly on the latents. The cache is 576 elements/token/layer, comparable to GQA with ~2 KV
  heads, while the model has 128 full-width heads. Reported quality: equal or better than MHA in the paper's
  ablations.

## 3. Internal mechanics

### 3.1 What exactly is stored, in what shape

Transformers 5.25 (`DynamicLayer`) keeps per layer two tensors

```
keys   : [batch, kv_heads, seq_len, head_dim]   (after RoPE has been applied)
values : [batch, kv_heads, seq_len, head_dim]
```

and appends along `seq_len` with `torch.cat` each step (Lesson 7.1's from-scratch decoder does the same).
llama.cpp stores per layer one K and one V tensor of `n_ctx` cells × `kv_heads·head_dim`, with the cells indexed
by position and sequence id (so `-np` slots share one buffer, Lesson 7.4). vLLM stores
`[num_blocks, block_size, kv_heads, head_dim]` per layer for K and V and addresses them via block tables.

GQA is visible in all of them: only `kv_heads` (not `heads`) are stored. The broadcast to query heads happens inside
the attention kernel (`repeat_interleave` in our scratch code, `enable_gqa` in PyTorch SDPA, native in
FlashAttention and llama.cpp).

### 3.2 What MLA stores

DeepSeek-V3 per layer per token caches `kv_nope` (512, after an RMSNorm) and `k_rot` (64, after RoPE). Verified in
the installed `transformers/models/deepseek_v3/modeling_deepseek_v3.py` (5.25.1): the cache update is called on the
compressed latents (`cache.update(kv_nope, k_rot, ...)`, comment "Cache read / write is performed while latent KV is
still compressed"), and the per-head keys/values are expanded *after* the cache read. Older versions of
Transformers and some engines decompress before caching and lose the saving — check before you rely on it.

## 4. Mathematics

### 4.1 Variables

| Symbol | Meaning |
|---|---|
| `L` | layers |
| `H`, `H_kv` | query heads, key/value heads (`g = H / H_kv` query heads per KV head) |
| `d` | head dimension |
| `b` | bytes per cached element (2 for FP16/BF16; 1 for FP8/INT8; 1.0625 for llama.cpp q8_0; 0.5625 for q4_0) |
| `n` | tokens held by one sequence |
| `S` | number of sequences (batch × concurrent requests) |
| `r`, `d_R` | MLA latent rank and decoupled RoPE dimension |

```
GQA/MHA/MQA:  KV = 2 · L · H_kv · d · b · n · S
MLA:          KV =     L · (r + d_R) · b · n · S
```

### 4.2 Worked example — sizes of the four layouts

For a 32-layer model with 32 query heads of width 128, FP16, from `kv_sizes.py` (section 5):

| Scheme | elements/token/layer | KV/token | 32K tokens |
|---|---|---|---|
| MHA (32 KV heads) | 2 · 32 · 128 = 8192 | 512 KiB | 16 GiB |
| GQA-8 | 2048 | 128 KiB | 4 GiB |
| GQA-4 | 1024 | 64 KiB | 2 GiB |
| MQA | 256 | 16 KiB | 0.5 GiB |
| MLA (512 + 64) | 576 | 36 KiB | 1.12 GiB |

### 4.3 Worked example — users on a 24 GiB GPU

Llama-3.1-8B Q4_K_M (4.53 GiB weights), 0.6 GiB runtime, FP16 KV at 128 KiB/token, 8K tokens per user:
each user costs 1 GiB of KV. Available ≈ 24 − 4.53 − 0.6 − activations/fragmentation ≈ 17–18 GiB → **16 users**
(the table in section 5 includes the activation and fragmentation terms). With q8_0 KV: 30 users. With q4_0: 53.

### 4.4 Worked example — bandwidth per decode step

Llama-3.1-8B Q4_K_M, one user, 32K context, FP16 KV, on a 1,000 GB/s GPU:

```
weights 4.87 GB + KV 32,768 × 131,072 B = 4.29 GB  →  9.16 GB per token  →  ≤ 109 tok/s
same at 1K context: 4.87 + 0.13 = 5.0 GB           →  ≤ 200 tok/s
```

The cache almost halves the speed ceiling at 32K. With q8_0 KV (2.29 GB at 32K): ≤ 140 tok/s.
`llmlab.vram.decode_tok_s_upper_bound()` computes exactly this.

## 5. Practical implementation

```bash
python modules/07-kv-cache/code/kv_sizes.py --model "Llama-3.1-8B" --weights q4_k_m --budget 24
```

Output on the reference machine:

```
## 1. Attention variants (32 layers, 32 query heads, head_dim 128)

| Scheme | elements/token/layer | KV/token (FP16) | 32K tokens | vs MHA |
|---|---|---|---|---|
| MHA (32 KV heads) | 8192 | 512 KiB | 16.00 GiB | 1x |
| GQA-8 (Llama-3 style) | 2048 | 128 KiB | 4.00 GiB | 4.0x smaller |
| GQA-4 | 1024 | 64 KiB | 2.00 GiB | 8.0x smaller |
| MQA (1 KV head) | 256 | 16 KiB | 0.50 GiB | 32.0x smaller |
| MLA (latent 512 + rope 64) | 576 | 36 KiB | 1.12 GiB | 14.2x smaller |

## 2. KV growth with context and batch

| Llama-3.1-8B KV (fp16) | batch 1 | batch 4 | batch 16 | batch 64 |
|---|---|---|---|---|
| 1,024 tokens | 0.12 GiB | 0.50 GiB | 2.00 GiB | 8.00 GiB |
| 4,096 tokens | 0.50 GiB | 2.00 GiB | 8.00 GiB | 32.00 GiB |
| 8,192 tokens | 1.00 GiB | 4.00 GiB | 16.00 GiB | 64.00 GiB |
| 32,768 tokens | 4.00 GiB | 16.00 GiB | 64.00 GiB | 256.00 GiB |
| 131,072 tokens | 16.00 GiB | 64.00 GiB | 256.00 GiB | 1024.00 GiB |

## 3. Concurrent sequences that fit (llmlab.vram.estimate, prefill chunk 512)

| Llama-3.1-8B q4_k_m on 24 GiB: users that fit | fp32 | fp16 | bf16 | fp8 | int8 | q8_0 | int4 | q4_0 |
|---|---|---|---|---|---|---|---|---|
| 2,048 tokens each | 32 | 58 | 58 | 98 | 98 | 94 | 150 | 140 |
| 8,192 tokens each | 8 | 16 | 16 | 32 | 32 | 30 | 58 | 53 |
| 32,768 tokens each | 2 | 4 | 4 | 8 | 8 | 8 | 16 | 15 |
| 131,072 tokens each | 0 | 1 | 1 | 2 | 2 | 2 | 4 | 3 |
```

The last table is the capacity planner's view: at 128K tokens a 24 GiB card serves **one** FP16 user of an 8B model,
even though the weights take less than 5 GiB. (The `int4` column assumes an idealised 0.5 byte/element with no scales;
`q4_0` includes llama.cpp's FP16 scale per 32 values.)

The measured counterpart — real KV tensors in Transformers and llama.cpp at 1K–32K tokens, the decode speed at each
depth, batch scaling — is in Lesson 7.5 and Project 4. Two results from there to keep in mind now: the measured
Transformers cache matched `2 × 24 × n × 2 × 64 × 2` bytes exactly at every context, and llama.cpp's
`KV buffer size` matched the formula (with q8_0/q4_0 scale overhead) to the MiB.

## 6. Performance implications

| Lever | KV memory | Decode speed at long context | Quality |
|---|---|---|---|
| MHA → GQA-8 (architecture; needs a model trained that way) | ÷ 4 | faster (fewer bytes) | ≈ same |
| GQA → MQA | ÷ g | faster | measurable loss |
| MLA | ÷ 14 vs MHA at the same head count | faster; but more compute to absorb projections | ≈ MHA |
| FP16 → q8_0/FP8 KV (runtime) | ÷ 1.9–2 | faster when KV-bound; dequant cost when compute-bound | tiny loss (7.5) |
| FP16 → q4_0 KV | ÷ 3.6 | as above | model-dependent: V tolerates it, 4-bit K raised Qwen2.5-0.5B perplexity 8× (7.5) |
| More concurrent users | × users | per-user speed ↓, aggregate ↑ | none |
| Longer context | × tokens | ↓ | none (unless the model was not trained for it) |

Architecture levers (rows 1–3) are chosen by whoever trained the model; you choose rows 4–7.

## 7. Experiments

1. Run `kv_sizes.py --model "Qwen2.5-7B" --budget 16` and `--model "Llama-2-7B (MHA)" --budget 16`. Explain why two
   7B models differ by an order of magnitude in users served.
2. Compute the context at which Llama-3.1-8B's FP16 KV equals its Q4_K_M weights (≈ 37K tokens). What does that mean
   for decode speed at 64K?
3. Add a row to `variants_table()` for "GQA-2" and check it against MLA. Which would you rather serve, and why is the
   answer not only about memory?
4. Use `vram.decode_tok_s_upper_bound(spec, "q4_k_m", context, bandwidth_gbs=134)` for 1K…128K and plot the curve;
   compare its shape with Lesson 7.5's measured tokens/s vs context.

## 8. Common mistakes

- Counting query heads instead of KV heads (overestimates by `g`).
- Treating the batch as free: weights are shared across a batch, KV caches are not.
- Assuming decode speed is independent of context because "attention is only one token".
- Comparing MQA/GQA/MLA *checkpoints* as if the attention layout were a runtime switch. It is fixed by training
  (converting MHA → GQA requires "uptraining", per the GQA paper).
- Forgetting that `int4` KV in real systems carries scales and a full-precision residual window.

## 9. Best practices

- Keep a table of **KiB/token** for every model you serve; it is the most useful single number in capacity planning.
- Plan for the *sum* of tokens across concurrent requests, not the maximum context of one.
- When choosing between two similar-quality models, prefer the one with the smaller KV per token if you need long
  contexts or many users.
- Before reducing KV precision, check whether you are actually KV-bound (long contexts / many users); at short
  contexts it buys little.

## 10. Knowledge checks

1. Qwen2.5-7B (28 layers, 4 KV heads, d = 128): KV per token in BF16 and in q8_0?
2. Why does batching improve aggregate decode throughput, and why does that improvement shrink at long contexts?
3. A model has 64 query heads and 8 KV heads of width 128 over 80 layers. How many query heads share each KV head,
   and what is the FP16 KV at 128K tokens?
4. Why can MLA be smaller than GQA-8 while keeping 128 distinct heads?
5. *Exercise:* write `tokens_until_kv_equals_weights(spec, fmt, kv_dtype)` with `llmlab.vram` and print it for all
   `EXAMPLES`.
6. *Exercise:* extend `users_table` to print aggregate tokens/s upper bound (`decode_tok_s_upper_bound(..., batch=n)`)
   for each cell, with a 1,008 GB/s GPU (RTX 4090 class).

<details><summary>Answers</summary>

1. 2 × 28 × 4 × 128 × 2 = 57,344 B = 56 KiB (BF16); × 1.0625/2 → 29.75 KiB (q8_0).
2. One step reads the weights once for all sequences in the batch, so the weight bytes are amortised. Each sequence
   still reads its own cache; at long contexts KV bytes dominate and they are not amortised.
3. g = 8. 2 × 80 × 8 × 128 × 2 × 131,072 = 42.9e9 B = 40 GiB (this is Llama-3.1-70B).
4. It caches one shared 512-dim latent (+64 RoPE dims) from which each head's K and V are reconstructed by learned
   up-projections; the heads are distinct because the up-projections differ, but the cached information is shared.
5. ```python
   from llmlab import vram
   def tokens_until_kv_equals_weights(s, fmt="q4_k_m", kv="fp16"):
       return vram.weight_bytes(s, fmt) / vram.kv_cache_bytes(s, 1, kv)
   for n, s in vram.EXAMPLES.items():
       print(f"{n:28s} {tokens_until_kv_equals_weights(s):>10,.0f}")
   ```
6. Inside the loop: `vram.decode_tok_s_upper_bound(s, weights, c, 1008, kv_dtype=dt, batch=n)`.
</details>

## References

- Vaswani et al., *Attention Is All You Need* (2017), https://arxiv.org/abs/1706.03762
- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA, 2019), https://arxiv.org/abs/1911.02150
- Ainslie et al., *GQA* (2023), https://arxiv.org/abs/2305.13245
- DeepSeek-AI, *DeepSeek-V2* (MLA, 2024), https://arxiv.org/abs/2405.04434 ; *DeepSeek-V3 Technical Report*, https://arxiv.org/abs/2412.19437
- Pope et al., *Efficiently Scaling Transformer Inference* (2022), https://arxiv.org/abs/2211.05102
- Hugging Face Transformers, *KV cache strategies*, https://huggingface.co/docs/transformers/en/kv_cache

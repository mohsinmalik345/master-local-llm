# Lesson 2.3 — MHA, MQA, GQA

> **Track notes:** all code is CPU-only arithmetic or tiny modules (`attention.py`, `gqa_tradeoffs.py`); any track.
> **Prerequisites:** Lesson 2.2. **Effort:** 1.5–2 hours.

## 1. Learning objectives

After this lesson you can:

1. Explain **multi-head attention (MHA)**, **multi-query attention (MQA)** and **grouped-query attention (GQA)**
   and implement all three with one module.
2. Compute, for any model, the attention parameters per layer and the **KV-cache bytes per token** from
   `config.json`, and explain why GQA is the main reason modern 7–8 B models can hold long contexts on consumer GPUs.
3. Describe the effect of each variant on quality, compute, memory traffic and decode speed — with numbers.
4. Identify the variant in a real model (config keys, `k_proj` shapes, `num_key_value_groups`).

## 2. Conceptual explanation

### 2.1 Multi-head attention (MHA)

In the original transformer every head has its own query, key and value projection: H query heads, H key heads,
H value heads. Splitting D into H heads of size d = D/H costs no extra parameters compared with one big head, and
lets heads specialise (previous-token heads, induction/copy heads, syntax heads…).

The price appears at **inference**. Every layer must cache K and V for every head and every past token: the KV
cache. For Llama-2-7B (32 layers, 32 heads × 128 dims) that is **512 KiB per token** in bf16 — 2 GiB for a single
4,096-token conversation, 16 GiB at 32 K. Worse, during decode the whole cache is read every step: decode becomes
bandwidth-bound on the cache, not only on the weights.

### 2.2 Multi-query attention (MQA)

Shazeer (2019) proposed keeping H query heads but only **one** key head and **one** value head, shared by all
query heads. The KV cache shrinks by H× (32× for a Llama-2-7B shape). Quality drops somewhat and training can be less
stable, because all heads must read the same keys/values. Used by PaLM, Falcon-7B and StarCoder.

### 2.3 Grouped-query attention (GQA)

Ainslie et al. (2023) interpolated: split the H query heads into **H_kv groups**; each group shares one K/V head.
`G = H / H_kv` query heads per KV head. MHA is GQA with H_kv = H; MQA is GQA with H_kv = 1. With H_kv = 8 the paper
found quality close to MHA with speed close to MQA — and showed existing MHA checkpoints can be converted
("uptrained") with about 5 % of the original pretraining compute by mean-pooling their K/V heads.

GQA is now the default: Llama-2-70B, Llama-3/3.1, Mistral, Qwen2/2.5/3, Gemma 2/3, Phi-3-medium and most open
models use it.

```
MHA  (H_kv = H = 4)        GQA  (H_kv = 2, G = 2)       MQA  (H_kv = 1)
q: ▣ ▣ ▣ ▣                 q: ▣ ▣ ▣ ▣                   q: ▣ ▣ ▣ ▣
   │ │ │ │                    └┬┘ └┬┘                      └──┬──┘
k: ▢ ▢ ▢ ▢                 k:  ▢   ▢                    k:    ▢
v: ▢ ▢ ▢ ▢                 v:  ▢   ▢                    v:    ▢
KV cache: 4 heads          KV cache: 2 heads            KV cache: 1 head
```

Qwen2.5-0.5B: H = 14, H_kv = 2 → G = 7 (an aggressive ratio for a small model); Llama-3.1-8B: 32 / 8 → G = 4;
Qwen2.5-7B: 28 / 4 → G = 7; Llama-3.1-70B: 64 / 8 → G = 8.

### 2.4 Beyond GQA (overview)

- **Multi-head latent attention (MLA)**, DeepSeek-V2/V3: caches one compressed latent vector per token per layer
  (plus a small RoPE part) and reconstructs per-head K/V from it, shrinking the cache further while keeping many
  heads. `llmlab.vram` models it with `kv_dim_override`; Module 7 covers it.
- **Sliding-window / local attention** (Mistral-7B-v0.1, Gemma 2/3 on some layers): limits how *far back* keys are
  kept rather than how many heads.
- **Cross-layer KV sharing** and **KV quantization** (Module 7) attack the same cache from other directions.

## 3. Internal mechanics

The only code differences between the variants are two projection sizes and one "repeat" step:

```python
q = q_proj(h).view(B, T, H,    d).transpose(1, 2)    # [B, H,    T, d]   q_proj: D -> H*d
k = k_proj(h).view(B, T, H_kv, d).transpose(1, 2)    # [B, H_kv, T, d]   k_proj: D -> H_kv*d  ← smaller
v = v_proj(h).view(B, T, H_kv, d).transpose(1, 2)    # [B, H_kv, T, d]   v_proj: D -> H_kv*d  ← smaller
# the KV cache stores k, v here: H_kv heads, not H
k = repeat_kv(k, G); v = repeat_kv(v, G)             # [B, H, S, d]  each KV head serves G query heads
out = attention(q, k, v, causal_mask)                # identical to MHA from here on
```

`repeat_kv` (in [`code/attention.py`](code/attention.py) and, with the same name, in transformers'
`modeling_qwen2.py`) uses `expand` + `reshape`, so query heads `0…G−1` read KV head 0, heads `G…2G−1` read KV head 1,
etc. — **consecutive** query heads share a KV head. Getting this grouping wrong (interleaving instead) produces a
model that runs without error and outputs garbage. Efficient kernels avoid materialising the repeated tensor:
PyTorch's `F.scaled_dot_product_attention(..., enable_gqa=True)` (torch ≥ 2.5), FlashAttention and llama.cpp index
the shared head directly.

**Identification in a real model:**

| Where | MHA | GQA | MQA |
|---|---|---|---|
| `config.json` | `num_key_value_heads` absent or = `num_attention_heads` | `1 < num_key_value_heads < num_attention_heads` | `num_key_value_heads: 1` (Falcon: `multi_query: true`) |
| module print | `k_proj: Linear(D → D)` | `k_proj: Linear(D → H_kv·d)` (Qwen 0.5B: 896 → 128) | `k_proj: Linear(D → d)` |
| state_dict | `k_proj.weight [D, D]` | `k_proj.weight [H_kv·d, D]` (Qwen: `[128, 896]`) | `[d, D]` |
| HF attribute | `num_key_value_groups = 1` | `= H / H_kv` (Qwen: 7) | `= H` |
| GGUF metadata | `attention.head_count_kv = head_count` | smaller | `1` |

## 4. Mathematics

Notation: D hidden size, H query heads, H_kv key/value heads, d head dim (usually D/H), L layers, b bytes per cached
element (2 for bf16/fp16), S tokens in the cache, B batch.

**Attention parameters per layer** (no biases):
```
P_attn = D·H·d  (q)  +  2·D·H_kv·d  (k, v)  +  H·d·D  (o)
```

**KV cache:**
```
KV bytes = 2 (K and V) · L · H_kv · d · b · S · B
KV bytes per token = 2 · L · H_kv · d · b
```
Qwen2.5-0.5B: `2 × 24 × 2 × 64 × 2 B = 12,288 B = 12 KiB/token`. If it were MHA (H_kv = 14): 84 KiB/token — 7×.

**Attention FLOPs are unchanged** by GQA: the score computation `4·H·d·T·S` still runs once per *query* head. Only the
K/V projections shrink (`2·D·H_kv·d` instead of `2·D·H·d` multiply-adds per token).

**Arithmetic intensity of decode attention** — the FLOPs per byte read from the cache. Per step, reading
`2·H_kv·d·S·b` bytes of KV feeds `4·H·d·S` FLOPs:

```
intensity = 4·H·d·S / (2·H_kv·d·S·b) = 2·G / b   FLOP/byte
```

MHA in bf16: 1 FLOP/byte (hopelessly bandwidth-bound: a GPU needs tens to hundreds of FLOPs per byte to be
compute-bound, Module 13). GQA with G = 8: 8 FLOP/byte — still bandwidth-bound, but 8× less traffic per unit of work.

**Worked example — Llama-3.1-8B at 32 K context, bf16:** L = 32, H = 32, H_kv = 8, d = 128.
KV per token = `2 × 32 × 8 × 128 × 2 = 131,072 B = 128 KiB`; at 32,768 tokens: `4 GiB`. With MHA it would be 16 GiB —
more than the 15 GiB of weights. On a 24 GiB GPU, bf16 weights (15 GiB) + GQA cache (4 GiB) fit; with MHA they would
not.

## 5. Practical implementation

### 5.1 One module, three variants

`GroupedQueryAttention(d_model, n_heads, n_kv_heads)` in [`code/attention.py`](code/attention.py) covers all three.
Check 4 of its self-test (run in Lesson 2.2) builds an MHA whose K/V weights are the GQA weights *duplicated* across
each group and confirms identical outputs — proof that GQA is exactly "MHA with tied K/V heads":

```
4. GQA(8 q heads, 2 kv heads) vs MHA with duplicated K/V weights: max |diff| = 0.00e+00
   MHA: 16,384 params, KV cache per token = 128 values
   GQA: 10,240 params, KV cache per token = 32 values
   MQA: 9,216 params, KV cache per token = 16 values
```

(d_model 64, 8 heads of 8: the per-layer parameter saving is 37.5 % for GQA-2, the cache saving 4×.)

### 5.2 The trade-off in real model shapes

[`code/gqa_tradeoffs.py`](code/gqa_tradeoffs.py) uses `llmlab.vram` to compute exact KV sizes for real models and
for hypothetical variants of a Llama-3.1-8B layer.

```bash
cd modules/02-transformer-architecture/code && python gqa_tradeoffs.py
```

Output on the reference machine:

```
1. real models (bf16 KV cache, batch 1)
model                       H H_kv   G    d KV KiB/token   KV GiB @4K  KV GiB @32K weights GiB
Qwen2.5-0.5B               14    2   7   64         12.0         0.05         0.38        0.92
Llama-2-7B (MHA)           32   32   1  128        512.0         2.00        16.00       12.55
Mistral-7B-v0.1            32    8   4  128        128.0         0.50         4.00       13.49
Qwen2.5-7B                 28    4   7  128         56.0         0.22         1.75       14.19
Llama-3.1-8B               32    8   4  128        128.0         0.50         4.00       14.96
Qwen2.5-14B                40    8   5  128        192.0         0.75         6.00       27.51
Llama-3.1-70B              64    8   8  128        320.0         1.25        10.00      131.41

2. one Llama-3.1-8B-shaped layer (D=4096, H=32, d=128) with different numbers of KV heads
variant    H_kv attn params/layer  KV KiB/token (32 layers) KV GiB @32K
MHA          32        67,108,864                       512       16.00
GQA-8         8        41,943,040                       128        4.00
GQA-4         4        37,748,736                        64        2.00
MQA           1        34,603,008                        16        0.50

3. bytes read per decode step for Llama-3.1-8B at bf16 (weights + KV cache)
   context   1024 GQA-8 (real) : weights  16.1 GB + KV    0.1 GB -> KV is  0.8% of bytes
   context   1024 if MHA       : weights  16.1 GB + KV    0.5 GB -> KV is  3.2% of bytes
   context   8192 GQA-8 (real) : weights  16.1 GB + KV    1.1 GB -> KV is  6.3% of bytes
   context   8192 if MHA       : weights  16.1 GB + KV    4.3 GB -> KV is 21.1% of bytes
   context  32768 GQA-8 (real) : weights  16.1 GB + KV    4.3 GB -> KV is 21.1% of bytes
   context  32768 if MHA       : weights  16.1 GB + KV   17.2 GB -> KV is 51.7% of bytes
   context 131072 GQA-8 (real) : weights  16.1 GB + KV   17.2 GB -> KV is 51.7% of bytes
   context 131072 if MHA       : weights  16.1 GB + KV   68.7 GB -> KV is 81.1% of bytes
```

(Part 3's "if MHA" rows keep the real weights and change only the cache, to isolate the KV effect.)

Reading it:

- **Llama-2-7B vs Llama-3.1-8B**: similar size, but 4× smaller cache per token thanks to GQA-8 — Llama-2-7B's 2 GiB
  at 4 K is what made long chats impossible on 8–12 GiB GPUs.
- **Qwen2.5-7B (G = 7) caches 56 KiB/token** — less than half of Llama-3.1-8B — because it has only 4 KV heads.
  Llama-3.1-70B, 9× more weights, caches only 2.5× more per token than Llama-3.1-8B.
- **Our 0.5B model's whole 32 K cache is 0.38 GiB**: on the 6 GiB reference GPU context length is effectively never
  the limit for it (the n² attention compute is — Lesson 2.5).
- **Decode traffic**: at 32 K context the real (GQA) model reads 21 % of its bytes from the cache; an MHA version would
  read 52 % — roughly halving decode speed at long context in a bandwidth-bound regime.
- **Parameters**: going from MHA to GQA-8 saves 25 M parameters per layer (~0.8 B over 32 layers), but the real
  motivation is the cache, not the weights.

## 6. Performance implications

| Variant | Quality (vs MHA, *from the GQA paper's T5-XXL experiments; varies by model*) | KV cache | Decode attention traffic | Attention FLOPs | Params |
|---|---|---|---|---|---|
| MHA | baseline | `2·L·H·d·b` per token | highest | `4·H·d·T·S` | highest |
| GQA (H_kv = 8) | close to MHA | ÷ G | ÷ G | unchanged | slightly lower |
| MQA | small drop, less stable training | ÷ H | ÷ H | unchanged | lowest |

Engineering effects to remember:

- **Max context and batch size scale with 1/H_kv.** For a fixed VRAM budget left after weights, a model with
  4 KV heads fits twice the tokens (or twice the concurrent users) of one with 8 KV heads of the same head_dim.
- **Prefill is barely affected** (it is compute-bound and FLOPs are unchanged); **decode at long context is
  affected most**.
- **Tensor parallelism limits** (Module 14): KV heads are split across GPUs, so H_kv = 8 can be sharded at most 8 ways
  without duplicating heads; MQA cannot be sharded at all without duplication.
- **KV quantization stacks with GQA** (Module 7): fp8 or q8_0 KV halves the cache again.

## 7. Experiments

1. **Convert MHA → GQA by mean-pooling** (the GQA paper's uptraining initialisation). In `attention.py`, build an
   MHA (8 heads), then a GQA-2 whose k/v weights are the *mean* of each group of 4 MHA heads. Measure the output
   difference on random input. *Expect* a large difference: mean-pooling is only a starting point; the paper then
   continues training for ~5 % of pretraining compute.
2. **Interleaving bug.** Replace `repeat_kv` with `k.repeat(1, G, 1, 1)` (which tiles heads as 0,1,0,1,… instead of
   0,0,1,1,…) and rerun check 4 of `attention.py`. *Expect* a mismatch. Then think about how you would detect this bug
   in a real model (perplexity explodes; Lesson 2.6's layer comparison fails).
3. **Your target model.** Add the model you want to run locally to `gqa_tradeoffs.py` via
   `vram.from_hf_config("path/to/config.json")` and compute its KV cache at the context you need. Compare to the VRAM
   left after weights.
4. **SDPA without repetition.** Time `F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)` with
   `k, v` of H_kv heads vs explicitly repeated `k, v` on the GPU, for S = 4,096. Record time and memory.

## 8. Common mistakes

- **Computing the KV cache with `num_attention_heads`** instead of `num_key_value_heads` (overestimates by G — 7× for
  Qwen 0.5B).
- **Assuming head_dim = hidden_size / num_attention_heads** always: some models set `head_dim` explicitly (Qwen3,
  Gemma, Mistral-Nemo) to a different value. Read `head_dim` when present.
- **Wrong grouping order** in hand-written GQA (interleave vs consecutive), or splitting KV heads unevenly across GPUs.
- **Expecting GQA to speed up prefill** — it saves memory and decode bandwidth, not prefill FLOPs.
- **Comparing models' context capacity by parameter count** instead of `L · H_kv · d`.

## 9. Best practices

- For capacity planning compute `KV bytes/token = 2·L·H_kv·d·b` first; it decides max context × batch on your GPU
  (use `llmlab.vram.kv_cache_bytes` or Project 3).
- Prefer kernels that consume GQA natively (SDPA with `enable_gqa`, FlashAttention, llama.cpp) over materialising
  repeated K/V.
- When choosing between similar-quality models for long-context or many-user serving, favour fewer KV heads (or MLA).

## 10. Knowledge checks

1. A model has `hidden_size 5120, num_attention_heads 40, num_key_value_heads 8, num_hidden_layers 48`. Compute
   head_dim, G, KV KiB/token (bf16), and the KV cache at 32 K tokens.
2. Why does GQA not reduce attention FLOPs?
3. What is the arithmetic intensity of decode attention for MHA vs GQA with G = 7 in bf16? What does it imply?
4. Which query heads share KV head 1 in Qwen2.5-0.5B?
5. Why might a provider prefer a model with 4 KV heads over one with 8 for a chat service, given similar quality?
6. *Implementation:* write `kv_per_token(config: dict, bytes_per_el=2)` that handles an explicit `head_dim` key and
   missing `num_key_value_heads`; test it on Qwen2.5-0.5B (expect 12,288 B).

<details>
<summary>Answers</summary>

1. head_dim = 128; G = 5; KV/token = `2 × 48 × 8 × 128 × 2 = 196,608 B = 192 KiB`; at 32,768 tokens = 6 GiB
   (this is Qwen2.5-14B; matches the table).
2. Scores are computed for every *query* head against all keys: `4·H·d·T·S` FLOPs regardless of how many distinct
   K/V heads exist. Sharing K/V reduces what is stored and read, not the dot products.
3. `2G/b`: MHA 1 FLOP/byte; GQA-7 7 FLOP/byte. Both are far below the ~100+ FLOP/byte a GPU needs to be compute-bound,
   so decode attention stays bandwidth-bound, but GQA moves 7× fewer bytes for the same work.
4. With G = 7 and consecutive grouping, query heads 7–13 (KV head 0 serves 0–6).
5. Half the KV cache per token → twice the concurrent sequences or context in the same VRAM, and less KV traffic per
   decode step → higher throughput and lower latency at long context.
6. `d = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]`;
   `hkv = cfg.get("num_key_value_heads", cfg["num_attention_heads"])`;
   `return 2 * cfg["num_hidden_layers"] * hkv * d * bytes_per_el` → Qwen 0.5B: `2·24·2·64·2 = 12,288`.
</details>

## References

- Vaswani et al. (2017). *Attention Is All You Need* (multi-head attention). https://arxiv.org/abs/1706.03762
- Shazeer (2019). *Fast Transformer Decoding: One Write-Head is All You Need* (MQA). https://arxiv.org/abs/1911.02150
- Ainslie et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* https://arxiv.org/abs/2305.13245
- DeepSeek-AI (2024). *DeepSeek-V2* (multi-head latent attention). https://arxiv.org/abs/2405.04434
- Touvron et al. (2023). *Llama 2* (GQA in the 70B model). https://arxiv.org/abs/2307.09288
- PyTorch `scaled_dot_product_attention` (`enable_gqa`). https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html

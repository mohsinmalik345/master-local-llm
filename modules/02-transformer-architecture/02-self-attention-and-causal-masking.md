# Lesson 2.2 — Self-attention & causal masking

> **Track notes:** `attention.py` is CPU-only and runs in seconds on any track. `attention_scaling.py` is a GPU
> benchmark (NVIDIA, via the lab lock); on Apple or CPU run it with `--device cpu --lengths 256 512 1024 2048` —
> times differ, the n² trend is the same (memory is not tracked on CPU). **Prerequisites:** Lessons 1.3, 1.4, 2.1.
> **Effort:** 2.5–3 hours.

## 1. Learning objectives

After this lesson you can:

1. Explain what **self-attention** computes and why it is the only place where tokens exchange information.
2. Define **queries, keys and values (Q/K/V)** and write **scaled dot-product attention** — with the √d scaling and
   a **causal mask** — from memory, with every tensor shape annotated.
3. Compute a small attention example by hand.
4. Derive the **O(n²) compute and memory** cost of attention, measure it, and explain how fused kernels
   (FlashAttention-style SDPA) remove the n² *memory* term but not the n² *compute* term.
5. Recognise attention in a real model (config keys, `q_proj/k_proj/v_proj/o_proj`, `attn_implementation`).

## 2. Conceptual explanation

### 2.1 The problem attention solves

After the embedding, each position holds a vector describing *its own* token. To predict what follows
"The capital of France is", the last position needs information from "capital" and "France". The MLP cannot
provide it — it transforms each position independently. **Self-attention** lets every position *look at* other
positions and pull in a weighted mixture of their information.

### 2.2 Queries, keys and values

Each position produces three vectors from its (normalised) hidden state by three learned linear projections:

- **Query** `q` — "what am I looking for?"
- **Key** `k` — "what do I contain / how can I be found?"
- **Value** `v` — "what information do I hand over if selected?"

The *relevance* of position j to position i is the dot product `q_i · k_j` — large when the vectors point the same
way. Softmax over j turns relevances into **attention weights** that sum to 1, and the output for position i is the
weighted average of the values `Σ_j w_ij v_j`. It is a soft, differentiable dictionary lookup: the query is
compared with all keys, and the result is a blend of the values of the best matches.

"Self"-attention means queries, keys and values all come from the same sequence (cross-attention, in
encoder-decoders, takes keys/values from the encoder output instead).

### 2.3 Causal masking

A language model trained to predict token t+1 must not see token t+1 (or anything after it) while computing
position t — otherwise training would be trivial copying and generation (where the future does not exist yet)
would not match training. The **causal mask** sets every score `q_i · k_j` with `j > i` to −∞ before the softmax,
so those weights become exactly 0. The weight matrix becomes lower-triangular:

```
            keys →   The  capital  of  France  is
queries  The        [ 1.0   0      0    0      0  ]
   ↓     capital    [ .30  .70     0    0      0  ]
         of         [ .09  .15    .76   0      0  ]
         France     [ .21  .08    .13  .59     0  ]
         is         [ .06  .09    .71  .05    .09 ]
```

(Illustrative words; the numbers are the real random-input weights printed by `attention.py` below.)

Two consequences:

- **Training is parallel**: all positions are computed in one pass, each seeing only its own past.
- **Inference can cache**: position i's keys and values never change when later tokens arrive, so they are stored
  in the **KV cache** and reused (Module 7). A new token needs only its own query against the cached keys.

### 2.4 Multiple heads

A single attention can only compute one weighting per position. **Multi-head attention** runs H attentions in
parallel on smaller vectors (head dimension `d = D / H`), each free to attend to different things (one head tracks
the previous token, another the subject of the sentence, …), then concatenates their outputs and mixes them with
an output projection `o_proj`. Qwen2.5-0.5B: H = 14 query heads of d = 64. How many *key/value* heads there are is
the subject of Lesson 2.3.

## 3. Internal mechanics

Full attention sub-block for Qwen2.5-0.5B with shapes (B batch, T new tokens, S total tokens incl. cache,
D = 896, H = 14, H_kv = 2, d = 64):

```
h = RMSNorm(x)                                  [B, T, D]
q = h W_qᵀ + b_q → view → transpose            [B, H,    T, d]     q_proj: [896, 896] + bias
k = h W_kᵀ + b_k → view → transpose            [B, H_kv, T, d]     k_proj: [128, 896] + bias
v = h W_vᵀ + b_v → view → transpose            [B, H_kv, T, d]     v_proj: [128, 896] + bias
q, k = RoPE(q, positions), RoPE(k, positions)   (Lesson 2.5)
k, v = cat(cache_k, k), cat(cache_v, v)         [B, H_kv, S, d]     ← KV cache append
k, v = repeat each KV head H/H_kv = 7 times     [B, H,    S, d]     (Lesson 2.3)
scores = q kᵀ / √d                              [B, H, T, S]        ← the n² tensor
scores += mask (−inf where key pos > query pos)
w = softmax(scores, dim=−1)                     [B, H, T, S]        rows sum to 1
o = w v                                         [B, H, T, d]
o = transpose → reshape                         [B, T, H·d = 896]   concatenate heads
out = o W_oᵀ                                    [B, T, D]           o_proj: [896, 896], no bias
x = x + out                                     residual
```

During **prefill** T = S = prompt length: the score tensor is `[B, H, n, n]`. During **decode** T = 1 and the score
tensor is `[B, H, 1, S]`: linear in S, but the whole KV cache must be read every step.

**Implementations.** In Hugging Face the attention math is pluggable via `config._attn_implementation`
(`"eager"` = the explicit matmul–softmax–matmul above; `"sdpa"` = `torch.nn.functional.scaled_dot_product_attention`,
the default; `"flash_attention_2"` if the package is installed). SDPA dispatches to a fused kernel (FlashAttention
or memory-efficient attention) when it can: these compute the softmax in tiles and **never materialise** the
`[n, n]` score matrix in GPU memory (Module 8 explains the algorithm).

## 4. Mathematics

For one head, with `Q ∈ ℝ^{T×d}`, `K, V ∈ ℝ^{S×d}`, and mask `M ∈ {0, −∞}^{T×S}`:

```
Attention(Q, K, V) = softmax( Q Kᵀ / √d + M ) V          (softmax over each row, i.e. over the S keys)
```

**Why divide by √d?** If the entries of `q` and `k` are independent with mean 0 and variance 1, their dot product
`Σ_{m=1..d} q_m k_m` has variance d. With d = 64 the scores would have standard deviation 8, pushing softmax into
near one-hot outputs whose gradients vanish. Dividing by √d restores unit variance. (`attention.py` uses exactly
`1/sqrt(d)`; Qwen's `self.scaling = head_dim ** -0.5` = 0.125.)

**Causal mask:** `M_ij = 0` if `j ≤ i + (S − T)` else −∞ (the offset `S − T` handles a cache of S − T earlier tokens:
the new queries are the last T positions).

**Worked example** (one head, d = 2, three tokens, causal). Keys `k₁ = [1, 0]`, `k₂ = [0, 1]`, `k₃ = [1, 1]`;
values `v₁ = [1, 2]`, `v₂ = [3, 4]`, `v₃ = [5, 6]`; queries equal to the keys.

```
scores = Q Kᵀ / √2 =  [[0.707, 0.000, 0.707],
                       [0.000, 0.707, 0.707],
                       [0.707, 0.707, 1.414]]
mask the upper triangle (j > i) with −inf, softmax per row:
w = [[1.000, 0,     0    ],
     [0.330, 0.670, 0    ],          row 2: e^0 : e^0.707 = 1 : 2.028 → 0.330, 0.670
     [0.248, 0.248, 0.503]]          row 3: e^.707, e^.707, e^1.414 = 2.028, 2.028, 4.113 (sum 8.169)
out = w V = [[1.000, 2.000],         token 1 can only see itself → v₁
             [2.340, 3.340],         0.330·[1,2] + 0.670·[3,4]
             [3.511, 4.511]]         0.248·[1,2] + 0.248·[3,4] + 0.503·[5,6]
```

Without the mask, row 1 would have mixed in v₃ (score 0.707 with k₃) — information from the future.

**Compute.** Per head and per layer, the two matmuls `QKᵀ` (T×d by d×S) and `wV` (T×S by S×d) cost `2·T·S·d` FLOPs
each:

```
attention-score FLOPs per layer = 4 · H · d · T · S          (×½ if a causal kernel skips masked blocks)
```

Prefill of n tokens (T = S = n): `4·H·d·n²` — **quadratic** in n. Decode (T = 1): `4·H·d·S` per token — linear in the
context, so generating N tokens after a long prompt costs `4·H·d·Σ S ≈ 4·H·d·N·S`.

For Qwen2.5-0.5B (H·d = 896): at S = 4,096 a decode step costs `4 × 896 × 4096 = 14.7 MFLOP` per layer for scores,
vs 29.8 MFLOP for the layer's weight matmuls — attention is 33 % of the work; at 32 K context it is 80 % (Lesson 2.6
prints these). Prefill of 4,096 tokens: `4 × 896 × 4096² × 24 layers = 1.44 TFLOP` for scores alone, vs
`2 × 358 M × 4096 = 2.9 TFLOP` for the weight matmuls.

**Memory.** A naive implementation materialises `scores` and `w`: `B·H·T·S` elements each. Prefill at n = 8,192 with
14 heads in fp16: `14 × 8192² × 2 B = 1.75 GiB` *per tensor, per layer* (layers run sequentially, so not ×24).
Fused kernels keep only `O(T·d)` per head plus small tiles: the n² memory term disappears, the n² compute does not.

**The KV cache** (preview of Module 7): the K and V that each layer keeps per token: `2 · H_kv · d` values per layer
→ Qwen2.5-0.5B: `2 × 2 × 64 × 24 layers × 2 bytes = 12 KiB per token` in bf16.

## 5. Practical implementation

### 5.1 Attention from scratch, checked

[`code/attention.py`](code/attention.py) contains `causal_mask`, `attention` (the formula above with every shape
annotated), `repeat_kv` and a `GroupedQueryAttention` module with an optional KV cache. Read it next to §3. Its
self-checks:

1. our attention equals `F.scaled_dot_product_attention(..., is_causal=True)`;
2. **causality**: perturbing the last token changes no earlier output;
3. **prefill + cached decode** gives exactly the same outputs as one full forward pass;
4. GQA equals MHA with duplicated K/V weights (Lesson 2.3).

```bash
cd modules/02-transformer-architecture/code && python attention.py
```

Output on the reference machine:

```
1. ours vs F.scaled_dot_product_attention(is_causal=True): max |diff| = 2.38e-07
   causal attention weights of head 0, batch 0 (rows = queries, cols = keys):
   1.00 0.00 0.00 0.00 0.00 0.00
   0.30 0.70 0.00 0.00 0.00 0.00
   0.09 0.15 0.76 0.00 0.00 0.00
   0.21 0.08 0.13 0.59 0.00 0.00
   0.06 0.09 0.71 0.05 0.09 0.00
   0.17 0.03 0.01 0.33 0.11 0.36
2. edit last token -> change at positions 0..8: 0.00e+00, at position 9: 1.66
3. full forward vs prefill+3 cached decode steps: max |diff| = 1.27e-07; cache k shape (1, 2, 10, 8)
4. GQA(8 q heads, 2 kv heads) vs MHA with duplicated K/V weights: max |diff| = 0.00e+00
   MHA: 16,384 params, KV cache per token = 128 values
   GQA: 10,240 params, KV cache per token = 32 values
   MQA: 9,216 params, KV cache per token = 16 values
```

Check 2 is the mathematical definition of a causal model, and check 3 is the property the KV cache relies on: the
outputs of prefill-then-decode are identical (to fp32 rounding, 1e-7) to recomputing everything.

### 5.2 Measuring the n² cost

[`code/attention_scaling.py`](code/attention_scaling.py) times our naive attention against PyTorch's fused SDPA
with Qwen2.5-0.5B's head layout (14 heads × 64, batch 1, fp16, causal) and records the extra GPU memory each call
allocates. Results are appended to `~/llm-lab/results/m02_attention_scaling.jsonl` with hardware metadata.

```bash
python tools/gpu_lock_run.py python modules/02-transformer-architecture/code/attention_scaling.py
```

Output on the reference machine (RTX 1000 Ada 6 GiB, torch 2.8.0+cu128):

```
device cuda, dtype torch.float16, H=14, d=64, batch 1, causal
     n scores MiB |  naive ms naive peak MiB |  SDPA ms SDPA peak MiB |  GFLOP
   512        7.0 |      0.53           35.0 |     0.06           0.9 |   0.94
  1024       28.0 |      4.17          140.0 |     0.17           1.8 |   3.76
  2048      112.0 |     16.44          560.0 |     0.51           3.5 |  15.03
  4096      448.0 |     59.47         2240.0 |     2.64           7.0 |  60.13
  8192     1792.0 |   2649.45         8960.0 |     5.28          14.0 | 240.52
(peak MiB = extra memory allocated during the call, above the inputs; on CPU memory is not tracked)
```

Reading it:

- **Naive memory is exactly quadratic**: peak = 5 × the score-matrix size at every n (35/7, 140/28, …): the fp16
  scores, the masked copy, the fp32 softmax input/output (2 × 2 bytes) and the fp16 weights all exist at once.
  Doubling n multiplies it by 4.
- **SDPA memory is linear** and equals the output tensor (`14 × n × 64 × 2 B` = 0.875 MiB at n = 512): the fused
  kernel never stores the n × n matrix.
- **Naive time grows ~4× per doubling** (16.4 → 59.5 ms from 2,048 to 4,096) — until n = 8,192, where it jumps
  **45×**. The naive call needed 8.75 GiB on a 6 GiB GPU: instead of failing with out-of-memory, the Windows
  driver's *system-memory fallback* placed part of the allocation in shared system RAM, reached over PCIe at a
  fraction of VRAM bandwidth. On Linux (no fallback) the same call raises `OutOfMemoryError`. Either way: naive
  attention at 8 K context on this GPU is unusable.
- **SDPA is 9–500× faster.** Its time still grows with n² in FLOPs (the GFLOP column, full-matrix count), but at
  small n it is dominated by fixed launch overhead (0.06 ms), so the measured growth from 512 to 8,192 (16× n) is
  88×, not 256×. At 8,192 it sustains ~23 TFLOP/s of useful (causal) work.

## 6. Performance implications

| Effect | Prefill (T = S = n) | Decode (T = 1, context S) |
|---|---|---|
| score compute | `4·H·d·n²` per layer: quadratic | `4·H·d·S` per token per layer: linear |
| score memory, naive | `B·H·n²·bytes` (×~5 with temporaries) | `B·H·S·bytes`: small |
| score memory, fused (SDPA/Flash) | `O(B·H·n·d)` | same |
| what limits speed | tensor-core FLOPs (compute-bound) | reading weights **and the KV cache** (bandwidth-bound) |
| KV cache | written once per prompt token | read entirely every step: `12 KiB × S` for Qwen 0.5B |

Practical consequences:

- **Always use a fused attention kernel** (`attn_implementation="sdpa"` is the transformers default; llama.cpp has
  `-fa`/`--flash-attn`; vLLM uses FlashAttention/FlashInfer). Eager attention is for learning and debugging.
- **Long prompts cost quadratically in prefill compute** even with fused kernels: doubling a 16 K prompt roughly
  quadruples the attention part of TTFT. Lesson 2.5 measures TTFT vs prompt length on the real model.
- **Long contexts slow decode linearly**: each token reads the whole KV cache. At short contexts the weights
  dominate the bytes read; at long contexts the cache does (Module 7 quantifies when).
- **Batching** multiplies score memory and KV-cache memory by B but reuses weight reads — the basis of server
  throughput (Module 8).

## 7. Experiments

1. **Remove the scaling.** In `attention()` drop `/ math.sqrt(d)` and print the entropy of each attention row for
   random q, k with d = 64. *Expect* near one-hot rows (entropy ≈ 0): unscaled scores have standard deviation ≈ 8.
2. **Break causality.** Pass `mask=None` in `GroupedQueryAttention.forward` and rerun check 2. *Expect* every
   position to change when the last token changes.
3. **Eager vs SDPA on the real model.** Load Qwen with `attn_implementation="eager"` and with `"sdpa"`, run a
   2,048-token prompt and compare time and `torch.cuda.max_memory_allocated()`. *Expect* the eager model's peak to
   grow by roughly `14 × 2048² × (2 + 4)` bytes ≈ 0.33 GiB of extra score/softmax tensors (one layer at a time).
4. **Batch size.** Add `--batch` to `attention_scaling.py` and measure n = 2,048 at B = 1, 4, 8. Predict naive memory
   first (linear in B).

## 8. Common mistakes

- **Softmax over the wrong axis** (queries instead of keys). Each *row* (one query) must sum to 1.
- **Masking with a large negative number in fp16** (e.g. −1e9 overflows to −inf, fine; but −1e4 can be too small
  next to large scores). Use −inf or `torch.finfo(dtype).min`, as libraries do.
- **Wrong mask offset with a KV cache**: a new query at absolute position S−1 must see all S keys; a plain
  `tril(T, T)` mask is wrong when T ≠ S (see `causal_mask(T, S)`).
- **Forgetting the transpose** `k.transpose(-2, -1)`; or forgetting to transpose/reshape heads back before `o_proj`.
- **Assuming fused kernels make attention O(n)** — they remove the n² *memory*; compute stays n².
- **Benchmarking near VRAM capacity on Windows** without checking for system-memory fallback: results become
  10–100× slower without any error. Watch dedicated vs shared GPU memory in Task Manager, or disable the fallback for
  benchmarking (NVIDIA Control Panel → Manage 3D Settings → *CUDA - Sysmem Fallback Policy* → *Prefer No Sysmem
  Fallback*; available since driver 536.40), so overflows fail loudly instead (Module 13).

## 9. Best practices

- Write shapes as comments next to every attention line; assert them in tests (`tests/test_fundamentals.py` does).
- Validate any custom attention against `F.scaled_dot_product_attention` and test causality and cache equivalence
  explicitly, as `attention.py` does.
- Upcast scores to fp32 for softmax in reference code (Qwen's eager path does: `softmax(..., dtype=torch.float32)`).
- Report prompt length with every TTFT number and context length with every decode-speed number.

## 10. Knowledge checks

1. Write scaled dot-product attention with a causal mask in PyTorch from memory, with shapes for q, k, v, scores
   and output (assume `[B, H, T, d]`).
2. Why is the dot product divided by √d? What happens to the softmax without it for d = 128?
3. In the worked example, compute the output of token 2 if the mask were removed.
4. How many FLOPs do the attention scores cost for a 2,048-token prefill in one layer of Qwen2.5-0.5B (H·d = 896)?
   And for one decode step at context 2,048?
5. A naive implementation is run at n = 16,384 with 14 heads in fp16. How big is one score matrix? Would it fit on
   a 6 GiB GPU?
6. Why does decoding at long context become slower even though attention per token is only linear in S?
7. *Implementation:* extend `attention()` with an optional `window` argument implementing sliding-window attention
   (a query sees only the last `window` keys), and test it against a manually built mask.

<details>
<summary>Answers</summary>

1. ```python
   def attn(q, k, v):                       # q,k,v: [B, H, T, d]
       T, d = q.shape[-2], q.shape[-1]
       s = q @ k.transpose(-2, -1) / d**0.5  # [B, H, T, T]
       mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
       s = s.masked_fill(~mask, float("-inf"))
       return torch.softmax(s.float(), -1).to(q.dtype) @ v   # [B, H, T, d]
   ```
2. With unit-variance entries the dot product has variance d (std √d ≈ 11.3 for d = 128); the softmax saturates to
   near one-hot, so attention ignores all but one key and gradients vanish. Dividing by √d restores unit variance.
3. Row 2 scores `[0, 0.707, 0.707]` → weights `[1, 2.028, 2.028]/5.056 = [0.198, 0.401, 0.401]` → output
   `0.198·[1,2] + 0.401·[3,4] + 0.401·[5,6] = [3.406, 4.406]` (it now uses token 3, from the future).
4. Prefill: `4 × 896 × 2048² ≈ 15.0 GFLOP` (≈ 7.5 GFLOP with a causal kernel). Decode: `4 × 896 × 2048 = 7.3 MFLOP`.
5. `14 × 16384² × 2 B = 7.0 GiB` per tensor — does not fit (and the naive path holds ~5 such tensors).
6. Each step must read the entire KV cache from memory (12 KiB × S for Qwen 0.5B, much more for bigger models), and
   decode is bandwidth-bound; as S grows the cache bytes rival and then exceed the weight bytes.
7. Build `allowed = causal & (k_pos > q_pos - window)` in `causal_mask`; test that row i has ones exactly at
   columns `max(0, i-window+1) … i`.
</details>

## References

- Vaswani et al. (2017). *Attention Is All You Need* (scaled dot-product and multi-head attention). https://arxiv.org/abs/1706.03762
- Bahdanau, Cho, Bengio (2014). *Neural Machine Translation by Jointly Learning to Align and Translate* (attention). https://arxiv.org/abs/1409.0473
- Dao et al. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* https://arxiv.org/abs/2205.14135
- Rabe & Staats (2021). *Self-attention Does Not Need O(n²) Memory.* https://arxiv.org/abs/2112.05682
- PyTorch, `torch.nn.functional.scaled_dot_product_attention`. https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
- Hugging Face, attention interface / `attn_implementation`. https://huggingface.co/docs/transformers/attention_interface
- NVIDIA developer forum, *cudaMalloc with sysmem fallback* (WDDM shared-memory placement on Windows). https://forums.developer.nvidia.com/t/cudamalloc-with-sysmem-fallback/347791

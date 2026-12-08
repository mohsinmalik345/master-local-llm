# Lesson 7.1 — Why the KV cache exists

> **Track notes:** `kv_from_scratch.py` needs only PyTorch and runs on CPU, CUDA (Windows/Linux/WSL2) and Apple MPS
> (`--device mps`). The Hugging Face parts use Qwen2.5-0.5B and run anywhere Transformers runs (slowly on CPU).
> **Prerequisites:** M01 Lesson 1.4 (autoregressive generation), M02 Lessons 2.2–2.3 (attention, GQA) and 2.5 (RoPE),
> Lesson 6.1 (the KV formula). **Effort:** 2.5 hours.

## 1. Learning objectives

1. Explain, step by step, how a decoder computes Q, K and V for each token and why the K and V of past tokens never
   change during generation.
2. Distinguish **prefill** (process the prompt, fill the cache) from **decode** (one token at a time, read the cache),
   and say which is compute-bound and which is memory-bound.
3. Implement greedy generation with and without a KV cache from scratch, prove both produce identical tokens, and
   measure the speedup — and explain why the measured speedup is far below the FLOP ratio on a GPU.
4. Count the bytes the cache adds per token and verify the count against a real tensor.

## 2. Conceptual explanation

### 2.1 Generation is a loop

A decoder-only LLM produces one token per forward pass (M01): feed tokens `x₁…x_t`, get a probability distribution
for `x_{t+1}`, pick one, append it, repeat. Done naively, step `t` runs the network over all `t` tokens again —
the prompt and everything generated so far — although only the last position's output is used.

### 2.2 What attention needs from the past

Inside every layer, each token's hidden state `h_i` is projected into three vectors (M02, Lesson 2.2):

```
q_i = W_Q · h_i        "what am I looking for?"
k_i = W_K · h_i        "what do I contain?"            (then RoPE rotates q_i and k_i by position i)
v_i = W_V · h_i        "what do I hand over if selected?"
```

and token `t` attends over all positions `j ≤ t` (causal mask):

```
out_t = Σ_{j ≤ t} softmax_j( q_t · k_j / √d ) · v_j
```

Two observations make caching possible:

1. **Causality.** Token `j`'s hidden state in layer ℓ depends only on tokens `1…j`. Adding token `t+1` later cannot
   change it. So `k_j` and `v_j` are **fixed forever** once computed (RoPE uses the absolute position `j`, which also
   does not change).
2. **Only the newest query is needed.** To predict `x_{t+2}` we need `out_{t+1}` in the last layer, which needs
   `q_{t+1}` and *all* keys and values `k_1…k_{t+1}`, `v_1…v_{t+1}`. The older queries are never used again.

So we store every `k_j`, `v_j` (per layer, per KV head) the first time we compute them, and each new step computes
Q, K, V **for the new token only**, appends its K and V, and attends over the stored ones. That store is the
**KV cache**. Queries are not cached because they are never reused.

### 2.3 Prefill and decode

```
            PREFILL (once per request)                      DECODE (once per generated token)
 prompt ──► [ forward pass over all n prompt tokens ]       new token ──► [ forward pass over 1 token ]
            • n×d matrix multiplications (big GEMMs)                      • 1×d vector-matrix products (GEMV)
            • writes K,V for n tokens into the cache                       • reads K,V of all past tokens
            • compute-bound (tensor cores busy)                            • memory-bound (weights + cache read)
            • latency metric: time to first token (TTFT)                   • latency metric: time per output token
```

Prefill turns a long prompt into a filled cache in one highly parallel pass; decode then runs once per output token,
doing a small amount of math against everything that is stored. Engines schedule the two differently (chunked
prefill, disaggregated prefill/decode — M08).

### 2.4 What the cache costs

Memory, linearly: `2 × layers × kv_heads × head_dim × bytes` per token (Lesson 6.1). For Qwen2.5-0.5B that is
12 KiB/token in BF16; for Llama-3.1-8B 128 KiB/token. The cache trades memory for compute — the central trade-off of
the next four lessons.

## 3. Internal mechanics

### 3.1 One decode step, tensor by tensor (GQA model)

For a model with hidden size `h`, `H` query heads, `H_kv` KV heads, head width `d`, at step `t` with `B` sequences:

```
x_new           [B, 1, h]                 embedding of the newest token
q = x W_Q       [B, H,    1, d]           RoPE(position t)
k = x W_K       [B, H_kv, 1, d]           RoPE(position t)
v = x W_V       [B, H_kv, 1, d]
K_cache ← cat(K_cache, k)   [B, H_kv, t, d]      ← the cache grows by one position
V_cache ← cat(V_cache, v)   [B, H_kv, t, d]
scores = q · K_cacheᵀ / √d  [B, H, 1, t]         (each group of H/H_kv query heads shares one K/V head)
out    = softmax(scores) · V_cache  [B, H, 1, d]  → reshape [B, 1, H·d] → W_O → residual → MLP
```

Without the cache, the same step recomputes `k, v` for all `t` positions (`[B, H_kv, t, d]` from a `[B, t, h]`
input) — and also the full MLP for all `t` positions, which is the larger cost.

### 3.2 Where RoPE fits

Keys are cached **after** RoPE has rotated them by their absolute position. That is why a cached prefix can only be
reused at the same positions (prefix caching works; reusing a chunk at a different offset needs re-rotation — the
"KV shifting" behind llama.cpp's `--cache-reuse`, Lesson 7.4).

### 3.3 What Transformers does

In transformers 5.25, `model.generate()` creates a `DynamicCache` (one `DynamicLayer` per decoder layer holding
`keys`/`values` tensors `[batch, kv_heads, seq, head_dim]`). Each attention layer calls `cache.update(k, v, layer_idx)`,
which concatenates and returns the full K/V. Prefill passes the whole prompt; each decode step passes one token plus
the cache (the forward keyword is now `cache=`; `past_key_values=` still works with a deprecation warning).

## 4. Mathematics

### 4.1 FLOPs with and without the cache

Let `P` be the prompt length, `N` the number of generated tokens, and `F` the matmul FLOPs to push **one** token
through all layers (≈ 2 × non-embedding parameters; for the default scratch model below ≈ 2 × 22.5 M):

```
without cache:  Σ_{t=0}^{N-1} (P + t) · F  ≈ (N·P + N²/2) · F            (quadratic in N)
with cache:     P · F  +  (N − 1) · F       ≈ (P + N) · F                (linear)
ratio           ≈ (N·P + N²/2) / (P + N)
```

For `P = 128, N = 128`: (16,384 + 8,192) / 256 = **96×** fewer FLOPs (the script prints 95.2× including attention).
For `P = 1024, N = 128`: 139,264 / 1,152 ≈ **121×**.

Attention adds `O(t·d)` per new token with the cache and `O(t²·d)` without; both are small next to the projections
at these lengths.

### 4.2 Bytes per token

```
KV bytes per token = 2 × L × H_kv × d × b
scratch model (FP32): 2 × 8 × 2 × 64 × 4 B = 8,192 B
after P + N − 1 tokens (128 + 127 = 255):   8,192 × 255 = 2,088,960 B   ← printed by the script
Qwen2.5-0.5B (BF16):  2 × 24 × 2 × 64 × 2 B = 12,288 B
```

### 4.3 Why the measured speedup is smaller than the FLOP ratio

Decode with a cache is **memory- and launch-bound**: each step runs ~10 small kernels per layer on a 1-token input,
so its time is set by kernel-launch latency (≈5–20 µs each on Windows) and weight bandwidth, not FLOPs. The no-cache
loop does more FLOPs per step but in the *same number of kernel launches*, on a GPU that was mostly idle anyway. The
speedup therefore approaches the FLOP ratio only when the recomputed work is large enough to saturate the hardware:
long prompts, wide models, or a slow device (the CPU).

## 5. Practical implementation

`code/kv_from_scratch.py` is a self-contained decoder (≈150 lines of PyTorch, random seeded weights) with the same
recipe as Qwen2/Llama: RMSNorm, RoPE, GQA attention through `F.scaled_dot_product_attention`, SwiGLU MLP, tied lm_head.
The key function:

```python
def forward(p, cfg, ids, cache=None):
    ...
        q, k = rope(q, pos, cfg.rope_theta), rope(k, pos, cfg.rope_theta)
        if cache is not None:
            if cache[i] is not None:                     # reuse past K/V, append the new ones
                k = torch.cat([cache[i][0], k], dim=2)
                v = torch.cat([cache[i][1], v], dim=2)
            cache[i] = [k, v]
        k = k.repeat_interleave(group, dim=1)            # GQA: share each K/V head
        ...
        mask = torch.ones(T, S, dtype=torch.bool).tril(diagonal=past)   # new token t sees keys 0..past+t
```

`generate_no_cache` calls `forward(p, cfg, ids)` on the whole sequence each step; `generate_with_cache` does one
prefill call and then feeds one token per step. Both are greedy; the script checks the token IDs are identical and
reports the largest logit difference.

### 5.1 CPU run

```bash
python tools/gpu_lock_run.py python modules/07-kv-cache/code/kv_from_scratch.py --device cpu --new-tokens 32 128
```

Output on the reference machine (Core Ultra 7 165H):

```
device=cpu dtype=float32  model: 8 layers, hidden 512, 8 heads / 2 KV heads, 24.6M params, prompt 128 tokens
  new | no cache s  cache s speedup | FLOP ratio | same tokens max |dlogit| |  KV bytes
   32 |      1.690    0.650    2.6x |      28.8x |        True     6.56e-06 | 1,302,528
  128 |      8.031    1.966    4.1x |      95.2x |        True     7.69e-06 | 2,088,960

KV bytes per token = 2 x 8 layers x 2 kv_heads x 64 head_dim x 4 bytes = 8,192
```

### 5.2 GPU run, small model: the cache barely helps

```bash
python tools/gpu_lock_run.py python modules/07-kv-cache/code/kv_from_scratch.py --device cuda
```

```
device=cuda dtype=float32  model: 8 layers, hidden 512, 8 heads / 2 KV heads, 24.6M params, prompt 128 tokens
  new | no cache s  cache s speedup | FLOP ratio | same tokens max |dlogit| |  KV bytes
   32 |      0.506    0.477    1.1x |      28.8x |        True     6.79e-06 | 1,302,528
  128 |      2.001    1.751    1.1x |      95.2x |        True     6.82e-06 | 2,088,960
  512 |      8.095    9.254    0.9x |     297.3x |        True     7.27e-06 | 5,234,688
```

95–297× fewer FLOPs, **no** speedup. Each step costs ≈15 ms either way: 8 layers × ~15 kernels, each a launch
of a few µs plus Python overhead, on a GPU that can multiply a 640 × 512 matrix as fast as a 1 × 512 one. At 512 new
tokens the cached version is even slower, because `torch.cat` reallocates and copies the whole cache every step
(up to 5 MiB across 16 K/V tensors), which is exactly why production caches pre-allocate (StaticCache, llama.cpp, vLLM blocks).

### 5.3 GPU run, wider model and longer prompt: the cache wins

```bash
python tools/gpu_lock_run.py python modules/07-kv-cache/code/kv_from_scratch.py --device cuda \
    --hidden 1024 --layers 16 --prompt-len 1024 --new-tokens 32 128
```

Output on the reference machine:

```
device=cuda dtype=float32  model: 16 layers, hidden 1024, 16 heads / 4 KV heads, 184.6M params, prompt 1024 tokens
  new | no cache s  cache s speedup | FLOP ratio | same tokens max |dlogit| |  KV bytes
   32 |      5.035    1.345    3.7x |      31.5x |        True     7.90e-06 | 34,570,240
  128 |     19.401    3.037    6.4x |     120.3x |        True     8.94e-06 | 37,715,968

KV bytes per token = 2 x 16 layers x 4 kv_heads x 64 head_dim x 4 bytes = 32,768
```

Now each uncached step re-processes 1,024–1,152 tokens through a 185 M-parameter model (≈0.15 s per step, compute
bound), while a cached step stays at ≈20–40 ms (launch-bound, nearly independent of context). The speedup grows with the number of generated tokens (3.7× → 6.4×)
because the uncached cost per step keeps growing while the cached cost barely moves; it would keep growing toward the
FLOP ratio for longer generations or bigger models. The cached time also includes the 1,024-token prefill (≈ one
uncached step). Outputs are identical in all runs, with logit differences < 1e-5 (FP32 rounding of different matmul
shapes).

### 5.4 The same comparison in Transformers

`generate(use_cache=False)` re-runs the full sequence each step. Lesson 7.5 measures Qwen2.5-0.5B's real cache with
`DynamicCache` at 1K–32K tokens; its size matched `12,288 × tokens` bytes exactly. Try:

```python
out = model.generate(ids, max_new_tokens=64, do_sample=False, use_cache=False)   # compare time with use_cache=True
```

## 6. Performance implications

| Quantity | Without cache | With cache |
|---|---|---|
| FLOPs to generate N tokens after a P-token prompt | ≈ (N·P + N²/2)·F | ≈ (P + N)·F |
| Extra memory | none | 2·L·H_kv·d·b per token per sequence |
| Decode step bound by | compute (grows with t) | memory bandwidth + launch latency (weights + KV read) |
| Time per output token as t grows | grows linearly (re-processing t tokens) | grows slowly (KV read grows) |
| Practicality at 32K tokens | each step = a 32K-token prefill: seconds per token | milliseconds per token |

Every production engine caches K/V. The questions are only *how much memory* (7.2), *how to shrink or share it*
(7.3), and *how each engine manages it* (7.4).

## 7. Experiments

1. Run the scratch script with `--prompt-len 512 2048` on CPU and GPU. Plot speedup vs prompt length. Where does
   the GPU speedup cross 10×?
2. Change `--dtype bfloat16`. Do the greedy tokens still match? (Batched and incremental matmuls round differently
   in BF16; small logit differences can flip an argmax between near-tied tokens. That is numerics, not a bug.)
3. Replace `torch.cat` with a pre-allocated cache tensor of `max_len` positions and an index (a mini StaticCache).
   Re-measure the 512-token GPU case.
4. In Transformers, time `generate(..., use_cache=False)` vs `True` for 64 new tokens after 1,024 prompt tokens on
   Qwen2.5-0.5B.

## 8. Common mistakes

- Caching queries (never reused) or caching K before RoPE and rotating again on read (wasted work or wrong
  positions if done inconsistently).
- Forgetting the causal mask offset when the new tokens' positions start at `past` (the `tril(diagonal=past)` above).
- Measuring GPU time without `torch.cuda.synchronize()` (the scripts use synchronised timers).
- Expecting "fewer FLOPs" to mean "proportionally faster" on a GPU: decode is launch- and bandwidth-bound.
- Believing the cache changes results: with exact arithmetic it is identical by construction; observed differences
  are floating-point rounding (≈7e-6 max logit difference in FP32 here).

## 9. Best practices

- Always generate with a cache; the only exception is debugging.
- Pre-allocate cache storage when you control the loop (avoid `cat` per step).
- Report prefill (TTFT) and decode (tokens/s) separately — they are different workloads (`llmlab.measure.time_generate`).
- Verify any custom cache against the no-cache path on a few prompts, as the script does.

## 10. Knowledge checks

1. Why are K and V of past tokens unchanged when a new token is appended, but the output of past positions would be
   unchanged too — so why do we not cache the per-layer outputs instead?
2. Why are queries not cached?
3. For P = 2,000 and N = 500, how many times more projection FLOPs does generation without cache need?
4. Why did the cached version get *slower* than the uncached one at 512 new tokens on the GPU in §5.2?
5. *Exercise:* add a `use_cache` flag to the scratch `forward()` that records the number of rows processed per step,
   and print the total for both modes (it should equal the FLOP formula's token counts).
6. *Exercise:* implement batch > 1 in `generate_with_cache` with left padding and an attention mask.

<details><summary>Answers</summary>

1. We do keep what later steps need: in each layer the only thing future tokens read from past tokens is their K
   and V. The layer outputs of past positions feed only the next layer's K/V for those same positions, which are
   already cached; storing hidden states would cost more (h per layer instead of 2·H_kv·d) and still require the
   projections.
2. A query is used only to compute its own token's attention output. Future tokens never read past queries.
3. Without: Σ(2000 + t) for t = 0..499 = 1,000,000 + 124,750 = 1,124,750 token-passes; with: 2,000 + 499 = 2,499.
   Ratio ≈ 450×.
4. Both versions are launch-bound at ≈15 ms/step, and the cached version additionally reallocates and copies the
   whole growing cache with `torch.cat` in every layer every step.
5. Count `ids.shape[1]` (no cache) or the new-token count (cache) per call and sum.
6. Pad on the left, build a `[B, 1, T, S]` boolean mask combining the causal mask with the padding mask, and offset
   RoPE positions per sequence by the number of padding tokens.
</details>

## References

- Vaswani et al., *Attention Is All You Need* (2017), https://arxiv.org/abs/1706.03762
- Pope et al., *Efficiently Scaling Transformer Inference* (2022), https://arxiv.org/abs/2211.05102
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021), https://arxiv.org/abs/2104.09864
- Hugging Face Transformers, *Caching* / *KV cache strategies*, https://huggingface.co/docs/transformers/en/kv_cache
- PyTorch, `torch.nn.functional.scaled_dot_product_attention`, https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html

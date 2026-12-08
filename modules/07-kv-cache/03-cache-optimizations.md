# Lesson 7.3 — Cache optimizations

> **Track notes:** `paged_kv.py` is pure Python (any machine). `hf_cache_demo.py` and the KV-precision measurements
> need a CUDA GPU (reference: RTX 1000 Ada 6 GiB, Windows). `torch.compile` parts are `🔒 Requires: Triton (Linux/WSL2)`.
> **Prerequisites:** Lessons 7.1–7.2, M04 (number formats), M05 Lesson 5.1 (scales, groups).
> **Effort:** 3 hours.

## 1. Learning objectives

1. Explain each family of KV-cache optimisation — **lower precision**, **pre-allocation**, **paging**, **sharing**
   (prefix caching / reuse), **bounding** (sliding windows), **eviction** (StreamingLLM, H2O, SnapKV) and
   **offloading** — what it saves, what it costs, and how mature it is.
2. Implement the bookkeeping of a paged KV cache: block tables, on-demand allocation, fork with copy-on-write,
   prefix caching with hash chains and LRU eviction.
3. Use Transformers 5.25's cache classes (`DynamicCache`, `StaticCache`, `QuantizedCache` with fp8 / quanto / hqq,
   offloading) and know which extra packages they need.
4. Read measured accuracy costs of KV quantization and decide when they are acceptable.

## 2. Conceptual explanation

The KV cache costs `bytes_per_token × tokens × sequences`. Every optimisation attacks one factor:

```
             bytes_per_token          ×        tokens held          ×      sequences / waste
     ┌────────────────────────────┐   ┌──────────────────────────┐   ┌───────────────────────────────┐
     │ FP16 → FP8/INT8 → INT4/INT2 │   │ sliding windows (SWA)     │   │ paging (no max_len reservation)│
     │ (architecture: GQA, MLA)    │   │ eviction: sinks, H2O,     │   │ prefix sharing / caching       │
     │                             │   │   SnapKV                  │   │ offload idle/old KV to CPU     │
     └────────────────────────────┘   └──────────────────────────┘   └───────────────────────────────┘
        accuracy risk: low→medium        accuracy risk: medium→high       accuracy risk: none
```

The right-hand column is free in accuracy — it only removes waste. The middle column throws information away. The
left column rounds it. Mature engines combine all three.

### 2.1 Lower precision: FP16/BF16 → FP8/INT8 → INT4/INT2

**Baseline.** Models store K/V in their activation dtype: BF16 or FP16, 2 bytes per element.

**8-bit.** FP8 E4M3 (vLLM `--kv-cache-dtype fp8`, Transformers `QuantizedCache("fp8")`) or INT8 with a scale
(llama.cpp `q8_0`: 32 values + 1 FP16 scale). Halves the cache; errors are small because K and V values have modest
dynamic range *within a block or head*. With per-tensor scales (Transformers' fp8 backend: one scale per tensor,
frozen after the first update) outliers decide the scale and small values lose resolution; finer scales (per
32-block in q8_0, per-head/per-token in some vLLM formats) are more accurate.

**4-bit and below.** llama.cpp `q4_0` (32 × 4-bit + FP16 scale = 4.5 bits), Transformers `QuantizedCache` with
quanto (2/4-bit) or HQQ (1–8-bit), research methods KIVI and KVQuant. The key empirical finding of KIVI and KVQuant:
**keys have outlier channels** (a few `head_dim` channels are consistently large, partly due to RoPE), values do not.
So keys should be quantized **per channel** (grouping along tokens) and values **per token**. Grouping keys along
tokens requires a group of tokens to exist first, hence the **residual window**: the newest `R` tokens stay in full
precision and are quantized in chunks (Transformers' `QuantizedLayer`: `residual_length=128` by default,
`q_group_size=64`). 2-bit KV with these tricks is usable for some tasks; 4-bit is the practical floor for most.

**Cost of dequantization.** Attention must turn the stored integers back into numbers. Fused kernels (llama.cpp FA
with quantized K/V, vLLM FP8 attention) do it on the fly at little cost; Transformers' quanto/HQQ path dequantizes the
whole cache into a temporary BF16 tensor every step in Python — memory saved at rest, time lost per step (measured
below).

### 2.2 Pre-allocation: dynamic vs static caches

`DynamicCache` grows by `torch.cat`: simple, but every step allocates a new tensor and copies the old one (Lesson
7.1 §5.2 showed it eating the cache's benefit on a small GPU model) and shapes change every step, which defeats CUDA
graphs and `torch.compile`. `StaticCache` allocates `[batch, kv_heads, max_cache_len, head_dim]` once and writes new
tokens at an index: fixed shapes → the whole decode step can be captured as a CUDA graph (`torch.compile(...,
mode="reduce-overhead")`), removing launch overhead. Cost: memory for the maximum length up front (like llama.cpp).

### 2.3 Paging (vLLM PagedAttention)

Reserving `max_len` per request wastes memory on every request that ends early (internal fragmentation) and on gaps
between requests (external fragmentation). The PagedAttention paper measured that earlier systems used only 20–38% of
KV memory for actual tokens. vLLM borrows virtual memory from operating systems:

```
logical view (per sequence)            block table              physical KV pool (per layer)
seq A: [t0..t15][t16..t31][t32..t37]   A: [7, 2, 9]             block 0 [..............]
seq B: [t0..t15][t16..t20]             B: [7, 4]  ← shares 7    block 2 [A t16..t31   ]
                                                                block 4 [B t16..t20 ...]
                                                                block 7 [shared prefix ] refcount 2
                                                                block 9 [A t32..t37 ...]
```

- Memory is allocated in **blocks** of `block_size` tokens (16 in vLLM on CUDA), on demand. Waste ≤ one partial block
  per sequence.
- The attention kernel follows the block table to gather K/V (that is the "PagedAttention" kernel, M08).
- Blocks have **reference counts**, so sequences can share them: parallel sampling (`n > 1`) and beam search fork a
  sequence without copying its prompt; the first write into a shared, partially filled block triggers
  **copy-on-write**.

### 2.4 Sharing: prefix caching and KV reuse

Many requests start with the same tokens: a system prompt, few-shot examples, a long document asked several
questions, an agent's tool definitions. Their K/V are identical (same tokens at the same positions — Lesson 7.1 §3.2).

- **vLLM automatic prefix caching**: each *full* block is identified by a hash of its tokens **and** the hash of the
  previous block (a hash chain, so a block's identity includes its whole prefix). A new request looks up its blocks'
  hashes; hits skip prefill entirely. Freed blocks keep their content in an LRU list until the memory is needed.
- **SGLang RadixAttention**: a radix tree over token sequences with LRU eviction; the same idea at token granularity.
- **llama.cpp**: each server slot keeps its last prompt's KV; a new request reuses the longest common prefix
  (`cache_prompt`), `--cache-reuse N` reuses shifted chunks, `-cram` keeps more prompt caches in host RAM,
  `--slot-save-path` saves them to disk.
- **Transformers**: reuse a cache object by deep-copying a prefilled prefix cache into each request (documented as
  "prefix caching" in the KV-cache guide).

Prefix caching saves **compute (TTFT)** always and **memory** when the shared blocks are referenced by several live
requests at once.

### 2.5 Bounding: sliding-window attention

If a layer only attends to the last `W` tokens, its cache never needs more than `W` entries: a ring buffer
(Transformers `DynamicSlidingWindowLayer` / `StaticSlidingWindowLayer`; llama.cpp SWA cache). Mistral-7B-v0.1 used
W = 4096 everywhere; Gemma 2/3 and gpt-oss interleave local (windowed) and global layers so information can still
travel across the whole context through the global layers. This is an **architecture** property: the model must be
trained with the window. Applying a window to a model trained with full attention is eviction (next section), not SWA.

### 2.6 Eviction: keep only the tokens that matter (research / experimental)

These methods drop KV entries of a full-attention model to fit a budget. Quality depends on the task; none is a
drop-in default in the mainstream engines as of December 2026 (some are available in research libraries such as
NVIDIA's kvpress and in specialised forks). Treat them as experimental.

| Method | Idea | What is kept | Notes |
|---|---|---|---|
| **StreamingLLM** (Xiao et al., 2023) | "attention sinks": models put large attention on the first few tokens regardless of content; evicting them collapses quality | first 4 "sink" tokens + a recent window | enables unbounded streaming generation with a fixed cache; does *not* let the model recall evicted middle content |
| **H2O** (Zhang et al., 2023) | a few "heavy-hitter" tokens receive most of the accumulated attention | heavy hitters (by cumulative attention score) + recent tokens | needs attention scores, which fused kernels like FlashAttention do not expose |
| **SnapKV** (Li et al., 2024) | each head's important prompt positions can be found from the attention of the *last* prompt tokens (an "observation window") | per head, the top positions voted by the observation window (pooled), plus the window | compresses the prompt's KV once after prefill; strong on long-context QA benchmarks in the paper |

The engineering reality: eviction trades a permanent loss of information for memory. For retrieval-heavy tasks
("find the clause on page 40") losses can be large; for summarisation and chat continuation they can be small.
Always evaluate on your task (M12).

### 2.7 Offloading KV to CPU memory

When VRAM is short but RAM is plentiful, keep KV in host memory and stream it in:

- **Transformers** `cache_implementation="offloaded"` → `DynamicCache(config, offloading=True)` in 5.25 (there is no
  separate `OffloadedCache` class in this version): each layer's K/V is moved to CPU after use and **prefetched**
  one layer ahead on a separate CUDA stream. GPU memory for KV ≈ one or two layers.
- **llama.cpp** `-nkvo` keeps the whole KV in host memory; attention for those layers then runs on the CPU or pulls
  data over PCIe every step.
- **vLLM** `--kv-offloading-size` (native or LMCache backend) offloads blocks to CPU memory, mainly to keep prefix
  caches alive beyond GPU capacity (unverified-here).

Every decode step must read the entire cache: if it lives in RAM, every step moves it over PCIe (~25 GB/s for a
Gen4 ×16 link, ~13 GB/s on the reference laptop's Gen4 ×8) instead of VRAM (134–3,350 GB/s). Offloading is a
capacity tool, not a speed tool.

## 3. Internal mechanics

### 3.1 Transformers 5.25: what is verified in the installed source

- `QuantizedCache(backend, config, nbits=None, axis_key=None, axis_value=None, q_group_size=None,
  residual_length=None)`; backends `"quanto"` (`QuantoQuantizedLayer`, raises `ImportError` asking for
  `pip install optimum-quanto`; nbits ∈ {2, 4}; axis ∈ {0, −1}), `"hqq"` (`HQQQuantizedLayer`, needs `hqq`; nbits ∈
  {1, 2, 3, 4, 8}; axis ∈ {0, 1}), `"fp8"` (`Fp8QuantizedLayer`, `torch.float8_e4m3fn`, per-tensor scale computed at
  the first update and then frozen; rejects the group-wise options). It refuses models with non-full-attention layers.
- `QuantizedLayer` keeps a full-precision residual of up to `residual_length` tokens (default 128,
  `q_group_size` 64, `nbits` 4) and re-quantizes when it overflows. Docstring: "similar to KIVI … the quantization is
  done per-channel … in contrast to what was described in the paper".
- `StaticCache(config, max_cache_len, offloading=False, offload_only_non_sliding=True)`.
- `DynamicCache(ddp_cache_data=None, config=None, offloading=False, offload_only_non_sliding=False)`.

### 3.2 The toy paged allocator

`code/paged_kv.py` implements the bookkeeping (not the GPU kernels):

```python
class PagedKVCache:
    def _allocate(self):            # free list first, else evict the LRU *cached* block, else OutOfBlocks
    def add_sequence(seq_id, prompt):   # prefix-cache lookup over full blocks (hash chain), then append the rest
    def append_token(seq_id, token):    # new block on a block boundary; copy-on-write if the last block is shared
    def fork(parent, child):            # share every block, refcount += 1
    def free_sequence(seq_id):          # refcount -= 1; cached blocks become evictable instead of free
    def slot(seq_id, pos):              # (block_table[pos // block_size], pos % block_size)
```

A full block's hash is `hash((previous_block_hash, tuple(tokens_in_block)))` — the hash chain that makes "same
tokens at the same position *after the same prefix*" the identity of a block. When a whole prompt hits, the last token
is still recomputed (`hit -= 1`), because the model needs that position's logits to sample — vLLM does the same.

## 4. Mathematics

### 4.1 Bytes per element of quantized KV

```
q8_0 (llama.cpp):  (32 × 8 + 16) / 32  = 8.5 bits  = 1.0625 B
q4_0:              (32 × 4 + 16) / 32  = 4.5 bits  = 0.5625 B
FP8 + per-tensor scale:                 ≈ 8 bits   = 1 B
HF int4, group 64, residual R:          (n − R)·(4 + scale/zero overhead ≈ 0.5–1 bit) + R·16 bits
```

Qwen2.5-0.5B at 32K tokens: FP16 384 MiB → q8_0 204 MiB → q4_0 108 MiB (measured exactly, Lesson 7.5).

### 4.2 Paging waste

Contiguous reservation: waste per request = `max_len − actual_len`; expected ≈ half of `max_len` for uniformly
distributed lengths. Paged: waste ≤ `block_size − 1` per request (expected `block_size/2`). With `max_len` 4,096 and
block 16: ~2,000 wasted token slots per request vs ~8.

### 4.3 Prefix caching savings

`k` concurrent requests sharing an `s`-token prefix: memory `s + Σ unique_i` instead of `k·s + Σ unique_i`; prefill
compute for the prefix `s` instead of `k·s`. A 2,000-token system prompt shared by 50 users of Llama-3.1-8B: 50 × 2,000
× 128 KiB = 12.2 GiB → 0.24 GiB.

### 4.4 Sliding window

`KV(n) = Σ_global 2·H_kv·d·b·n + Σ_local 2·H_kv·d·b·min(n, W)`. gpt-oss-20b (12 global, 12 local, W = 128) at 128K:
the local layers hold 0.1% of what they would without the window; total = half of the full-attention cache.

## 5. Practical implementation

### 5.1 The paged allocator

```bash
python modules/07-kv-cache/code/paged_kv.py
```

Output on the reference machine:

```
1) block tables
   A has 10 tokens -> block table [0, 1, 2]; token 9 lives at (2, 1)
2) fork + copy-on-write (parallel sampling)
   after fork: A [0, 1, 2]  B [0, 1, 2]  refcounts [2, 2, 2, 0, 0, 0, 0, 0]
   B appends a token into the shared partial block -> copy: B [0, 1, 3], copies=1
3) prefix caching
   request 0: prompt 203 tokens, prefix-cache hit 0 tokens, blocks in use 13
   request 1: prompt 202 tokens, prefix-cache hit 192 tokens, blocks in use 14
   request 2: prompt 204 tokens, prefix-cache hit 192 tokens, blocks in use 15
4) capacity simulation: random request lengths 64..max_len
   KV capacity 65536 tokens, max_len 4096, block 16
   contiguous max_len reservation: 16 concurrent requests, 63% of reserved KV memory holds real tokens
   paged blocks:                   28 concurrent requests, 99.7% of allocated KV memory holds real tokens
```

Reading it: the 200-token system prompt fills 12 full blocks (192 tokens); requests 1 and 2 reuse them and each adds
only one private block. In the capacity simulation paging fits 1.75× more concurrent requests in the same memory, and
99.7% of allocated slots hold real tokens (the PagedAttention paper reports near-zero waste in vLLM vs 20–38% useful
memory in earlier systems). The unit tests (`tests/test_kvcache.py`) check block tables, copy-on-write, prefix hits,
LRU eviction of cached blocks and failure cleanup.

### 5.2 Transformers cache classes

```bash
python tools/gpu_lock_run.py python modules/07-kv-cache/code/hf_cache_demo.py --prompt-tokens 4096
```

Output on the reference machine (Qwen2.5-0.5B-Instruct BF16, 4,096-token wikitext prompt + 64 greedy tokens;
`static` runs with `disable_compile=True` because `generate()` otherwise auto-compiles static caches and Triton is not
available on Windows — pass `--compile` on Linux):

```
Qwen/Qwen2.5-0.5B-Instruct, prompt 4096 tokens + 64 new; bf16 KV predicted 48.8 MiB

variant            | cache MiB on GPU | peak MiB | decode tok/s | ttft s | same as dynamic
dynamic            |             54.4 |    199.2 |         23.5 |  0.627 | reference
static             |             54.4 |    197.5 |         22.6 |  0.321 | yes
offloaded          |              3.0 |    145.1 |         20.7 |  0.441 | yes
quantized-fp8      |             24.4 |    167.1 |         20.2 |  0.452 | no, first diff at new token 2
quantized-quanto4  |             14.2 |    156.6 |         14.4 |  0.544 | no, first diff at new token 1
quantized-hqq4     |             14.2 |    156.6 |          9.7 |  1.259 | no, first diff at new token 1

'cache MiB on GPU' = GPU memory released when the cache object is deleted after generate().
```

Reading it:

- **dynamic / static** hold the same memory here (the static cache was sized to exactly prompt + 64 tokens). The K/V
  tensors are 48.8 MiB; the extra ≈5.6 MiB released with the object is allocator granularity and bookkeeping.
  Without `torch.compile`, static is not faster (22.6 vs 23.5 tok/s): its benefit is fixed shapes for compilation and
  CUDA graphs, which this Windows machine cannot use. (The lower TTFT of later rows is partly warm-up: the first
  variant pays one-time kernel selection.)
- **offloaded** keeps only ≈3 MiB on the GPU (one or two layers in flight) and is only 12% slower here — the cache
  is small (49 MiB per step over PCIe). For a 7B model at 32K (1.75 GiB per step) the same mechanism costs far more.
- **quantized-fp8** halves the cache (24.4 MiB) but changes the output from the 2nd token on — because of NaN
  overflow (§5.3), not ordinary rounding.
- **quanto / hqq int4** shrink the cache 3.4× (14.2 MiB including the 128-token BF16 residual and the scales) but are
  39% and 59% slower: dequantization runs as separate PyTorch ops every step. And the output diverges at the first
  token — §5.3 shows why.

### 5.3 Accuracy of quantized KV in Transformers

Project 4's `kv_experiment_hf.py --part kvdtype` prefills 1,024 wikitext tokens into each kind of cache, then scores
256 teacher-forced decode steps per window (4 windows) — every prediction reads its context from the (quantized)
cache. It reports perplexity, mean KL divergence from the BF16-cache distribution, and top-1 agreement:

```bash
python tools/gpu_lock_run.py python projects/p4-kv-cache-experiment/kv_experiment_hf.py --part kvdtype
```

Output on the reference machine (Qwen2.5-0.5B-Instruct, BF16 weights, wikitext-2 test):

```
prefix 1024 tokens in cache, then 256 teacher-forced decode steps x 4 windows
KV cache     |     PPL | mean KL vs bf16 | top-1 agree |     s
bf16         |  11.954 |         0.00000 |      100.0% |  42.4
fp8          |     nan |             nan |       16.6% |  49.6
quanto-int4  |  23.309 |         0.62807 |       62.9% |  53.1
quanto-int2  | 522.470 |         3.76603 |       17.1% |  49.2
hqq-int4     |  22.251 |         0.59187 |       65.7% |  48.5
```

What this shows — and it is not the rosy picture often quoted:

- **INT4 KV nearly doubles perplexity on this model** (11.95 → 22.3–23.3) and changes the top-1 prediction at a third
  of positions, even with the 128-token full-precision residual window. INT2 destroys it. Qwen2.5 models have very
  large key outliers (their K projections carry biases, and a few RoPE channels dominate), and a 0.5B model has
  little redundancy; the KIVI/KVQuant results on 7B+ Llama models are much milder. **Measure on your model.**
- **FP8 produced NaN.** The cause is in the installed source (`Fp8QuantizedLayer`, transformers 5.25.1): the
  per-tensor scale is computed from the *first* update (the prefill) and frozen; later keys/values are divided by it
  and cast with `.to(torch.float8_e4m3fn)` **without clamping**. Any later value larger than the prefill's maximum
  exceeds E4M3's ±448 range, and PyTorch's cast to `float8_e4m3fn` turns out-of-range values into NaN (checked:
  `torch.tensor([500., 1000.]).to(torch.float8_e4m3fn)` → `[nan, nan]`). One NaN in a key poisons every attention
  output that reads it. Treat this backend as experimental until it saturates (clamps) or uses dynamic scales;
  production FP8 KV (vLLM, TensorRT-LLM) uses calibrated or per-head/per-token scales with saturation.
- llama.cpp's block-wise formats (Lesson 7.5) behave differently: q8_0 K+V costs +1.25% perplexity, K q8_0 + V q4_0
  +1.8%, but **q4_0 keys** blow perplexity up 8×. Same conclusion from a second engine: *keys need more bits than
  values*.
- The Python dequantization path is also slower per token (s column; see §5.2 for tokens/s).

## 6. Performance implications

| Optimisation | Memory | Speed | Accuracy | Maturity |
|---|---|---|---|---|
| FP8 / q8_0 KV | ÷ 1.9–2 | + when KV-bandwidth-bound (large models, long contexts); measured − at 32K on the reference GPU (0.5B model); − if dequantized in Python | negligible–small | production (vLLM, llama.cpp, TRT-LLM) |
| INT4 / q4_0 KV | ÷ 3.6–4 | as above | model-dependent: 4-bit V ≈ +2% PPL, 4-bit K up to 8× PPL on Qwen2.5-0.5B | production in llama.cpp; HF quanto/HQQ functional but slow |
| INT2 KV | ÷ 6–8 | slow in HF | large for small models | research (KIVI) |
| StaticCache | fixed max | big decode win with compile/CUDA graphs | none | production (HF) |
| Paging | waste → ~0 | enables larger batches → throughput | none | production (vLLM, SGLang, TGI, HF paged) |
| Prefix caching | shared prefix stored once | TTFT ↓ (skips prefill) | none | production |
| Sliding window | bounded | faster at long context | architecture-defined | production (model-dependent) |
| StreamingLLM / H2O / SnapKV | bounded | faster | task-dependent loss | research / experimental |
| CPU offload | GPU KV ≈ 1–2 layers | much slower decode | none | production as capacity fallback |

## 7. Experiments

1. Change `paged_kv.py --block-size` to 1, 16, 256. How do utilisation and the size of the block tables trade off?
   (Real engines pick 16–32: big enough for efficient kernels and small tables, small enough for low waste.)
2. Extend `PagedKVCache` with `preempt(seq_id)` that frees a running sequence's blocks when `OutOfBlocks` is raised,
   and re-adds it later (vLLM's recompute preemption).
3. Run `kv_experiment_hf.py --part kvdtype --prefix 4096` (longer context in the cache). Does the KL of int4 grow?
4. Implement StreamingLLM on the scratch decoder of Lesson 7.1: keep 4 sink positions + the last `W` positions in
   each layer's cache. Compare the greedy output with full attention for `W` = 32, 128.

## 8. Common mistakes

- Quantizing keys per token like values: key outlier channels then dominate each token's scale.
- Measuring Transformers' quantized caches by speed: the Python dequantization path makes them *slower*; their benefit
  is memory at rest.
- Assuming prefix caching works across different system prompts, different chat templates, or a changed first token —
  any difference before a block invalidates it and everything after.
- Calling eviction "sliding window": a model trained with full attention is not trained to cope with a window.
- Turning on CPU KV offload to "speed up" a model that does not fit — it trades OOM for slowness.

## 9. Best practices

- Eliminate waste first (paging, prefix caching, pre-allocation): zero accuracy cost.
- Then reduce precision: 8-bit KV is the default choice when memory-bound; go to 4-bit only after measuring KL /
  task accuracy on your workload (Lesson 7.5 shows how).
- Keep K at higher precision than V if your engine allows separate types and quality matters (keys carry the
  outliers; e.g. llama.cpp `-ctk q8_0 -ctv q4_0`, if your build has the kernel for that pair).
- Use eviction only for streaming/chat continuation workloads and only after a task-level evaluation.

## 10. Knowledge checks

1. Why do KV quantization methods quantize keys per channel and values per token?
2. What does the residual window in Transformers' `QuantizedCache` do, and why is it needed?
3. In vLLM, why does a block's hash include the previous block's hash?
4. What is the difference between StreamingLLM and a model with sliding-window attention?
5. A 3,000-token document is shared by 20 concurrent questions on Qwen2.5-7B (56 KiB/token, FP16). Memory with and
   without prefix sharing?
6. *Exercise:* add `stats()` to `PagedKVCache` returning used blocks, cached-evictable blocks and free blocks, and
   assert their sum equals `num_blocks` after every operation in the tests.

<details><summary>Answers</summary>

1. Keys have a few channels (dimensions of `head_dim`) with consistently large magnitude; a per-channel scale isolates
   them. Values have no such channel structure, and attention mixes values per token, so per-token scales bound each
   token's error.
2. The newest `residual_length` tokens stay in full precision; when the residual buffer overflows, it is quantized and
   appended to the quantized store. Per-channel quantization of keys needs a group of tokens along the sequence axis,
   and the most recent tokens (which attention often weighs heavily) stay exact.
3. So that a block is reused only when *everything before it* is identical too: K/V of a token depend on all previous
   tokens, not just on the tokens inside the block.
4. StreamingLLM evicts entries from a full-attention model's cache, keeping sink tokens + a recent window to stay
   stable; the model was not trained for it and cannot use evicted content. An SWA model was trained to attend only
   within the window (often interleaved with global layers), so the bounded cache is lossless by design.
5. Without: 20 × 3,000 × 56 KiB = 3.2 GiB. With: 3,000 × 56 KiB = 0.16 GiB (+ each question's own tokens).
6. Count `ref > 0`, `len(evictable)`, `len(free)`; the three sets are disjoint and cover all blocks.
</details>

## References

- Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention* (2023), https://arxiv.org/abs/2309.06180
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention), https://arxiv.org/abs/2312.07104
- Liu et al., *KIVI* (2024), https://arxiv.org/abs/2402.02750
- Hooper et al., *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization* (2024), https://arxiv.org/abs/2401.18079
- Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (2023), https://arxiv.org/abs/2309.17453
- Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of LLMs* (2023), https://arxiv.org/abs/2306.14048
- Li et al., *SnapKV: LLM Knows What You are Looking for Before Generation* (2024), https://arxiv.org/abs/2404.14469
- Jiang et al., *Mistral 7B* (sliding-window attention), https://arxiv.org/abs/2310.06825
- Hugging Face, *KV cache strategies*, https://huggingface.co/docs/transformers/en/kv_cache
- vLLM, *Automatic prefix caching*, https://docs.vllm.ai/en/latest/design/prefix_caching.html
- NVIDIA kvpress (KV compression research library), https://github.com/NVIDIA/kvpress

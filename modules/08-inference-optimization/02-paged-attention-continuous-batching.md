# Lesson 8.2 — PagedAttention, continuous batching, chunked prefill

> **Track notes:** The simulator and the paged-KV demo are pure Python/PyTorch-CPU and run on every track. The Hugging
> Face comparison (`hf_batching_compare.py`) and `llama-batched-bench` need a GPU (NVIDIA Windows/Linux; llama.cpp also
> runs on Apple Metal and CPU — drop `-ngl 99` on CPU). vLLM/SGLang commands are 🔒 Requires: Linux or WSL2 + NVIDIA GPU
> with ≥ 8 GB (vLLM is not installed on the reference machine; its flags are quoted from the vLLM 0.34 docs and marked
> *unverified-here*). **Prerequisites:** 7.1–7.4 (KV cache and engines), 8.1, 3.4 (why decode is bandwidth-bound).
> **Effort:** 3–4 hours.

## 1. Learning objectives

1. Explain why naive KV-cache allocation wastes most of the GPU memory a server has, with numbers.
2. Describe PagedAttention: blocks, block tables, reference counts, copy-on-write — and implement a toy version.
3. Explain **static** vs **continuous** (iteration-level) batching and predict their throughput and latency.
4. Explain **chunked prefill** and why it improves inter-token latency of *other* users.
5. Explain **prefix caching** (vLLM automatic prefix caching, SGLang RadixAttention, llama.cpp slot reuse).
6. Use a simulator and two real engines (Transformers `generate_batch`, `llama-batched-bench`) to measure the effects.

## 2. Conceptual explanation

### 2.1 Serving is a memory-management problem

Lesson 3.4 showed that one decode step must read every weight once. For Qwen2.5-0.5B in bf16 that is ~0.99 GB; at
~165 GB/s it takes ≥ 6 ms whether the step produces 1 token or 64 tokens (one per sequence in the batch). **Batching
is how you amortise the weight read**: 64 sequences per step means 64× more tokens for (almost) the same time, until
the step becomes compute-bound (Module 13 finds that point: ~100 tokens per step on the reference GPU).

But every sequence in the batch needs its own KV cache (Lesson 7.2). For Qwen2.5-0.5B that is 12 KiB per token
(2 × 24 layers × 2 KV heads × 64 dims × 2 bytes); for Llama-3.1-8B 128 KiB per token. The number of sequences you can
batch is `KV memory available / KV per sequence`. So *how* you allocate KV memory decides your throughput.

### 2.2 The problem with contiguous KV allocation

Before 2023 most servers (FasterTransformer, early TGI, HF `generate`) allocated each request's KV cache as one
contiguous tensor of `max_length` tokens, because the output length is unknown in advance. Three kinds of waste
follow (Kwon et al. 2023 measured 60–80 % of KV memory wasted in such systems):

```
request A (prompt 300, will generate 50, reserved 2048):
|███████████ used 350 ███████████|░░░░░░░░░░░░░░░░ reserved, never used 1698 ░░░░░░░░░░░░░░░░|
request B (prompt 1500, generating; reserved 2048):
|██████████████████████████████ used 1600 ██████████████████████████████|▒▒▒ not yet used 448 ▒▒▒|
free space between allocations that is too small for a new 2048 reservation:  ▓▓ external fragmentation ▓▓
```

- **Reservation waste**: memory held for tokens that may never be generated.
- **Internal fragmentation**: inside an allocation, unused tail.
- **External fragmentation**: free memory split into holes too small for a new contiguous reservation.

### 2.3 PagedAttention: virtual memory for the KV cache

vLLM's PagedAttention (Kwon et al., SOSP 2023) borrows the operating-system idea of paging:

- KV memory is one big pool of fixed-size **blocks** (vLLM default: 16 tokens per block per layer).
- Each sequence has a **block table**: logical block *i* of the sequence → physical block number in the pool.
- A new block is allocated only when the previous one is full. Waste per sequence is < 1 block (< 16 tokens).
- The attention kernel reads K and V *through* the block table (gather by index inside the kernel), so blocks need
  not be contiguous.
- Blocks have **reference counts**, so several sequences can share blocks (parallel sampling, beam search, common
  prefixes). Writing into a shared block triggers **copy-on-write**.

Result reported by the paper: < 4 % KV waste and 2–4× throughput over the previous state of the art at the same
latency. Every serious engine now does some form of this: vLLM, SGLang, TensorRT-LLM ("paged KV cache"), TGI,
llama.cpp (a unified KV buffer with per-sequence cells rather than OS-style pages, see Lesson 7.4) and, since 2025,
Transformers' own continuous-batching path (`generate_batch`, `attn_implementation="paged|..."`).

### 2.4 Static vs continuous batching

**Static batching** (what `model.generate(batch)` does): take B requests, pad them to the same length, run until
*all* are finished, return them together.

```
time →     step: 1 2 3 4 5 6 7 8 9 10 11 12
request 1  P ████ done ·  ·  ·  ·  ·  ·  ·        ← slot idle (padding) until the batch ends
request 2  P ██████████████████████████ done
request 3  P ██████ done ·  ·  ·  ·  ·  ·  ·
request 4 waits in the queue ............... P ████...  ← can only start after request 2 finishes
```

**Continuous batching** (Orca, Yu et al. OSDI 2022; "iteration-level scheduling"): the scheduler runs *every step*.
Finished sequences leave immediately; waiting requests join immediately if KV memory allows.

```
time →     step: 1 2 3 4 5 6 7 8 9 10 11 12
request 1  P ████ done
request 2  P ██████████████████████████ done
request 3  P ██████ done
request 4         P ██████████ done            ← joined at step 4, when request 1 left
request 5               P ████████████ ...
```

A "step" now mixes sequences at different positions: some are being prefilled, others decode their 57th token.
Linear layers do not care (they see a flat list of tokens); attention does, which is why continuous batching needs an
attention kernel that handles **ragged** batches — varying lengths, no padding — and a paged KV cache.

### 2.5 Chunked prefill

A new 4,000-token prompt joining a running batch would make that step a long prefill (tens to hundreds of ms); every
user currently streaming tokens sees a stall — an inter-token-latency spike. **Chunked prefill** (Sarathi, Agrawal et
al. 2023; Sarathi-Serve 2024) caps the tokens per step (a *token budget*, e.g. 512–8192) and splits long prompts into
chunks processed over several steps, *piggybacking* decodes of other sequences in the same step. Effects:

- bounds step time → bounds inter-token latency (ITL) for everyone else;
- keeps steps in a GPU-efficient regime (a prefill chunk raises the arithmetic intensity of a decode-heavy step);
- costs a little TTFT for the long prompt itself (its prefill is spread over several steps).

vLLM V1 enables it by default (`--max-num-batched-tokens` sets the budget, unverified-here); llama.cpp's
`-b/--batch-size` (logical) and `-ub/--ubatch-size` (physical, default 512) split prompt processing into micro-batches
in the same spirit.

### 2.6 Prefix caching

Many requests share a prefix: a system prompt, a few-shot template, a long document asked several questions, a chat
history. Its KV values are identical every time (KV depends only on the tokens *up to* that position). **Prefix
caching** keeps those blocks and reuses them:

- **vLLM automatic prefix caching**: each *full* block is identified by a hash of (parent-block hash, the block's
  tokens); a new request looks up its blocks hash by hash. Freed blocks stay cached (LRU-evicted) until memory is
  needed. On by default in vLLM V1.
- **SGLang RadixAttention** (Zheng et al. 2023): a radix tree over token sequences, with cache-aware scheduling that
  orders requests to maximise hits.
- **llama.cpp server**: each slot keeps its last prompt's KV; `--cache-reuse N` reuses matching chunks even after an
  edit via KV shifting, and `--cache-ram` sets a host-RAM prompt cache (checked in `llama-server --help`, b12952).
- **Ollama** keeps the KV cache of the previous conversation turn per loaded model, so chat follow-ups skip re-prefill.

Prefix caching improves TTFT (skips prefill of cached tokens) and throughput (less compute) — only when prefixes
actually repeat, and only at block granularity.

## 3. Internal mechanics

### 3.1 Block pool layout

```
K pool: [num_blocks, block_size, kv_heads, head_dim]   (per layer; vLLM's real layout differs in detail)
V pool: same

seq A  block table: [ 7, 8, 9, 10, 3 ]     tokens 0..67   (blocks 7-10 hold the 64-token system prompt)
seq B  block table: [ 7, 8, 9, 10, 12 ]    shares 7-10 (refcount 2), own last block 12
free list: [ 0, 1, 2, 4, 5, 6, 11, 13, ... ]
```

Our demo, [`code/paged_kv.py`](code/paged_kv.py), implements exactly this: `BlockPool` (pool tensors, free list,
refcounts, a prefix hash index), `Sequence.append` (allocate on block boundary, publish a full block's hash),
`Sequence.adopt_prefix` (reuse matching full blocks), and `Sequence.gather` (read through the table). A real paged
attention kernel never gathers into a contiguous copy; it loads each block's tile straight from the pool inside the
FlashAttention-style loop of Lesson 8.1.

### 3.2 A continuous-batching scheduler step

```
every step:
  1. retire finished sequences (EOS / max tokens) → free their blocks
  2. admit waiting requests while (running < max_num_seqs) and (free blocks ≥ blocks needed)
  3. if a running sequence needs a block and none is free → PREEMPT the newest sequence
        (vLLM V1: drop its KV and recompute later; older engines could also swap KV to CPU)
  4. build the step: all decodes (1 token each) + prefill chunks up to the token budget
  5. one forward pass over the flat token list; sample; append tokens; stream them out
```

Step 3 is the price of not reserving memory: if you admit too greedily, sequences grow, the pool runs dry, and
preempted work is recomputed. Our simulator reproduces this ("preemption storm") below.

### 3.3 What one mixed step looks like to the GPU

```
flat batch of 37 tokens:  [ seqA dec | seqB dec | seqC dec | seqD prefill chunk (32 tokens) | seqE dec ]
 linear layers: one GEMM with M = 37 rows        ← weights read once for 37 tokens
 attention: per-sequence, ragged: seqD attends causally within its chunk + its cached blocks,
            seqA..E (decode) attend 1 query to their own blocks   ← varlen / paged kernel
```

## 4. Mathematics

### 4.1 How many sequences fit

Variables: `M_kv` bytes available for KV, `k` KV bytes per token, `L_i` tokens of sequence `i`, `S` block size,
`L_max` reservation length.

- contiguous: `n_seqs = ⌊M_kv / (k · L_max)⌋`
- paged: `Σ_i ⌈L_i / S⌉ · S · k ≤ M_kv` → `n_seqs ≈ M_kv / (k · (L̄ + S/2))`

**Worked example (Llama-3.1-8B, fp16 KV, 128 KiB/token, a 24 GiB GPU with 16 GiB weights → ~6 GiB for KV, L_max = 8192,
average live length L̄ = 1,000):**

- contiguous: `6 GiB / (128 KiB × 8192) = 6 GiB / 1 GiB = 6` sequences;
- paged (S = 16): `6 GiB / (128 KiB × 1008) ≈ 48` sequences — 8× more, so ~8× decode throughput while still
  memory-bandwidth-bound.

### 4.2 Waste

Paged waste per sequence ≤ `(S − 1)·k`, on average `S/2 · k`. Our demo with 32 sequences of random lengths 50–1500:

```
32 live sequences, 25029 tokens: paged uses 25264 slots (0.9% waste),
contiguous max_len=2048 reservation uses 65536 (61.8% waste)
```

The 61.8 % is inside the 60–80 % range Kwon et al. measured on real systems.

### 4.3 Step-time model for batching

The simulator uses this per-step cost (all milliseconds):

```
t_step = t_overhead + t_weights + a·(prefill tokens) + b·(decoding sequences) + c·(KV tokens read)/1000
```

with `t_weights = weight bytes / bandwidth`. Defaults for Qwen2.5-0.5B bf16 on the reference GPU:
`t_weights = 0.99 GB / 134 GB/s = 7.4 ms`, `a = 0.05 ms/token` (2 × 0.49 GFLOP per token at ~20 TFLOP/s),
`b = 0.05 ms`, `c = 0.09 ms per 1,000 cached tokens` (12 KiB/token at 134 GB/s), `t_overhead = 2 ms`.
These are a *model* (heuristic), not measurements; Module 13 shows how to measure your own.

Decode throughput of a batch of `B` sequences: `B / t_step(B)`. With the defaults, `B = 1`: 1 / 9.45 ms = 106 tok/s;
`B = 16`: 16 / 10.2 ms = 1,570 tok/s, *before* KV reads. Batching is ~15× more throughput for an 8 % slower step —
the whole economic case for servers.

### 4.4 Little's law, for the queue

Average requests in the system `L = λ · W` (arrival rate × average time in system). If requests arrive at λ = 8/s and
each takes W = 5 s end-to-end, 40 requests are in flight on average — more than a static batch of 16 can hold, so the
queue grows without bound. This is why the static-batching rows below explode at 8 req/s.

## 5. Practical implementation

### 5.1 The paged KV cache

```bash
python modules/08-inference-optimization/code/paged_kv.py
```

Output on the reference machine (CPU):

```text
100 tokens -> block table [0, 1, 2, 3, 4, 5, 6] (7 blocks of 16); max|paged-contiguous| = 0.0e+00
32 live sequences, 25029 tokens: paged uses 25264 slots (0.9% waste), contiguous max_len=2048 reservation uses 65536 (61.8% waste)
prefix cache: request B reused 64 of 67 prompt tokens (shared blocks [7, 8, 9, 10]), allocated only 1 new block(s)
after A finishes, shared blocks survive with refcount [1, 1, 1, 1]
```

Attention through the block table is bit-identical to contiguous attention (difference 0.0), the 64-token system
prompt is shared by request B (4 blocks of 16 reused, so its prefill only needs the 3 new tokens), and freeing A does
not free blocks B still uses. (Our toy frees a block when its refcount hits 0; vLLM keeps such blocks as evictable cache.)

### 5.2 The batching simulator

[`code/batching_simulator.py`](code/batching_simulator.py) generates 200 requests with Poisson arrivals, prompts of
32–1024 tokens and outputs of 16–384 tokens, and serves them five ways: static batching (B = 16), continuous batching
(max 16 sequences), continuous + chunked prefill (budget 512 tokens/step), and continuous with a 16,384-token KV pool
under contiguous max-length reservation (`kv=reserve`, 2048 per request) vs paged allocation (`kv=paged`, up to 64
sequences).

```bash
python modules/08-inference-optimization/code/batching_simulator.py
```

Output on the reference machine (pure Python, 1.8 s):

```text
cost model: Cost(overhead_ms=2.0, weight_read_ms=7.4, prefill_ms_per_tok=0.05, decode_ms_per_seq=0.05, kv_ms_per_1k=0.09)

=== 200 requests, Poisson 2.0/s, prompt 32-1024, output 16-384 tokens ===
policy                                     tok/s  TTFT p50  TTFT p95  ITL p50  ITL p99   E2E p95  peak preempt
static b=16                                  383      2541      4652     10.6     11.3      8669    16       0
continuous max=16                            394        43        64     10.0     34.6      4018    11       0
continuous max=16 chunk=512                  394        53        75     10.0     35.1      4028    11       0
continuous max=64 chunk=512 kv=reserve       394        53       109     10.0     35.1      4050     8       0
continuous max=64 chunk=512 kv=paged         394        53        75     10.0     35.1      4028    11       0

=== 200 requests, Poisson 8.0/s, prompt 32-1024, output 16-384 tokens ===
policy                                     tok/s  TTFT p50  TTFT p95  ITL p50  ITL p99   E2E p95  peak preempt
static b=16                                  613     20669     37322     11.8     12.2     41152    16       0
continuous max=16                           1134      4577      7555     11.2     54.7     11177    16       0
continuous max=16 chunk=512                 1132      4614      7632     11.2     36.0     11253    16       0
continuous max=64 chunk=512 kv=reserve       689     17053     30050     10.3     35.4     32692     8       0
continuous max=64 chunk=512 kv=paged        1273      1968      3496     12.1     36.4      8594    50     915

=== 200 requests, Poisson 32.0/s, prompt 32-1024, output 16-384 tokens ===
policy                                     tok/s  TTFT p50  TTFT p95  ITL p50  ITL p99   E2E p95  peak preempt
static b=16                                  609     31190     54876     11.8     12.2     59300    16       0
continuous max=16                           1167     13188     25257     11.2     55.6     28040    16       0
continuous max=16 chunk=512                 1164     13250     25363     11.2     36.0     28123    16       0
continuous max=64 chunk=512 kv=reserve       693     26502     48379     10.3     35.4     51133     8       0
continuous max=64 chunk=512 kv=paged        1305     10859     21254     12.1     36.4     24379    64    2077
```

(All times in ms; tok/s = generated tokens per second of wall time.) Reading it row by row:

1. **Light load (2 req/s)**: the GPU is idle most of the time, so throughput is set by the arrival rate (~394 tok/s ≈
   2 req/s × 200 tokens) for every policy. Static batching still hurts *latency*: TTFT p50 is 2.5 s (a request waits
   for the current batch to finish) vs 43 ms continuous, and E2E p95 doubles because results return only when the
   batch's longest answer ends.
2. **Saturated (8 and 32 req/s)**: continuous batching nearly doubles throughput (613 → 1,134 tok/s): no slot idles
   behind a long neighbour. TTFT is still seconds because the queue is long (Little's law, §4.4) — more throughput,
   not magic.
3. **Chunked prefill** leaves throughput unchanged and cuts **ITL p99 from 54.7 to 36.0 ms**: a 1,000-token prompt no
   longer freezes other streams for one 60 ms step. Its own TTFT rises slightly (53 vs 43 ms at light load).
4. **Paged vs reserve** at the same 16K-token KV pool: reservation fits only 8 sequences (16384 / 2048) and throughput
   collapses to 689 tok/s; paged admits up to 50–64 and reaches the highest throughput (1,273–1,305 tok/s) and the
   best TTFT — **but** with 915–2,077 preemptions: it admitted sequences that later outgrew the pool and had to be
   recomputed. Real schedulers add a watermark (keep some free blocks) and cap `max_num_seqs` to limit this.
5. **ITL p50 rises with batch size** (10.0 → 12.1 ms): each step reads more KV and does more per-sequence work. Bigger
   batches trade per-user speed for total throughput — the central trade-off of serving.

### 5.3 Real engine 1: Transformers `generate_batch` vs `generate`

Transformers 5.x ships continuous batching: `model.generate_batch(list_of_token_id_lists, generation_config=...)`
(verified in the installed `generation/continuous_batching/continuous_api.py`), which uses a paged cache and a
per-step scheduler. [`code/hf_batching_compare.py`](code/hf_batching_compare.py) serves 32 chat prompts whose
natural answers range from one word to a paragraph, three ways.

```bash
python tools/gpu_lock_run.py python modules/08-inference-optimization/code/hf_batching_compare.py
```

Output on the reference machine (Qwen2.5-0.5B-Instruct, bf16, greedy, max_new_tokens = 128):

```text
model=Qwen/Qwen2.5-0.5B-Instruct prompts=32 max_new_tokens=128 greedy bf16
mode                            wall s useful tok computed tok useful tok/s
sequential (b=1)                 89.72       2012         2012         22.4
static (b=16)                    10.66       1944         4096        182.4
continuous (generate_batch)       6.64       1715         1715        258.1
```

- **Batching at all** is the big step: 22 → 182 tok/s (8×). At batch 1 every step reads all weights for one token.
- **Static batching computed 4,096 tokens to deliver 1,944 useful ones** (`computed` = rows × steps): each batch ran
  until its longest answer hit 128 tokens, and finished rows kept being processed as padding. 53 % of the decode work
  was wasted.
- **Continuous batching** (`generate_batch`) finished in 6.6 s: 1.4× the static throughput on the same GPU and model,
  with zero padding work.
- The *useful-token* counts differ (2,012 / 1,944 / 1,715) even though all runs are greedy. Batched and paged kernels
  sum in a different order than batch-1 kernels, bf16 rounding differs, and a near-tie between two tokens can flip,
  after which the continuation diverges (and may end earlier or later). Greedy is deterministic *per configuration*,
  not across batch shapes. When you compare engines, compare tokens/s **and** check output quality, not token counts.

### 5.4 Real engine 2: llama.cpp parallel decoding

`llama-batched-bench` (in the llama.cpp release) processes `npl` parallel sequences, each with `npp` prompt tokens
and `ntg` generated tokens, sharing one model and a unified KV buffer — the same mechanism `llama-server -np N` uses
for concurrent users.

```bash
python tools/gpu_lock_run.py ~/llm-lab/llama.cpp/llama-batched-bench.exe \
  -m ~/llm-lab/models/gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf -c 16384 -b 2048 -ub 512 \
  -npp 128 -ntg 64 -npl 1,2,4,8,16,32,64 -ngl 99 -fa on
```

Output on the reference machine (llama.cpp b12952, CUDA, Qwen2.5-0.5B-Instruct Q4_K_M, flash attention on):

```text
|    PP |     TG |    B |   N_KV |   T_PP s | S_PP t/s |   T_TG s | S_TG t/s |      T s |    S t/s |
|-------|--------|------|--------|----------|----------|----------|----------|----------|----------|
|   128 |     64 |    1 |    192 |    0.036 |  3529.09 |    0.283 |   225.96 |    0.320 |   600.92 |
|   128 |     64 |    2 |    384 |    0.025 | 10148.26 |    0.325 |   394.01 |    0.350 |  1096.85 |
|   128 |     64 |    4 |    768 |    0.046 | 11242.37 |    0.434 |   590.43 |    0.479 |  1602.93 |
|   128 |     64 |    8 |   1536 |    0.078 | 13143.88 |    0.554 |   924.55 |    0.632 |  2431.56 |
|   128 |     64 |   16 |   3072 |    0.152 | 13487.08 |    0.494 |  2072.20 |    0.646 |  4755.34 |
|   128 |     64 |   32 |   6144 |    0.294 | 13954.90 |    0.676 |  3028.94 |    0.970 |  6336.23 |
|   128 |     64 |   64 |  12288 |    0.604 | 13563.45 |    1.085 |  3775.83 |    1.689 |  7276.30 |
```

Columns: `B` parallel sequences, `S_TG t/s` aggregate decode tokens/s, `S_PP t/s` prompt tokens/s. Decode
throughput grows **16.7×** from B = 1 (226 tok/s) to B = 64 (3,776 tok/s) while the time for 64 decode steps only
grows from 0.28 s to 1.09 s: per-sequence speed falls from 226 to 59 tok/s. That is the serving trade-off in one
table — and it is what continuous batching lets a server exploit as users come and go. Prompt processing saturates at
~13,500 tok/s from B = 8 on: prefill is already compute-bound (Module 13). (The B = 16 row decoding faster than B = 8
is a real measurement; kernel selection changes with batch shape — one more reason to measure rather than
interpolate.) Compare the same model in Transformers: 22 tok/s at batch 1 versus 226 here, a 10× gap. Only ~2× of
it is the smaller Q4_K_M file (0.49 GB vs 0.99 GB of weights to read per token); the rest is per-token Python and
kernel-launch overhead in eager PyTorch (Lessons 8.3 and 13.3).

### 5.5 The same knobs in production engines

| Concept | vLLM (0.34 docs, unverified-here) | llama.cpp server (b12952, verified `--help`) | Transformers 5.25 |
|---|---|---|---|
| max concurrent sequences | `--max-num-seqs` | `-np/--parallel N` | `ContinuousBatchingConfig` |
| token budget per step (chunked prefill) | `--max-num-batched-tokens` | `-b` (logical), `-ub` (physical) | `ContinuousBatchingConfig` |
| KV pool size | `--gpu-memory-utilization`, `--max-model-len` | `-c/--ctx-size` (total over slots), `-kvu` unified | `num_blocks`/memory fraction in the CB config |
| block size | `--block-size` (default 16) | n/a (cell-based) | CB config |
| prefix caching | `--enable-prefix-caching` (default on in V1) | `--cache-reuse N`, `--cache-ram MiB`, per-slot prompt cache | — |
| continuous batching | always | `-cb/--cont-batching` (default on) | `generate_batch` / `transformers serve` |

## 6. Performance implications

| Technique | Throughput | TTFT | ITL | VRAM | Depends on |
|---|---|---|---|---|---|
| Paged KV | ↑↑ (more sequences fit) | ↓ under load (shorter queue) | ≈ (slight kernel cost for indirection) | same pool, far less waste | output-length variance; KV-bound workloads |
| Continuous batching | ↑ 1.5–3× vs static at saturation (simulator: 1.9×) | ↓↓ (no waiting for a batch) | ↑ slightly with batch size | needs paged/ragged KV | load: no gain when the GPU is idle |
| Chunked prefill | ≈ (± few %) | ↑ slightly for long prompts | ↓ tail (p99) a lot | ≈ (smaller activation peak) | mix of long prompts + streaming users |
| Prefix caching | ↑ if prefixes repeat | ↓↓ for cached prefix | ≈ | holds cached blocks | hit rate; block granularity |

Batch size 1 on a laptop (a single user) gets **nothing** from continuous batching or paging, apart from prefix caching
in multi-turn chat. These are *server* techniques.

## 7. Experiments

1. **Find the saturation point.** `batching_simulator.py --rates 2 4 6 8 10 12`. At what rate does static batching's
   TTFT explode? Continuous? Relate to Little's law.
2. **Token budget sweep.** `--chunk 128`, `256`, `2048`, `8192`. Plot ITL p99 and TTFT p50 vs budget. Where is the knee?
3. **Calibrate the cost model.** Use the decode tok/s at batch 1 and 16 from `llama-batched-bench` (§5.4) to fit
   `--weight-read-ms` and `--decode-ms-per-seq`; rerun the simulator and compare its batch-16 throughput with the
   real engine.
4. **Preemption control.** Add a `watermark` (fraction of free blocks kept in reserve) to `simulate_continuous` admission
   and find the value that minimises E2E p95 at 32 req/s.
5. **Prefix hit rate.** Modify `paged_kv.py` so 100 requests share a 512-token system prompt; count blocks used with
   and without `adopt_prefix`.
6. **llama.cpp server** (any track): `llama-server -m qwen2.5-0.5b-instruct-q4_k_m.gguf -np 4 -c 8192 -ngl 99` then
   send 4 concurrent requests (e.g. Python `httpx` with threads to `/v1/chat/completions`) and compare total time
   with `-np 1`.

## 8. Common mistakes

- **Using `model.generate(batch)` as a server.** It is static batching: one long answer holds the whole batch.
- **Sizing `-c` in llama-server without dividing by slots.** With `-np 4 -c 8192` (non-unified KV), each slot gets
  2048 tokens of context.
- **Benchmarking a server with one client.** Continuous batching only shows up under concurrent load; use a load
  generator with an arrival process (Module 15).
- **Reporting only throughput.** Continuous batching with a huge `max_num_seqs` maximises tokens/s and ruins ITL;
  always report TTFT and ITL percentiles too.
- **Expecting prefix caching to help with a timestamp in the system prompt.** One changed token early in the
  prompt invalidates every block after it.
- **Ignoring preemption counters.** vLLM logs preemptions; a steady stream means KV is over-committed.

## 9. Best practices

- For multi-user serving, use an engine with paged KV + continuous batching (vLLM, SGLang, TGI, llama-server,
  Ollama ≥ parallel mode); never hand-roll it on `generate()`.
- Size KV memory first (Module 6), then set max concurrent sequences so the *steady-state* KV demand fits.
- Enable chunked prefill when long prompts and streaming users mix; tune the token budget on ITL p99.
- Put shared content (system prompt, tools, documents) at the **start** of the prompt, byte-identical across
  requests, to maximise prefix-cache hits.
- Measure with realistic length distributions; the gains of continuous batching scale with output-length variance.

## 10. Knowledge checks

1. Llama-3.1-8B fp16 KV, 4 GiB free for KV: how many 4,096-token contiguous reservations fit? How many sequences of
   average live length 600 fit with 16-token pages?
2. Why can't static batching start a new request when one sequence in the batch finishes?
3. What does chunked prefill improve, and for whom? What does it cost?
4. Two requests share a 1,000-token system prompt and the block size is 16. How many tokens of the second prompt are
   served from the prefix cache?
5. In the simulator, `kv=paged` had the highest throughput but thousands of preemptions. Explain both facts.
6. *Implementation:* add copy-on-write to `paged_kv.py`: when `append` targets a block with refcount > 1, allocate a
   new block, copy the old contents, decrement the old refcount, and update the table.

<details>
<summary>Answers</summary>

1. KV per token 128 KiB → 4,096 tokens = 512 MiB → 8 reservations. Paged: 4 GiB / (128 KiB × (600 + 8)) ≈ 53.
2. The batch is one padded tensor processed by one `generate()` loop; its shape is fixed at the start, and the call
   returns only when every row is finished (or hits max tokens).
3. It bounds the per-step work, so streaming users' inter-token latency (especially p99) stays low when long prompts
   arrive. Cost: the long prompt's own TTFT rises slightly (its prefill spans several steps) and there is a little
   scheduling overhead.
4. Only full blocks are cached: ⌊1000 / 16⌋ × 16 = 992 tokens; the last 8 system-prompt tokens plus the user text are
   prefilled.
5. Paged allocation admits sequences based on their *current* size, so many more run concurrently → more tokens per
   weight read → more throughput. As they grow, the pool runs out and the newest are preempted and recomputed; that
   wasted compute is what a watermark/admission control limits.
6. In `append`, before writing: `if pool.ref[b] > 1: nb = pool.alloc(); pool.k[nb] = pool.k[b]; pool.v[nb] = pool.v[b];
   pool.ref[b] -= 1; self.table[-1] = nb; b = nb`.

</details>

## References

- Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP 2023).
  https://arxiv.org/abs/2309.06180
- Yu et al. *Orca: A Distributed Serving System for Transformer-Based Generative Models* (OSDI 2022).
  https://www.usenix.org/conference/osdi22/presentation/yu
- Agrawal et al. *SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills*, 2023.
  https://arxiv.org/abs/2308.16369
- Agrawal et al. *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve* (OSDI 2024).
  https://arxiv.org/abs/2403.02310
- Zheng et al. *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention), 2023.
  https://arxiv.org/abs/2312.07104
- vLLM docs: automatic prefix caching https://docs.vllm.ai/en/stable/features/automatic_prefix_caching.html ;
  engine arguments https://docs.vllm.ai/en/stable/configuration/engine_args.html
- llama.cpp server README: https://github.com/ggml-org/llama.cpp/tree/master/tools/server
- Hugging Face Transformers, continuous batching: https://huggingface.co/docs/transformers/main/en/continuous_batching

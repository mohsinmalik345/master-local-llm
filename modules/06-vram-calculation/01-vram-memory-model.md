# Lesson 6.1 — The VRAM memory model

> **Track notes:** The arithmetic and `kv_from_config.py` run anywhere (CPU only, downloads a few KB of
> `config.json`). The llama.cpp memory breakdown runs on NVIDIA Windows/Linux/WSL2 (CUDA build), on Apple
> (Metal build prints the same lines with `MTL0` instead of `CUDA0`) and on CPU (everything lands in `CPU` buffers).
> **Prerequisites:** M02 (attention, GQA, layers), M03 (VRAM, bandwidth), M05 (bits per weight of each format).
> **Effort:** 2 hours.

## 1. Learning objectives

After this lesson you can:

1. List every consumer of GPU memory during inference — weights, KV cache, activations, temporary tensors,
   kernel workspaces, the CUDA context, runtime buffers, allocator caching/fragmentation — and say which of them
   grow with context length, batch size and the number of concurrent requests.
2. Write the KV-cache formula `2 × layers × seq_len × kv_heads × head_dim × bytes × batch` from memory and
   explain every factor.
3. Read the right numbers out of a Hugging Face `config.json` (`num_key_value_heads`, `head_dim` vs
   `hidden_size / num_attention_heads`, nested `text_config`), and know when the plain formula is wrong (MLA,
   sliding-window and hybrid layers, cross-attention, quantized KV scales, paged block rounding — and the MoE trap).
4. Read the memory breakdown that llama.cpp prints and map each line to a term of the model.

## 2. Conceptual explanation

### 2.1 Why you need a memory model

A GPU cannot run a model whose working set does not fit in its memory. When it does not fit, one of three things
happens: the program crashes with *CUDA out of memory* (OOM); the runtime silently moves part of the work to the CPU
(llama.cpp `-ngl` partial offload, Transformers `device_map="auto"`), which can make generation 5–50× slower; or —
specific to Windows — the driver spills into *shared system memory* over PCIe and everything becomes an order of
magnitude slower without an error (we hit this in Lesson 6.3). All three are avoidable if you can predict the
memory need **before** you download 40 GB of weights. That prediction is what this module teaches.

**VRAM** (video RAM) is the GPU's own DRAM: 6 GiB on the reference laptop, 24 GiB on an RTX 4090, 80 GiB on an
H100. Units in this course: **GiB = 2³⁰ bytes** (what `nvidia-smi` and llama.cpp's "MiB" columns are based on);
**GB = 10⁹ bytes** (what model cards and disk sizes often use). 1 GiB = 1.074 GB — a 7% trap on its own.

### 2.2 The inventory

Everything that occupies GPU memory while a decoder-only LLM generates text:

| # | Consumer | What it is | Grows with | Typical share |
|---|---|---|---|---|
| 1 | **Weights** | the parameters: embedding matrix, per-layer attention and MLP matrices, norms, lm_head | parameter count × bits per weight | 60–95% |
| 2 | **KV cache** | the keys and values of every previous token, in every layer, kept so they are not recomputed | context × sequences | 1–60% |
| 3 | **Activations** | the intermediate tensors of the forward pass currently running: hidden states, Q/K/V, MLP intermediates, logits | tokens processed **in one forward pass** | 1–20% (spiky) |
| 4 | **Temporary tensors** | short-lived buffers inside an op: dequantized weight tiles, softmax buffers, the attention score matrix in eager attention, `torch.cat` copies | same as activations; depends on kernels | hidden inside #3 |
| 5 | **Workspaces** | scratch memory libraries request: cuBLAS/cuBLASLt GEMM workspace, FlashAttention split-K buffers, cuDNN | constant per stream/handle | 10–100 MiB |
| 6 | **CUDA context & runtime** | driver state, the loaded GPU code (kernel images of PyTorch, cuBLAS, FlashAttention), streams, events | constant per process | 0.3–1 GiB |
| 7 | **Allocator caching & fragmentation** | memory the allocator holds but no tensor uses: freed blocks kept for reuse, holes between live blocks | the *history* of allocations | 0–30% of dynamic memory |
| 8 | **Engine buffers** | runtime-specific: llama.cpp output/logit buffer, vLLM's pre-reserved KV pool, CUDA-graph memory pools, sampler state | engine settings | engine-specific |

Two families:

- **Static** memory is paid once when the model loads: weights (1), the CUDA context (6), the workspaces (5), and —
  in engines that pre-allocate — the KV pool and compute buffers (llama.cpp, vLLM).
- **Dynamic** memory changes while the model runs: the KV cache grows by a fixed number of bytes per generated
  token (2), activations spike during each forward pass and are freed afterwards (3, 4), and the allocator's caching
  and fragmentation (7) depend on the order of those spikes.

### 2.3 What the three "load" knobs do

People say "batch", "context" and "concurrency" as if they were one knob. They are not:

- **Context length** (`seq_len`, `-c`, `max_model_len`): how many tokens (prompt + generated) one sequence can hold.
  KV memory is **linear** in it. Activation memory during prefill is linear in the number of tokens processed in one
  forward pass (with FlashAttention/SDPA) and **quadratic** with eager attention.
- **Batch size**: how many sequences go through one forward pass together. Each sequence has its own KV cache, so
  KV is linear in batch. Activations are linear in batch × tokens-per-pass.
- **Concurrent requests**: how many independent users are served at once. In a server with continuous batching
  (vLLM, llama-server, SGLang), concurrent requests *become* the batch: each needs its own KV cache. A server
  configured for 8 concurrent users × 8K tokens needs the KV of a single 64K-token sequence.

In this course `sequences = batch × concurrent requests` is the multiplier on the KV cache.

### 2.4 Weights: the one-line version (Lesson 6.2 does it properly)

```
weight bytes ≈ parameters × bits_per_weight / 8
```

Llama-3.1-8B (8.03 B parameters) in BF16 (16 bits): 8.03e9 × 2 = 16.06 GB = **14.96 GiB**. In Q4_K_M (≈4.85
effective bits) ≈ 4.5 GiB. Lesson 6.2 lists every reason the real number is higher (block scales, unquantized
embeddings, duplicated tied embeddings, padding, the loading spike).

### 2.5 KV cache: the formula

```
KV bytes = 2 × layers × seq_len × kv_heads × head_dim × bytes_per_element × batch
```

| Symbol | Meaning | Where it comes from |
|---|---|---|
| `2` | one **K** tensor and one **V** tensor are cached | attention needs both for every past token |
| `layers` | number of transformer blocks; every block has its own attention and its own cache | `num_hidden_layers` |
| `seq_len` | tokens held per sequence (prompt + generated so far; for pre-allocating engines, the configured maximum) | your setting |
| `kv_heads` | number of **key/value** heads — *not* query heads. MHA: = query heads; GQA: fewer; MQA: 1 | `num_key_value_heads` |
| `head_dim` | width of one head | `head_dim`, or `hidden_size / num_attention_heads` if absent |
| `bytes_per_element` | storage size of one cached number: FP16/BF16 = 2, FP8/INT8 = 1, llama.cpp q8_0 = 1.0625, q4_0 = 0.5625 | your KV dtype |
| `batch` | sequences that each own a cache (batch × concurrent requests) | your setting |

`kv_heads × head_dim` is the width of the K (or V) projection output — for Llama-3.1-8B it is 8 × 128 = 1024,
while the hidden size is 4096. That 4× gap is GQA's saving (M02, Lesson 2.3).

The **per-token** cost (seq_len = batch = 1) is the number to memorise for each model you use:

| Model | layers | kv_heads × head_dim | KV per token (FP16) | 32K tokens |
|---|---|---|---|---|
| Qwen2.5-0.5B | 24 | 2 × 64 | 12 KiB | 0.375 GiB |
| Qwen2.5-7B | 28 | 4 × 128 | 56 KiB | 1.75 GiB |
| Llama-3.1-8B | 32 | 8 × 128 | 128 KiB | 4 GiB |
| Llama-2-7B (MHA) | 32 | 32 × 128 | 512 KiB | 16 GiB |
| Llama-3.1-70B | 80 | 8 × 128 | 320 KiB | 10 GiB |

Note how two "7–8B" models differ by 9× in KV cost (Qwen2.5-7B vs Llama-2-7B). Parameter count tells you almost
nothing about KV size; `layers × kv_heads × head_dim` tells you everything.

## 3. Internal mechanics

### 3.1 What happens, in memory, when a model loads and generates

```
time ──────────────────────────────────────────────────────────────────────────────────►
       │ create CUDA  │ copy weights   │ prefill: one big forward      │ decode: one token per step
       │ context      │ host → device  │ pass over the whole prompt    │ (tiny forward passes)
VRAM   │              │                │        ▲ activation spike     │
 ▲     │              │                │       ███                     │  KV grows by
 │     │              │                │      █████                    │  bytes/token each step
 │     │              │       ┌────────┴──────█████─────────────────────┴──────────────────
 │     │              │       │ weights (static)                                           │
 │     │   ┌──────────┴───────┴───────────────────────────────────────────────────────────┤
 │     │   │ CUDA context + library kernels + workspaces (static)                         │
 └─────┴───┴──────────────────────────────────────────────────────────────────────────────┘
```

1. **Context creation.** The first CUDA call creates a *context*: the driver's per-process state plus the GPU
   machine code of every kernel that gets used. PyTorch and CUDA ≥ 11.7 load kernel modules *lazily*
   (`CUDA_MODULE_LOADING=LAZY`, the default), so this grows a little the first time each kind of op runs. On the
   reference machine the measured PyTorch context is close to 1 GiB (Lesson 6.3) — far more than the "300 MB" folklore
   from Linux servers, because torch 2.8's CUDA 12.8 binaries carry large cuBLAS/cuDNN kernel images.
2. **Weights.** Read from disk (or memory-mapped) and copied to VRAM. Transformers may briefly hold both a CPU and a
   GPU copy; quantizers may hold an FP16 copy of one layer while quantizing it.
3. **Prefill.** The prompt goes through the network in one forward pass (or in chunks of `-ub`/`n_ubatch` tokens
   in llama.cpp, `max_num_batched_tokens` in vLLM). Activations for all those tokens are alive at once → the peak.
   The K and V of every prompt token are written into the cache.
4. **Decode.** One token per step per sequence. Activations are tiny (one token's worth), but every step appends
   `2 × layers × kv_heads × head_dim × bytes` to the cache — the cache is the only thing that keeps growing.

### 3.2 Who manages the memory: three allocation strategies

**PyTorch (Transformers):** a *caching allocator*. Every `torch.empty` asks the allocator for a block; freed blocks are
**kept** (reserved) and reused instead of returned to the driver, because `cudaMalloc`/`cudaFree` are slow and
synchronising. Hence two numbers:

- `torch.cuda.memory_allocated()` — bytes in live tensors;
- `torch.cuda.memory_reserved()` — bytes the allocator holds (allocated + cached free blocks).

`nvidia-smi` sees `reserved + CUDA context + non-PyTorch allocations` (cuBLAS workspaces are allocated through
PyTorch's allocator; NCCL and some extension libraries are not). The gap `reserved − allocated` is caching and
fragmentation: a 300 MiB free hole cannot hold a 400 MiB tensor. `torch.cuda.empty_cache()` returns cached blocks to
the driver; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` reduces fragmentation by growing segments in place.

**llama.cpp (ggml):** *pre-allocation*. At start-up it allocates three kinds of buffers per device and never grows
them: the **model buffer** (weights), the **KV buffer** for exactly `-c` tokens (`n_ctx` cells), and the
**compute buffer**, sized by a dry run of the worst-case graph (one micro-batch of `-ub` tokens, default 512).
What you see at start-up is what you get; a long prompt cannot OOM later. The flip side: `-c 32768` costs the full
32K KV even if you only ever type "hi".

**vLLM:** also pre-allocation, but driven by a fraction: `gpu_memory_utilization` (default 0.9) of total VRAM is
claimed; after weights and a profiled activation peak, **all the rest becomes the KV block pool** (Lesson 7.4).
So vLLM "uses 90% of VRAM" for a 0.5B model — this is by design, not a leak.

### 3.3 Windows-specific: WDDM and shared-memory fallback

On Windows the NVIDIA driver runs in WDDM mode. Since driver 536.40, when VRAM is exhausted the driver can back
allocations with **shared system memory** (the "CUDA – Sysmem Fallback Policy" in the NVIDIA Control Panel, default
*on* for most apps). The allocation succeeds, but every access goes over PCIe (~13 GB/s per direction on the reference
laptop's Gen4 ×8 link instead of ~134 GB/s VRAM). We measured exactly this in Lesson 6.3: PyTorch reserved 10.25 GiB
on a 6 GiB GPU. On Linux you would have got an OOM instead. Set the policy to *Prefer No Sysmem Fallback* for
`python.exe` if you prefer a crash to a 10× slowdown during experiments.

### 3.4 Reading `config.json`

The architecture numbers live in the model repo's `config.json`. The keys and their traps:

```json
{
  "model_type": "qwen2",
  "hidden_size": 896,                 // model width d
  "num_hidden_layers": 24,            // = layers
  "num_attention_heads": 14,          // QUERY heads
  "num_key_value_heads": 2,           // = kv_heads (GQA). Absent in old MHA models -> equals num_attention_heads
  "head_dim": 64,                     // sometimes absent -> hidden_size / num_attention_heads
  "max_position_embeddings": 32768,   // trained context limit, NOT a memory number
  "sliding_window": 32768,            // only meaningful if use_sliding_window is true / layer_types say so
  "use_sliding_window": false,
  "tie_word_embeddings": true,        // input embedding and lm_head share one matrix
  "torch_dtype": "bfloat16"           // storage dtype of the checkpoint ("dtype" in newer files)
}
```

- **`head_dim` is not always `hidden_size / num_attention_heads`.** Qwen3 and Gemma decouple them: Qwen3-30B-A3B has
  hidden 2048, 32 heads but `head_dim: 128` (not 64). Use the explicit key when present.
- **Multimodal models nest the text model** under `text_config` (Gemma 3, Llama 4, Qwen2.5-VL style configs,
  LLaVA). The KV cache is the language model's; read `config["text_config"]`. The vision tower adds weights and a
  burst of activations per image, not KV per text token.
- **`num_key_value_heads` absent** means MHA (Llama-2-7B, GPT-2 style configs use other key names entirely, e.g.
  `n_layer`, `n_head`, `n_embd`).
- `llmlab.vram.from_hf_config()` implements all of these rules; `code/kv_from_config.py` prints its reasoning.

### 3.5 When the plain KV formula is wrong

| Situation | Correction | Example |
|---|---|---|
| **MLA** (Multi-head Latent Attention, DeepSeek-V2/V3, Kimi K2) | The cache stores one compressed latent of `kv_lora_rank` plus a shared RoPE key of `qk_rope_head_dim` per token per layer, not K and V per head. Elements/token/layer = `kv_lora_rank + qk_rope_head_dim`; **no factor 2**. | DeepSeek-V3: 512 + 64 = 576 elements vs 128 × (192 + 128) = 40,960 decompressed — 71× smaller. Engines that decompress before caching lose this (verified: transformers 5.25 caches the compressed latent). |
| **Sliding-window layers** | A layer with window `W` caches `min(seq_len, W)` tokens. | Mistral-7B-v0.1 (W = 4096 on all layers). |
| **Hybrid local/global** | Sum per layer type: global layers × seq_len + local layers × min(seq_len, W). | gpt-oss-20b: 12 of 24 layers have W = 128 → at 32K the KV is 0.75 GiB instead of 1.5 GiB. Gemma 2/3 alternate local and global. |
| **Engine ignores the window** | Some engines allocate full-length caches for SWA layers to support prefix reuse. | llama.cpp `--swa-full` does exactly this (off by default). |
| **Linear-attention / state-space hybrids** | Those layers keep a fixed-size state, not a growing cache; only the full-attention layers follow the formula. | Qwen3-Next, Jamba, Mamba hybrids (transformers 5.25 has `LinearAttention*` cache layers for them). |
| **MoE** | **No change.** Experts are MLPs; attention (and its cache) is shared by all tokens. MoE changes weight memory and per-token compute only. | Qwen3-30B-A3B: 30.5 B params but the KV of a 48-layer, 4 × 128 dense model: 96 KiB/token. |
| **Cross-attention** (encoder-decoder, Llama-3.2-Vision) | Add a second cache: `2 × cross_layers × encoder_len × kv_heads × head_dim × bytes`, fixed size per request. | Whisper, T5; vision tokens in cross-attention VLMs. |
| **Quantized KV** | Add the scales: llama.cpp q8_0 stores 32 int8 + one FP16 scale per block = 34 bytes / 32 values = 1.0625 B/value; q4_0 = 18/32 = 0.5625. HF `QuantizedCache` keeps the most recent `residual_length` (default 128) tokens in full precision. | Lesson 7.3. |
| **Paged caches** | Memory is allocated in blocks of `block_size` tokens (vLLM default 16): round each sequence up to a whole block — at most `block_size − 1` wasted tokens per sequence. | 1,000 sequences × 15 tokens worst case = 15K tokens. |
| **Pre-allocation** | Engines reserve the maximum (`-c`, `max_model_len`, StaticCache `max_cache_len`) — use the configured maximum, not the actual length. | llama.cpp, vLLM, `StaticCache`. |

## 4. Mathematics

### 4.1 The full model

```
VRAM_total = W + KV + A_peak + T_ws + C_ctx + F

W      = Σ_tensors  n_params(tensor) × bits(tensor) / 8                          (Lesson 6.2)
KV     = S × Σ_layers  e_layer(seq_len) × b_kv                                  (this lesson)
A_peak = max over forward passes of live activation + temporary bytes             (heuristic, Lesson 6.3)
T_ws   = library workspaces (cuBLAS, attention kernels)                          (measured constant)
C_ctx  = CUDA context + kernel images                                            (measured constant)
F      = fragmentation/caching ≈ f × (KV + A_peak)                               (heuristic, f ≈ 0.05)
```

where `S` = sequences (batch × concurrent), `e_layer(n)` = cached elements of one layer for an `n`-token sequence
(`2 × kv_heads × head_dim × n` for a standard layer, `(kv_lora_rank + rope_dim) × n` for MLA,
`2 × kv_heads × head_dim × min(n, W)` for a sliding layer) and `b_kv` = bytes per element.

`llmlab.vram.estimate()` implements this with `T_ws + C_ctx` merged into `runtime_overhead_gib` (default 0.6) and
activations from `activation_bytes()`:

```
A ≈ tokens_in_flight × sequences × (4·hidden + 3·intermediate) × 2 bytes  +  sequences × vocab × 4 bytes
      (residual, norm, Q/K/V, attn-out)  (gate, up, gate⊙up)                 (last-token FP32 logits)
    + sequences × heads × tokens_in_flight² × 4 bytes      only for eager attention
```

The first two lines of `VRAM_total` are exact arithmetic. Everything after them is an engineering estimate.

### 4.2 Worked example 1 — Qwen2.5-0.5B at 4,096 tokens, FP16 KV

From the config: layers = 24, kv_heads = 2, head_dim = 896 / 14 = 64.

```
per token  = 2 × 24 × 2 × 64 × 2 bytes      = 12,288 bytes = 12 KiB
4096 tokens = 12,288 × 4,096                 = 50,331,648 bytes = 48.0 MiB
```

llama.cpp printed, for `-c 4096` (reference machine, b12952):

```
llama_kv_cache:      CUDA0 KV buffer size =    48.00 MiB
llama_kv_cache: size =   48.00 MiB (  4096 cells,  24 layers,  1/1 seqs), K (f16):   24.00 MiB, V (f16):   24.00 MiB
```

Exact match: the KV term is arithmetic, not an estimate.

### 4.3 Worked example 2 — Llama-3.1-8B, 4 users × 16K tokens, Q8_0 KV

layers 32, kv_heads 8, head_dim 128, q8_0 = 1.0625 B/element, S = 4:

```
per token  = 2 × 32 × 8 × 128 × 1.0625 = 69,632 B = 68 KiB      (vs 128 KiB in FP16)
KV         = 69,632 × 16,384 × 4       = 4.56e9 B = 4.25 GiB
weights Q4_K_M ≈ 8.03e9 × 4.85 / 8     = 4.87e9 B = 4.53 GiB
activations (512-token micro-batch × 4 sequences, 4·4096 + 3·14336 = 59,392 values/token × 2 B)
           ≈ 2048 × 118,784 B + 4 × 128,256 × 4 B ≈ 0.23 GiB  (+5% fragmentation on KV+act ≈ 0.22 GiB)
overhead    0.6 GiB (to be calibrated)
total      ≈ 4.53 + 4.25 + 0.45 + 0.6 ≈ 9.8 GiB  → does not fit 8 GiB, fits 12 GiB.
```

With FP16 KV the KV alone would be 8 GiB. With one user instead of four, 1.06 GiB.

### 4.4 Worked example 3 — the MLA saving

DeepSeek-V3: 61 layers, 128 heads, K head 192 (128 no-RoPE + 64 RoPE), V head 128, `kv_lora_rank` 512.

```
decompressed: 61 × 128 × (192 + 128) × 2 B = 4,997,120 B = 4.77 MiB per token  -> 128K tokens = 610 GiB
MLA latent:   61 × (512 + 64) × 2 B        =    70,272 B = 68.6 KiB per token  -> 128K tokens = 8.6 GiB
```

The MLA paper's point in one line: a 671 B model with a smaller per-token cache than Llama-3.1-8B.

## 5. Practical implementation

### 5.1 Derive the formula from real configs

`code/kv_from_config.py` downloads only `config.json` and prints the derivation:

```bash
python modules/06-vram-calculation/code/kv_from_config.py \
    --repos Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen3-30B-A3B openai/gpt-oss-20b deepseek-ai/DeepSeek-V3 meta-llama/Llama-3.1-8B-Instruct
```

Output on the reference machine (abridged to four models):

```
== Qwen/Qwen2.5-0.5B-Instruct  (model_type=qwen2)
  layers   = num_hidden_layers = 24
  kv_heads = num_key_value_heads = 2   [query heads 14: GQA, 7 q-heads per kv-head]
  head_dim = hidden_size / num_attention_heads = 896 / 14 = 64
  per token per layer = 2 (K and V) x 2 x 64 = 256 elements
  sliding_window=32768 is present but use_sliding_window=false -> ignored
  KV @ 32768 tokens, fp16 :   0.375 GiB  (  12.0 KiB/token avg)
  KV @ 32768 tokens, q8_0 :   0.199 GiB  (   6.4 KiB/token avg)
  KV @ 32768 tokens, q4_0 :   0.105 GiB  (   3.4 KiB/token avg)

== Qwen/Qwen3-30B-A3B  (model_type=qwen3_moe)
  layers   = num_hidden_layers = 48
  kv_heads = num_key_value_heads = 4   [query heads 32: GQA, 8 q-heads per kv-head]
  head_dim = 128 (explicit)
  per token per layer = 2 (K and V) x 4 x 128 = 1024 elements
  MoE: experts change weight memory and speed, NOT the KV cache (attention is not routed)
  KV @ 32768 tokens, fp16 :   3.000 GiB  (  96.0 KiB/token avg)

== openai/gpt-oss-20b  (model_type=gpt_oss)
  layers   = num_hidden_layers = 24
  kv_heads = num_key_value_heads = 8   [query heads 64: GQA, 8 q-heads per kv-head]
  head_dim = 64 (explicit)
  per token per layer = 2 (K and V) x 8 x 64 = 1024 elements
  sliding window: 12 of 24 layers keep only the last 128 tokens
  MoE: experts change weight memory and speed, NOT the KV cache (attention is not routed)
  KV @ 32768 tokens, fp16 :   0.753 GiB  (  24.1 KiB/token avg)

== deepseek-ai/DeepSeek-V3  (model_type=deepseek_v3)
  layers   = num_hidden_layers = 61
  kv_heads = num_key_value_heads = 128   [query heads 128: MHA]
  MLA head dims: K = qk_nope_head_dim + qk_rope_head_dim = 192, V = v_head_dim = 128  (hidden/heads = 56 is NOT used)
  MLA: caches kv_lora_rank 512 + qk_rope_head_dim 64 = 576 elements/token/layer; decompressed K+V would be 128 x (192 + 128) = 40960
  MoE: experts change weight memory and speed, NOT the KV cache (attention is not routed)
  KV @ 32768 tokens, fp16 :   2.145 GiB  (  68.6 KiB/token avg)

== meta-llama/Llama-3.1-8B-Instruct: gated -- accept the license on the Hub and run `hf auth login`, or use --config
```

Things to notice: Qwen3's explicit `head_dim`; gpt-oss's averaged 24.1 KiB/token (half its layers stop growing
after 128 tokens); DeepSeek-V3's 576-element latent; and the gated Llama repo handled without a crash.

### 5.2 See every buffer in a real engine

llama.cpp prints its allocation when run with verbose logging (`-lv 4`):

```bash
~/llm-lab/llama.cpp/llama-completion -m ~/llm-lab/models/gguf/qwen2.5-0.5b-instruct-fp16.gguf \
    -c 4096 -n 8 -p "Hello" -ngl 99 --fit off -no-cnv -lv 4
```

`--fit off` matters: build b12952 defaults to `--fit on`, which silently changes unset arguments (context size,
layers on GPU) to fit the free memory — useful in daily use, wrong when you are measuring. Output on the reference
machine (relevant lines):

```
load_tensors: offloaded 25/25 layers to GPU
load_tensors:   CPU_Mapped model buffer size =   259.66 MiB
load_tensors:        CUDA0 model buffer size =   942.43 MiB
llama_context:  CUDA_Host  output buffer size =     0.58 MiB
llama_kv_cache:      CUDA0 KV buffer size =    48.00 MiB
llama_kv_cache: size =   48.00 MiB (  4096 cells,  24 layers,  1/1 seqs), K (f16):   24.00 MiB, V (f16):   24.00 MiB
sched_reserve:      CUDA0 compute buffer size =   307.77 MiB
sched_reserve:  CUDA_Host compute buffer size =    11.02 MiB
common_memory_breakdown_print: | memory breakdown [MiB]                         | total   free    self   model   context   compute    unaccounted |
common_memory_breakdown_print: |   - CUDA0 (RTX 1000 Ada Generation Laptop GPU) |  6140 = 3771 + (1298 =   942 +      48 +     307) +        1071 |
common_memory_breakdown_print: |   - Host                                       |                  270 =   259 +       0 +      11                |
```

Map each line onto the inventory:

| Line | Inventory term | Explanation |
|---|---|---|
| `CUDA0 model buffer 942.43 MiB` | Weights | 0.494 B params × 2 bytes = 942 MiB. |
| `CPU_Mapped model buffer 259.66 MiB` | Weights (host) | The token-embedding table (151,936 × 896 × 2 B = 259.66 MiB) stays in CPU RAM: an embedding lookup is a gather, not a matmul, and llama.cpp keeps `token_embd` on the host. Because Qwen2.5-0.5B **ties** embedding and lm_head, the GPU still holds the same matrix as `output.weight` — the tied matrix effectively exists twice. |
| `KV buffer 48.00 MiB` | KV cache | Exact formula, for all 4096 cells, allocated up front. |
| `CUDA0 compute buffer 307.77 MiB` | Activations + temporaries | Worst-case graph for one 512-token micro-batch, dominated by the 151,936-wide logits and the MLP intermediates. |
| `CUDA_Host` buffers | Pinned host staging | Output logits and CPU-side graph parts. |
| `unaccounted 1071 MiB` | CUDA context + cuBLAS + *other processes* | `total − free − self`. It includes everything not owned by llama.cpp's buffers: the CUDA context, cuBLAS workspaces, and the ~100 MiB other processes used before we started. |

So for a model with **942 MiB** of GPU weights, the process used 942 + 48 + 307 = 1,298 MiB in its own buffers,
and the device lost about 2.2 GiB overall. The "weights" are only ~40% of the footprint for a model this small; for
a 70B model the same fixed costs become < 3%. *Small models are dominated by overhead; large models by weights;
long contexts by the KV cache.*

## 6. Performance implications

- **Memory is the admission ticket; bandwidth is the price per token.** Every decode step reads all weights plus
  the whole KV cache (M03, Lesson 3.4). Llama-3.1-8B Q4_K_M at 32K context reads 4.5 GiB of weights + 4 GiB of KV per
  token: the cache doubles the bytes per token, roughly halving decode speed compared with an empty context.
  `llmlab.vram.decode_tok_s_upper_bound()` computes that roofline.
- **Free VRAM is not wasted VRAM.** Headroom left after weights becomes KV capacity: more context, more concurrent
  users. vLLM turns all of it into KV blocks for exactly this reason.
- **Partial offload is a cliff, not a slope.** Moving 10% of layers to the CPU typically costs far more than 10% of
  speed, because those layers run at system-RAM bandwidth (tens of GB/s) instead of VRAM bandwidth.
- **Shared-memory fallback (Windows) is a silent cliff**: no OOM, 5–10× slower. Watch "Shared GPU memory" in Task
  Manager during experiments.

## 7. Experiments

1. **KV linearity.** Run the llama.cpp command above with `-c 1024`, `2048`, `8192`. Predict the KV line before
   each run (12 KiB × n). Record `KV buffer` and `compute buffer`. Expected: KV exactly linear; compute buffer
   nearly constant (it depends on `-ub`, not `-c`) — Lesson 6.3 shows the measurements.
2. **Micro-batch size.** Fix `-c 4096` and vary `-ub 128 / 512 / 2048`. Expect the compute buffer to scale roughly
   linearly with `-ub`, and prompt-processing speed to rise with it until compute-bound.
3. **KV dtype.** Add `-ctk q8_0 -ctv q8_0` and then `q4_0`. Predict 25.5 MiB and 13.5 MiB for 4096 tokens; check
   the `K (q8_0)` line. (Quantized V requires flash attention: `-fa on`.)
4. **Read three configs** with `kv_from_config.py --repos ...` for models you plan to use; write their KiB/token on
   a sticky note.

## 8. Common mistakes

- Using `num_attention_heads` instead of `num_key_value_heads` → overestimates KV by the GQA group factor (4–8×).
- Computing `head_dim = hidden_size / num_attention_heads` when the config has an explicit `head_dim` (Qwen3, Gemma).
- Reading the top-level keys of a multimodal config instead of `text_config`.
- Treating `max_position_embeddings` as "the model's memory": it is the trained position limit. Memory follows
  the context *you configure*.
- Assuming MoE models have a big KV cache because they have many parameters — or a small one because few are active.
- Mixing GB and GiB; forgetting the `2` for K and V; forgetting `batch` for concurrent users.
- Comparing `torch.cuda.memory_allocated()` with `nvidia-smi` and concluding there is a leak — the difference is
  the CUDA context plus the allocator cache.
- Measuring llama.cpp memory with `--fit on` (the default in recent builds): the tool will quietly change `-c`.

## 9. Best practices

- Compute KV **per token** for every model you deploy; multiply by tokens × sequences when planning.
- Plan with the *configured maximum* context and concurrency, not the average.
- Budget a measured constant for context + runtime (Lesson 6.3) and keep 5–10% headroom for fragmentation and for
  other processes (the desktop compositor alone uses VRAM on a laptop).
- Prefer engines that pre-allocate (llama.cpp, vLLM) when memory predictability matters; prefer Transformers when
  you need to inspect tensors.
- On Windows, disable sysmem fallback for benchmark processes, or at least watch shared GPU memory.

## 10. Knowledge checks

1. Which inventory items grow with (a) context length, (b) concurrent requests, (c) neither?
2. Mistral-7B-v0.1: 32 layers, 8 KV heads, head_dim 128, sliding window 4096 on all layers. KV at 32K tokens, FP16?
3. Why is the KV cost of Qwen3-30B-A3B (MoE) independent of the number of experts?
4. A config has `hidden_size 2560`, `num_attention_heads 32`, `num_key_value_heads 8`, `head_dim 128`. What is the
   KV per token per layer in FP16?
5. llama.cpp shows `unaccounted 1071 MiB`. Name three things inside it.
6. *Exercise:* using `llmlab.vram`, write a three-line script that prints the KV per token of every model in
   `vram.EXAMPLES` in KiB, sorted.
7. *Exercise:* a server must serve 16 users with 8K tokens each on Qwen2.5-7B with FP16 KV. How much KV memory?
   What changes with q8_0?

<details><summary>Answers</summary>

1. (a) KV cache; activations only if a whole long prompt is processed in one pass (no chunking). (b) KV cache and
   activations of the batched forward pass. (c) Weights, CUDA context, workspaces (and, in pre-allocating engines,
   all buffers are fixed after start-up).
2. Every layer caches at most 4096 tokens: 2 × 32 × 4096 × 8 × 128 × 2 = 512 MiB — the same as at 4K, versus 4 GiB
   without the window.
3. Experts replace the MLP; every token still goes through the same attention layers, whose K/V are cached per
   token. KV depends on layers, kv_heads and head_dim only.
4. 2 × 8 × 128 × 2 B = 4,096 B = 4 KiB per layer (head_dim 128 explicit — not 2560/32 = 80).
5. The CUDA context (driver state + kernel images), cuBLAS/cuBLASLt workspaces and handles, memory used by other
   processes (desktop, other users of the GPU).
6. ```python
   from llmlab import vram
   for name, s in sorted(vram.EXAMPLES.items(), key=lambda kv: vram.kv_cache_bytes(kv[1], 1)):
       print(f"{name:28s} {vram.kv_cache_bytes(s, 1) / 1024:8.1f} KiB/token")
   ```
7. 56 KiB × 8192 × 16 = 7 GiB in FP16; with q8_0, ×1.0625/2 → 3.72 GiB.
</details>

## References

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (2023),
  https://arxiv.org/abs/2309.06180
- DeepSeek-AI, *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* (MLA), https://arxiv.org/abs/2405.04434
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* (2023), https://arxiv.org/abs/2305.13245
- PyTorch docs, *CUDA semantics — memory management*, https://pytorch.org/docs/stable/notes/cuda.html#memory-management
- NVIDIA, *System Memory Fallback for Stable Diffusion* (sysmem fallback policy), https://nvidia.custhelp.com/app/answers/detail/a_id/5490
- llama.cpp repository, https://github.com/ggml-org/llama.cpp
- Hugging Face, *Transformers configuration docs*, https://huggingface.co/docs/transformers/main_classes/configuration
- `llmlab/vram.py` in this repository (the estimator used throughout the module).

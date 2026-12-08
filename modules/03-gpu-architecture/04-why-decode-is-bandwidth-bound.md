# Lesson 3.4 — Why decode is bandwidth-bound

> **Track notes:** The calculator part of `decode_roofline.py` runs anywhere (pure Python). The `--measure` part
> needs a CUDA GPU (or edit the device to `mps` on Apple); `--ollama` needs a running Ollama server with
> `qwen2.5:0.5b`. **Apple:** the formulas apply unchanged with unified-memory bandwidth (e.g. 546 GB/s for an M4
> Max). **CPU-only:** apply the formulas with your RAM bandwidth (lesson 3.2, experiment 4). **Prerequisites:**
> Lessons 3.1–3.3, M02 (model shapes). **Effort:** 2.5 hours.

## 1. Learning objectives

1. Derive the decode speed limit **tok/s ≤ bandwidth / bytes read per token** and the prefill limit
   **tok/s ≤ FLOPS / (2 × params)** from first principles.
2. Explain arithmetic intensity and the roofline model, and place prefill, decode, and batched decode on it.
3. Predict how memory capacity, bandwidth, compute, batch size, context length and parameter count each change
   tokens per second — and which ones do *not* matter for a given workload.
4. Explain, with datasheet numbers, why two GPUs with similar VRAM differ hugely in LLM speed.
5. Measure a real model against its bounds and diagnose the gap (launch overhead, kernel efficiency, attention
   implementation).

## 2. Conceptual explanation

### Two phases with opposite bottlenecks

Generating text has two phases (Module 1):

* **Prefill** processes the whole prompt in one forward pass. With a 1,000-token prompt every weight matrix is
  multiplied by a 1,000-row activation matrix. Each weight loaded from VRAM is used 1,000 times. The GPU's
  arithmetic is the limit: prefill is **compute-bound**.
* **Decode** produces one token per forward pass. Each weight matrix is multiplied by a *single* activation row.
  Each weight loaded from VRAM is used for exactly one multiply-add, then discarded. The arithmetic takes almost
  no time; *getting the weights from memory to the SMs* takes all the time. Decode is **memory-bandwidth-bound**.

Lesson 3.3's M-sweep showed this directly: multiplying 1, 8 or 64 rows by an 8192×8192 BF16 weight took the
same ~1 ms (the time to read 128 MiB at ~135 GB/s), and only beyond M ≈ 256 did time grow with M.

### The bandwidth bound in one sentence

To generate one token, the GPU must read every weight that participates in the forward pass once, plus the
whole KV cache of that sequence. Nothing can make it faster than reading those bytes at the memory's peak
bandwidth. Hence:

**decode tok/s ≤ B / (bytes of active weights + bytes of KV cache read per token)**

For dense models "active weights" = all weights; for mixture-of-experts (MoE) models it is only the experts
routed for that token (e.g. 37B of DeepSeek-V3's 671B) — which is why MoE models decode fast for their size,
although all experts must still *fit* in memory.

### The roofline model

**Arithmetic intensity** I = FLOPs performed / bytes moved from memory. A kernel's attainable throughput is

```
attainable FLOPS = min( peak FLOPS ,  I × B )

 FLOPS │                 ┌───────────────────────────── peak compute (e.g. 18.5 TFLOPS BF16, reference GPU)
       │                /
       │               /  ← slope = memory bandwidth B (≈180 GB/s)
       │              /
       │   decode    /        prefill (I ≈ hundreds–thousands)
       │   (I ≈ 1)  /                    ●
       │      ●    /
       └──────────┴──────────────────────────── arithmetic intensity (FLOP/byte)
                 ridge point = peak / B ≈ 100 FLOP/byte on the reference GPU
```

* Left of the ridge: memory-bound; buying more TFLOPS does nothing.
* Right of the ridge: compute-bound; buying more bandwidth does nothing.

Batch-1 decode in BF16 sits at I ≈ 1 FLOP/byte (2 FLOPs per 2-byte weight), a hundred times left of the ridge.
Batching B sequences multiplies the FLOPs per weight byte by B, moving decode right until it hits the ridge.

## 3. Internal mechanics

### What is read per decode step

For one decode step of a dense model at batch size b with context length L:

| Data | Bytes read | Shared across the batch? |
|---|---|---|
| All weight matrices (attention, MLP, LM head) | `P × bytes_per_weight` | **Yes** — read once, used for all b sequences |
| Embedding lookup | one row per sequence (negligible) | — |
| KV cache | `b × L × kv_bytes_per_token` | No — each sequence has its own |
| Activations | ~hidden × layers × few bytes per sequence (negligible) | — |

KV bytes per token = 2 (K and V) × layers × kv_heads × head_dim × bytes_per_element. For Llama-3.1-8B with an
FP16 cache: 2 × 32 × 8 × 128 × 2 = 131,072 B = **128 KiB per token** (`llmlab.vram.kv_cache_bytes`). For
Qwen2.5-0.5B: 2 × 24 × 2 × 64 × 2 = 12 KiB per token.

### Why real engines do not reach the bound

1. **Kernel efficiency.** Even a perfect GEMV reads at ~90–95% of peak (lesson 3.2: 180 of 192 GB/s).
2. **Non-GEMV work.** Norms, RoPE, attention, sampling: each a separate kernel that also reads/writes memory.
3. **Launch overhead and CPU work.** Lesson 3.3 counted 1,341 kernels per decode step for Qwen2.5-0.5B in
   eager Transformers; at ~10+ µs of CPU time each, the CPU cannot keep the GPU busy. Small models are hit
   hardest because their per-kernel GPU time is tiny.
4. **Synchronization per token.** The sampled token returns to the CPU every step (stop-condition checks, streaming).

Typical results: optimized runtimes (llama.cpp, vLLM, TensorRT-LLM, ExLlama) reach roughly 50–85% of the
bandwidth bound for 7B-class models on consumer GPUs; eager PyTorch on a small model may reach only ~10%
(measured below). These percentages are *heuristics* from experience — measure yours.

## 4. Mathematics

Define:

* `P` = parameters read per token (all parameters for a dense model; active parameters for MoE),
* `q` = bytes per weight (2 for BF16; ≈ 0.61 for Q4_K_M at 4.85 bits/weight; see Module 5),
* `B` = memory bandwidth (bytes/s),
* `k` = KV-cache bytes per token of context, `L` = context length, `b` = batch size,
* `F` = peak dense tensor FLOPS for the compute dtype.

**Decode, batch 1:**  `tok/s ≤ B / (P·q + L·k)`

**Decode, batch b (aggregate):**  `tok/s_total ≤ b · B / (P·q + b·L·k)`, and at most `F / (2P)` (compute).

**Prefill (compute bound):**  `tok/s ≤ F / (2P + attention FLOPs per token)` ≈ `F / (2P)` for short prompts.

**Batch size where decode turns compute-bound** (ignoring KV): FLOPs per step = 2·P·b, bytes = P·q →
I = 2b/q. Setting I = F/B: `b* = q·F / (2B)`. For BF16 (q = 2): `b* = F/B`.

### Worked example 1 — the reference machine, Qwen2.5-0.5B in BF16

P = 494 M, q = 2 → weights = 0.988 GB (0.92 GiB). KV at L = 100: 100 × 12 KiB = 1.2 MB (negligible).
Measured read bandwidth ≈ 165–180 GB/s.

* Decode bound: 165×10⁹ / 0.988×10⁹ ≈ **167 tok/s** (182 tok/s at 180 GB/s).
* Prefill bound at the measured 18 TFLOPS BF16: 18×10¹² / (2 × 494×10⁶) ≈ **18,200 tok/s**.
* Ratio prefill/decode ≈ 109 — the ridge point.
* b* = 18×10¹² / 180×10⁹ = **100**: batch ~100 sequences before decode stops being free per sequence.

### Worked example 2 — the same model as Q4_K_M in Ollama (llama.cpp)

Ollama's `qwen2.5:0.5b` is 397.8 MB (Q4_K_M; `ollama list`). Bound: 165×10⁹ / 0.398×10⁹ ≈ **415 tok/s**.
Quantization from BF16 to ~4.85 bits cut the bytes 2.5× and raised the ceiling 2.5× — this is *why* quantized
models decode faster, and why the speed-up is about bytes, not FLOPs.

### Worked example 3 — Llama-3.1-8B at Q4_K_M (≈ 4.9 GB) with 8K context

KV: 8,192 × 128 KiB = 1 GiB = 1.07 GB. Bytes per token ≈ 4.87 + 1.07 = 5.94 GB.

| GPU | B (GB/s) | decode bound | fits? (≈ 4.5 GiB weights + 1 GiB KV + ~1 GiB overhead) |
|---|---|---|---|
| RTX 1000 Ada Laptop 6 GB | 192 | 32 tok/s | No (≈ 6.6 GiB) → offload (lesson 3.5) |
| RTX 4060 Ti 16 GB | 288 | 48 tok/s | Yes |
| RTX 4080 16 GB | 716.8 | 121 tok/s | Yes |
| RTX 4090 24 GB | 1,008 | 170 tok/s | Yes |
| Apple M4 Max | 546 | 92 tok/s | Yes |

At 128K context the KV cache alone is 16 GiB (17.2 GB) — it dwarfs the 4.9 GB of weights and decode slows ~4.5×
even on GPUs that can hold it. **Long context turns decode from weight-bound into KV-bound** (Module 7).

### Worked example 4 — prefill time

Llama-3.1-8B, 4,000-token prompt, RTX 4090 at an assumed 60% of 165.2 TFLOPS: 2 × 8.03×10⁹ × 4,000 = 64 TFLOP
(+ attention) → 64 / 99 ≈ **0.65 s** time-to-first-token. On the reference laptop at 18 TFLOPS × 60%: ~6 s (and
the model would not fit anyway).

## 5. Practical implementation

[`code/decode_roofline.py`](code/decode_roofline.py): a calculator over a GPU × model table (datasheet numbers,
sourced in section 6) and, with `--measure`, a measurement of the lab model in Transformers at batch 1–64 plus
prefill, and with `--ollama`, Ollama's decode speed for the same model at Q4_K_M.

```bash
python modules/03-gpu-architecture/code/decode_roofline.py                       # calculator only, any machine
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/decode_roofline.py --measure --ollama
```

**Output on the reference machine:**

```
Decode upper bound, batch 1, context 4096 tokens, fp16 KV cache (tok/s = bandwidth / bytes per token)

GPU                              Qwen2.5-0.5B bf16     Llama-3.1-8B bf16   Llama-3.1-8B q4_k_m    Qwen2.5-32B q4_k_m  Llama-3.1-70B q4_k_m
RTX 1000 Ada Laptop (6 GB)              185                    12  (OOM)             36  (OOM)              9  (OOM)              4  (OOM)
RTX 4060 Ti 16GB                        277                    17  (OOM)             53                    14  (OOM)              7  (OOM)
RTX 4080 16GB                           690                    43  (OOM)            133                    34  (OOM)             16  (OOM)
RTX 3090 Ti 24GB                        971                    61                   186                    48                    23  (OOM)
RTX 4090 24GB                           971                    61                   186                    48                    23  (OOM)
RTX 5090 32GB                          1726                   108                   332                    86                    41  (OOM)
Apple M4 Max (546 GB/s)                 526                    33                   101                    26                    12
H100 SXM 80GB                          3226                   202                   620                   160                    76

(OOM) = estimated total VRAM (llmlab.vram.estimate) exceeds the card's memory; the bound then does not apply.

Prefill compute bound, tok/s = FLOPS / (2 * params), at 100% of datasheet dense TFLOPS:
  RTX 4080 16GB                8B model:     6071 tok/s   0.5B model:     98684 tok/s
  RTX 3090 Ti 24GB             8B model:     4981 tok/s   0.5B model:     80972 tok/s
  RTX 4090 24GB                8B model:    10286 tok/s   0.5B model:    167206 tok/s
  H100 SXM 80GB                8B model:    61582 tok/s   0.5B model:   1001012 tok/s

Model Qwen/Qwen2.5-0.5B-Instruct: 494 M params, 0.92 GiB of bf16 weights
Decode bound at measured 165 GB/s: 167 tok/s (batch 1)

batch  per-seq tok/s  aggregate tok/s  weight GB/s implied
    1           17.7             17.7                 17.5
    4           17.7             70.7                 17.5
   16           18.0            287.9                 17.8
   64           17.2           1103.0                 17.0
prefill   512 tokens:    70.3 ms ->     7280 tok/s   achieved  7.19 TFLOPS (bound at 18.0 TFLOPS: 18217 tok/s)
prefill  2048 tokens:   614.0 ms ->     3336 tok/s   achieved  3.30 TFLOPS (bound at 18.0 TFLOPS: 18217 tok/s)

Ollama qwen2.5:0.5b: decode 240.8 tok/s over 128 tokens (prompt eval 7583 tok/s)
```

(The calculator uses datasheet bandwidth; the 0.5B column at 192 GB/s gives 185 tok/s. The KV cache at 4,096
tokens is included. Configuration: greedy decoding, 64 new tokens, prompt of 32 random token IDs, Transformers
5.25.1 default attention, BF16, batch made of identical prompts; Ollama 0.40.16 default settings, temperature 0,
128 tokens.)

### Reading the measurements

1. **Transformers eager: 17.7 tok/s = 10.6% of the 167 tok/s bound.** The implied weight-read rate is 17.5 GB/s
   against 165 available. Lesson 3.3's profile explains it: 1,341 kernels and ~7.4 ms of GPU work per token, but
   56 ms of wall time — the GPU waits for Python. **This run is launch-bound, not bandwidth-bound.**
2. **Proof that it is launch-bound: batching is free.** Per-sequence speed stays at ~17.5 tok/s from batch 1 to
   64, so aggregate throughput rises **62×** to 1,103 tok/s — *6.6× above the single-stream bandwidth bound*.
   That is not a violation: the weights are read once per step and shared by all 64 sequences (the batched
   bound is 64 × 167 ≈ 10,700 tok/s, minus KV reads). Batching is how servers (vLLM, SGLang) turn a
   bandwidth-bound workload into a compute-efficient one (Module 8, Module 15).
3. **Ollama (llama.cpp, C++/CUDA, Q4_K_M): 240.8 tok/s = 58% of its 415 tok/s bound**, 13.6× faster than
   Transformers eager on the same GPU. Two effects multiply: 2.5× fewer bytes per token (4-bit weights) and far
   less per-token overhead (C++ launch path, fused kernels, CUDA graphs in llama.cpp's CUDA backend).
4. **Prefill: 7,280 tok/s at 512 tokens (7.2 TFLOPS achieved, 40% of the measured 18 TFLOPS)**, 411× the
   per-token speed of decode. At 2,048 tokens it *fell* to 3,336 tok/s: lesson 3.3's profile showed attention
   running on the SDPA math fallback, which costs O(L²) memory traffic. Ollama's prompt evaluation reached
   7,583 tok/s with its fused attention.

### Why two GPUs with similar VRAM differ hugely in speed

VRAM capacity decides **what fits**. Once it fits, speed is decided by other columns of the datasheet:

| GPU | VRAM | Bandwidth | Dense FP16/BF16 tensor TFLOPS (FP32 acc) | FP8 tensor | BF16 | Board power |
|---|---|---|---|---|---|---|
| Tesla P40 (Pascal, 2016) | 24 GB GDDR5 | 347 GB/s | **no tensor cores**; FP16 at 1/64 rate (~0.18 TFLOPS, third-party figure) | No | No | 250 W |
| RTX 3090 Ti (Ampere) | 24 GB GDDR6X | 1,008 GB/s | 80 | No | Yes | 450 W |
| RTX 4090 (Ada) | 24 GB GDDR6X | 1,008 GB/s | 165.2 | 330.3 | Yes | 450 W |
| RTX 4060 Ti 16 GB (Ada) | 16 GB GDDR6 | 288 GB/s (128-bit × 18 Gbps) | — (not in whitepaper) | Yes | Yes | ~165 W |
| RTX 4080 (Ada) | 16 GB GDDR6X | 716.8 GB/s | 97.5 | 194.9 | Yes | 320 W |
| RTX 1000 Ada Laptop | 6 GB GDDR6 | 192 GB/s | not published; ~18 measured at ~1 GHz | Yes (38 TFLOPS measured) | Yes | laptop-limited (~30 W measured) |

Sources: Ada whitepaper tables (RTX 4090, 3090 Ti, 4080); NVIDIA Tesla P40 product brief (24 GB, 347 GB/s, 250 W)
and NVIDIA's 2016 launch post; RTX 4060 Ti 16 GB partner specifications (128-bit, 18 Gbps); NVIDIA RTX laptop
comparison page; measurements from lesson 3.3. P40 FP16 rate from TechPowerUp's database (unofficial).

Consequences, all with the same "it fits" VRAM:

* **P40 vs RTX 3090 Ti (both 24 GB):** 2.9× the bandwidth → ~2.9× faster decode bound; the 3090 Ti also has
  tensor cores and BF16, so prefill is two orders of magnitude faster than running FP16 on a P40 (which is why
  llama.cpp on P40s uses FP32 or integer dot-product paths). Runtimes requiring BF16 or FlashAttention-2
  (cc ≥ 8.0) do not support the P40 (cc 6.1) at all.
* **RTX 3090 Ti vs RTX 4090 (both 24 GB, both 1,008 GB/s):** almost the same decode speed at batch 1 —
  bandwidth is identical. The 4090 has 2× the BF16 tensor throughput (faster prefill, higher batched throughput)
  and FP8 support (2× again with FP8 kernels).
* **RTX 4060 Ti 16 GB vs RTX 4080 16 GB:** same capacity, 2.5× the bandwidth → ~2.5× faster decode on the
  same model.
* **Same chip, different power limit:** the reference laptop GPU ran its tensor cores at ~1 GHz at 25–30 W
  (lesson 3.3); a desktop part with the same architecture boosts to ~2.5 GHz. Compute-bound prefill scales with
  the clock; bandwidth-bound decode much less.

**Rule of thumb (heuristic):** for single-user chat with a model that fits, rank GPUs by **memory bandwidth**;
for long prompts, RAG, batch serving or prompt-heavy agents, also weigh **dense BF16/FP8 tensor TFLOPS**; check
**compute capability** (≥ 8.0 for BF16/FlashAttention-2, ≥ 8.9 for FP8) for software support.

### How each variable moves tokens/s (summary)

| Variable ↑ | Decode tok/s (single stream) | Aggregate decode (batched) | Prefill tok/s | Memory needed |
|---|---|---|---|---|
| Parameter count | ↓ ∝ 1/P | ↓ | ↓ ∝ 1/P | ↑ ∝ P |
| Bytes per weight (precision) | ↓ ∝ 1/q | ↓ until compute-bound | ≈ unchanged for weight-only quant (dequant cost may lower it) | ↑ ∝ q |
| Bandwidth | ↑ ∝ B | ↑ until compute-bound | — | — |
| Compute (TFLOPS) | — (unless launch/compute-bound) | ↑ raises the batched ceiling | ↑ ∝ F | — |
| Batch size | ≈ unchanged until b*, then ↓ | ↑ ≈ ∝ b until b* | ↑ (more rows) | ↑ KV ∝ b |
| Context length | ↓ as KV reads grow | ↓ | ↓ (attention ∝ L) | ↑ KV ∝ L |
| VRAM capacity | — if it fits; ↓↓ if it does not (offload/spill) | sets max b × L | — | — |

## 6. Performance implications

* **To decode faster at batch 1, reduce bytes per token**: smaller model, lower-bit weights (Module 5), smaller
  or quantized KV cache at long context (Module 7), MoE models — or buy bandwidth.
* **More TFLOPS do not speed up batch-1 decode** of a model that fits; they speed up prefill and batched serving.
* **Eager Python frameworks waste most of a small model's bound.** Use a runtime with low per-token overhead for
  interactive use (llama.cpp/Ollama: 13.6× faster here), or CUDA graphs/compile (Module 8).
* **Batching is nearly free until b*** ≈ F/B (≈ 100 on the reference GPU, ≈ 164 on an RTX 4090 in BF16): the
  single best lever for throughput, at the cost of KV memory.
* **Long contexts cost bandwidth twice**: the KV cache competes with weights for capacity and is re-read every step.

## 7. Experiments

1. **Bandwidth bound vs measurement on a larger model.** Run Ollama with `qwen2.5:1.5b` or the local
   `qwen2.5-1.5b-instruct-q4_k_m.gguf` (1.12 GB) through `llama-bench` (Module 9). Predict 165/1.12 ≈ 147 tok/s;
   record the achieved fraction. (Stay ≤ 1.5B parameters on the shared lab machine.)
2. **Context sweep.** Modify `--measure` to use prompts of 32, 1,024 and 4,096 tokens and decode 64 tokens.
   Predict the slowdown from KV reads: for Qwen2.5-0.5B, KV at 4K = 48 MiB vs 0.99 GB weights → < 5% from
   bandwidth; anything larger is attention-kernel overhead.
3. **Find b*.** Extend the batch list to 128 and 256 (watch VRAM: KV and activations grow). Where does
   per-sequence speed start to drop? Compare with F/B.
4. **Precision vs decode speed in Transformers.** Run `--measure` with FP32 weights (edit the dtype). The bound
   halves (1.98 GB per token); does the measured speed halve? (If it does not, you are launch-bound — explain.)
5. **Your GPU in the table.** Add your GPU to `GPUS` in the script with its datasheet bandwidth and dense
   TFLOPS (cite the source) and re-run the calculator.

## 8. Common mistakes

* **Choosing a GPU by VRAM alone.** Capacity is a yes/no gate; bandwidth sets decode speed.
* **Using sparse or FP16-accumulate TFLOPS** to estimate prefill.
* **Forgetting the KV cache** in the bytes per token at long context, and **forgetting the LM head**: with a
  152K vocabulary, Qwen2.5-0.5B's LM head is 136 M of its 494 M parameters (28%).
* **Comparing a batch-64 aggregate tok/s with a batch-1 tok/s** (or a prompt-processing rate with a generation rate).
* **Concluding "the GPU is slow" from an eager-PyTorch decode number.** First compare with the bound; 10% means
  overhead, not hardware.
* **Applying the dense formula to MoE capacity.** Use active parameters for speed, total parameters for memory.

## 9. Best practices

* Before any benchmark, write down the bound (`decode_roofline.py` or `llmlab.vram.decode_tok_s_upper_bound`)
  and report measured results as a **percentage of the bound**.
* Always report decode and prefill separately, with prompt length, batch size, context, precision and runtime.
* Measure your real bandwidth (lesson 3.2) rather than using the datasheet in the denominator.
* When a model is launch-bound, fix the software (runtime, CUDA graphs, batching) before buying hardware.

## 10. Knowledge checks

1. Derive the decode bound for Qwen2.5-0.5B in BF16 on a GPU with 400 GB/s.
2. Why can batch-64 aggregate throughput exceed the batch-1 bandwidth bound without breaking physics?
3. An RTX 3090 Ti and an RTX 4090 both decode Llama-3.1-8B Q4_K_M at about the same speed, but the 4090 finishes
   a 10,000-token RAG prompt in half the time. Explain using datasheet numbers.
4. For Llama-3.1-8B at Q4_K_M on an RTX 4090 (1,008 GB/s), at what context length does reading the FP16 KV cache
   cost as much bandwidth as reading the weights (4.9 GB)?
5. What is b* (the batch where decode turns compute-bound) for an H100 SXM in BF16 (989 TFLOPS, 3,350 GB/s)?
6. Transformers decodes the lab model at 17.7 tok/s and Ollama at 240.8 tok/s on the same GPU. List the two
   independent causes and estimate each one's factor.
7. *Implementation:* write `prefill_seconds(params, prompt_tokens, tflops, efficiency=0.5)` and
   `decode_seconds(weight_bytes, kv_bytes_per_token, prompt_tokens, new_tokens, bw_gbs, efficiency=0.7)` and use
   them to estimate the end-to-end latency of a 2,000-token prompt + 300-token answer for Llama-3.1-8B Q4_K_M on
   an RTX 4060 Ti 16 GB.

<details>
<summary>Answers</summary>

1. 400×10⁹ / 0.988×10⁹ ≈ 405 tok/s (plus a negligible KV term at short context).
2. The weights (the dominant bytes) are read once per step and used by all 64 sequences; the bound for batch b is
   b × B / (P·q + b·L·k), which is ~64× larger at short context.
3. Both have 1,008 GB/s, so batch-1 decode (bandwidth-bound) is similar. Prefill is compute-bound: dense BF16
   tensor throughput is 165.2 TFLOPS (4090) vs 80 (3090 Ti), ~2× faster; with FP8 kernels the 4090 can double again.
4. KV per token 128 KiB = 131,072 B → 4.9×10⁹ / 131,072 ≈ 37,400 tokens.
5. b* = F/B = 989×10¹² / 3,350×10⁹ ≈ 295.
6. (a) Bytes per token: BF16 0.988 GB vs Q4_K_M 0.398 GB → 2.5× higher bound. (b) Efficiency: Transformers reaches
   10.6% of its bound (launch-bound), Ollama 58% of its bound → ~5.5×. 2.5 × 5.5 ≈ 13.6×, the measured ratio.
7. ```python
   def prefill_seconds(params, prompt_tokens, tflops, efficiency=0.5):
       return 2 * params * prompt_tokens / (tflops * 1e12 * efficiency)

   def decode_seconds(weight_bytes, kv_bytes_per_token, prompt_tokens, new_tokens, bw_gbs, efficiency=0.7):
       t = 0.0
       for i in range(new_tokens):
           t += (weight_bytes + (prompt_tokens + i) * kv_bytes_per_token) / (bw_gbs * 1e9 * efficiency)
       return t
   ```
   With 8.03e9 params, an assumed ~44 TFLOPS dense FP16 for the 4060 Ti (check your card's datasheet), weights
   4.87e9 B, KV 131,072 B/token, 288 GB/s: prefill ≈ 2 × 8.03e9 × 2,000 / (44e12 × 0.5) ≈ 1.5 s; decode ≈ 300 ×
   (4.87e9 + ~2,150 × 131,072) / (288e9 × 0.7) ≈ 300 × 0.0255 ≈ 7.7 s → ~9.2 s total.
   The 300-token answer dominates: decode-bound.
</details>

## References

* S. Williams, A. Waterman, D. Patterson, *Roofline: An Insightful Visual Performance Model for Multicore
  Architectures*, CACM 2009: https://doi.org/10.1145/1498765.1498785
* NVIDIA, *Ada GPU Architecture whitepaper* (RTX 4090, 3090 Ti, 4080 tables):
  https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf
* NVIDIA, *Tesla P40 product brief*: https://images.nvidia.com/content/pdf/tesla/Tesla-P40-Product-Brief.pdf
* NVIDIA Newsroom, *New NVIDIA Pascal GPUs Accelerate Deep Learning Inference* (P40, 2016):
  https://nvidianews.nvidia.com/news/new-nvidia-pascal-gpus-accelerate-deep-learning-inference
* TechPowerUp GPU database, Tesla P40 (FP16 rate, unofficial): https://www.techpowerup.com/gpu-specs/tesla-p40.c2878
* NVIDIA, *H100 Tensor Core GPU* (3.35 TB/s, 1,979 TFLOPS BF16 with sparsity = 989 dense): https://www.nvidia.com/en-us/data-center/h100/
* NVIDIA, *GeForce RTX 5090* (32 GB GDDR7, 512-bit): https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/
* Apple Newsroom, M4 Max (546 GB/s): https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/
* Ollama library, qwen2.5 (model sizes): https://ollama.com/library/qwen2.5
* R. Pope et al., *Efficiently Scaling Transformer Inference*, 2022 (memory- vs compute-bound inference analysis):
  https://arxiv.org/abs/2211.05102

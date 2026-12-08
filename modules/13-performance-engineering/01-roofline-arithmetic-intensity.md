# Lesson 13.1 — Roofline & arithmetic intensity

> **Track notes:** `roofline.py --theory` runs anywhere. The measured roofline and `quant_kernel_efficiency.py` need an
> NVIDIA GPU (bitsandbytes 4-bit kernels are CUDA-first; on Apple use MLX's quantized matmul for the same experiment).
> On CPU-only machines the same analysis applies with RAM bandwidth (~50–100 GB/s on desktops) and CPU FLOPs (~1–3
> TFLOP/s): the ridge point is lower, so CPUs become compute-bound at smaller batches. **Prerequisites:** 3.2–3.4,
> 5.2 (dequantization), 6.1, 8.1–8.2. **Effort:** 3–4 hours.

## 1. Learning objectives

1. Define arithmetic intensity and the roofline model, and compute a GPU's ridge point from measured peaks.
2. Derive the arithmetic intensity of decode (GEMV) and prefill (GEMM) as a function of the number of tokens per
   step, and of decode attention as a function of the GQA ratio.
3. Measure a roofline for your GPU and place real LLM kernels on it.
4. Explain from first principles when batching helps, where it stops helping, and why prefill and decode are
   different optimisation problems (prefill/decode separation).
5. Explain why 4-bit weights speed up decode but can slow down prefill and large batches, with measured numbers.
6. Describe tensor cores, why dimensions should be multiples of 8/16, and the basics of CUDA kernel optimisation
   (coalescing, tiling, occupancy).

## 2. Conceptual explanation

### 2.1 Two ways to be slow

A kernel needs data (bytes from VRAM) and arithmetic (FLOPs on the SMs). If the GPU can move `B` bytes/s and compute
`P` FLOP/s, a kernel that moves `Q` bytes and performs `F` FLOPs needs at least

```
t ≥ max(Q / B, F / P)
```

Whichever term is larger is the bottleneck: **memory-bound** if `Q/B` dominates, **compute-bound** if `F/P` does.
The ratio `I = F / Q` — FLOPs per byte moved — is the kernel's **arithmetic intensity** (AI). Rearranging, the
attainable performance is

```
performance ≤ min(P, I · B)        ← the "roofline"
```

Plotted on log-log axes it is a slanted line (bandwidth-limited, slope B) meeting a flat ceiling (compute-limited)
at the **ridge point** `I* = P / B`. A kernel with `I < I*` cannot reach peak FLOPs no matter how well written; it can
only approach the slanted roof.

### 2.2 The reference GPU's roofline

Module 3 measured ~165–182 GB/s (copy/read of 1 GiB) and 15–21 TFLOP/s fp16 tensor-core matmul in sustained runs;
Lesson 13.2 showed that short bursts reach higher clocks (30+ TFLOP/s) and sustained work settles at ~24 TFLOP/s
under the 30 W power cap. With `B ≈ 170 GB/s` and `P ≈ 20–30 TFLOP/s`: **ridge point ≈ 120–180 FLOP/byte**. For
comparison: H100 SXM, 3,350 GB/s and ~990 TFLOP/s dense bf16 → ridge ≈ 295 FLOP/byte; Apple M2 Max ≈ 400 GB/s,
~13.6 TFLOP/s fp32 → ≈ 34 FLOP/byte.

### 2.3 Where LLM kernels sit

A linear layer `Y = X Wᵀ` with `X: M×K` (M tokens) and `W: N×K`:

- **Decode, batch 1 (M = 1, a GEMV):** every weight (2 bytes in bf16) is used for one multiply-add (2 FLOPs) →
  **AI ≈ 1 FLOP/byte**. Two orders of magnitude left of the ridge: pure bandwidth.
- **Decode, batch B (M = B):** each weight is reused B times → AI ≈ B. Batching moves the kernel right along the
  roof, up to the ridge at B ≈ 120–180 on this GPU.
- **Prefill (M = prompt tokens, 512–4096):** AI in the hundreds → compute-bound.
- **Decode attention:** one query row against the KV cache: each KV element (2 bytes) is used by `g` query heads
  (the GQA group size) for 2 FLOPs each (QKᵀ and PV) → AI ≈ g. Qwen2.5-1.5B (12 query heads, 2 KV heads): AI = 6.
  Batching does **not** raise it (each sequence has its own KV) — which is why long-context decode stays
  bandwidth-bound and why KV bytes matter (Module 7).

### 2.4 Prefill/decode separation

Prefill is compute-bound, decode memory-bound: different optimal batch sizes, kernels, quantization formats and even
hardware. Engines exploit this by scheduling them differently (chunked prefill mixes a prefill chunk into decode steps
to raise their AI — Lesson 8.2) or by running them on different GPUs (disaggregation — Lesson 8.4).

### 2.5 Tensor cores

Tensor cores are matrix units inside each SM that compute small matrix products (e.g. 16×8×16 fp16 tiles) per
instruction with fp32 accumulation, ~8–16× the throughput of the regular CUDA cores. Ada (cc 8.9) supports fp16,
bf16, tf32, fp8 (e4m3/e5m2), int8 and int4 tensor-core math. Consequences:

- Data types matter: Module 3 measured fp32 ≈ 2.7, tf32 ≈ 6–7, fp16/bf16 ≈ 15–21, fp8 ≈ 33–38 TFLOP/s on this GPU.
- Shapes matter: cuBLAS picks tensor-core kernels efficiently when M, N, K are multiples of 8 (fp16) or 16 (int8/fp8);
  Module 3 measured 4096³ at 18.0 vs 4097³ at 13.7 TFLOP/s.
- Only GEMMs use tensor cores. Softmax, norms, activations, RoPE run on CUDA cores and are memory-bound elementwise
  ops; fusing them (Lesson 8.3) saves bytes, not FLOPs.

### 2.6 CUDA kernel optimisation basics (for reading profiles)

- **Coalescing:** threads of a warp (32 threads) should read consecutive addresses so one 128-byte transaction serves
  them all; strided access wastes bandwidth.
- **Tiling / reuse:** load a tile into shared memory once and reuse it many times — the only way to raise AI inside a
  kernel (FlashAttention, GEMM).
- **Occupancy:** enough warps per SM to hide memory latency; limited by registers and shared memory per thread block.
- **Launch overhead:** each launch costs ~3–10 µs of CPU and some GPU idle time; a decode step of a small model
  launches ~1,400 kernels (Lesson 13.3), so overhead can exceed the work. CUDA graphs and fusion address it.
- **Wave quantisation:** a grid of work items is executed in waves of (SMs × blocks per SM); a GEMM that needs 21
  blocks on a 20-SM GPU runs two waves, the second nearly empty.

## 3. Internal mechanics

### 3.1 Bytes and FLOPs of one decode step (Qwen2.5-1.5B, bf16, batch 1, 1K context)

| Component | FLOPs | Bytes moved | AI |
|---|---|---|---|
| All linear layers (1.31 B non-embedding params + lm_head 0.23 B) | 2 × 1.54 B = 3.1 GFLOP | 3.1 GB (weights) | ≈ 1 |
| Decode attention, 28 layers, 1,024 cached tokens | 4 × 12 × 128 × 1024 × 28 = 176 MFLOP | 2 × 2 × 128 × 1024 × 2 B × 28 = 29 MB | 6 |
| Norms, RoPE, activations (elementwise) | ~tens of MFLOP | ~ tens of MB | < 1 |

At B ≈ 170 GB/s the weight read alone takes ≥ 18 ms → ≤ 55 tok/s. The arithmetic (3.3 GFLOP) would take 0.15 ms at
22 TFLOP/s. The GPU's compute units are >99 % idle during batch-1 decode.

### 3.2 What a 4-bit GEMM does

```
bf16 GEMM:      read W (2 B/weight) ───────────────► tensor cores ──► Y
4-bit (bnb):    read W4 (0.5 B/weight) + absmax ─► dequantize to bf16 (extra kernel or fused prologue)
                                                    ─► bf16 W in VRAM/registers ─► tensor cores ──► Y
```

At M = 1 the time is the bytes: 4-bit reads ~3.9× fewer → faster. At large M the time is the tensor-core work, which
is the *same* bf16 GEMM, *plus* the dequantization (bitsandbytes 0.50 materialises the bf16 weight for M > 1, so the
weight is written and read again: more bytes, not fewer). Fused kernels (Marlin, ExLlama, llama.cpp's MMQ, which
multiplies quantized blocks with int8 dot products) dequantize in registers inside the GEMM and lose far less.

## 4. Mathematics

### 4.1 Arithmetic intensity of a linear layer

Variables: `M` tokens in the step, `K` input features, `N` output features, `b_w` bytes per weight, `b_a` bytes per
activation element.

```
F = 2·M·N·K                                  (one multiply + one add per term)
Q = b_w·K·N + b_a·(M·K + M·N)                (read weights once, read X, write Y — minimum traffic)
I = F / Q = 2·M·N·K / (b_w·K·N + b_a·M·(K + N))
```

Limits: for `M ≪ K, N`: `I ≈ 2M / b_w` → bf16: `I ≈ M`; 4-bit (`b_w ≈ 0.56` incl. scales): `I ≈ 3.5·M`. For
`M → ∞`: `I → 2·N·K / (b_a·(K + N))` (activation-bound).

**Worked example (Qwen2.5-1.5B `gate_proj`: K = 1536, N = 8960, bf16):**

- M = 1: `F = 2 × 1536 × 8960 = 27.5 M`; `Q = 2 × 13.76 M + 2 × (1536 + 8960) = 27.5 MB + 21 KB` → `I = 1.0`.
- M = 128: `F = 3.52 G`; `Q = 27.5 MB + 2 × 128 × 10,496 = 27.5 + 2.7 MB = 30.2 MB` → `I = 116.6`.
- M = 4096: `F = 112.7 G`; `Q = 27.5 + 86.0 MB = 113.5 MB` → `I = 993`.

With the ridge at ~120–180 FLOP/byte, this layer becomes compute-bound between M ≈ 128 and M ≈ 256 tokens per step.
`roofline.py --theory` prints these numbers for P = 18 TFLOP/s and B = 165 GB/s (ridge 109).

### 4.2 Batch size that saturates decode

Decode step time ≈ `max(W/B, B_seq · 2·params / P)` (ignoring KV and overhead). Setting them equal:
`B_seq* = W·P / (2·params·B) = (b_w/2)·(P/B)` → for bf16 `B_seq* = I*`; for 4-bit weights `B_seq* ≈ 0.28·I*`.
4-bit models reach the compute roof at ~4× *smaller* batches — one reason quantized models gain less from batching
and why 4-bit can be slower than bf16 in high-throughput serving.

### 4.3 Decode attention AI with GQA

FLOPs per layer per token: `4·H_q·L·d`; bytes: `2·H_kv·L·d·b_kv` → `I = 2·H_q / (H_kv·b_kv) = 2g / b_kv`. With fp16
KV: `I = g`; Qwen2.5-1.5B `g = 6`; MHA (`g = 1`): 1; MLA (DeepSeek) is much higher because all heads share one latent.
KV quantization to 8 bits doubles AI *and* halves the bytes.

## 5. Practical implementation

### 5.1 Measured roofline

[`code/roofline.py`](code/roofline.py) measures the ceilings (copy and read-only bandwidth on a 512 MiB tensor; an
fp16 4096³ matmul), times `F.linear` for M = 1 … 4096 with the Qwen2.5-1.5B `gate_proj` shape, times one decode
attention step (`enable_gqa=True`, 4,096 cached tokens), prints a table and saves the plot. `--from-m03` reuses Module 3's
saved ceilings instead.

```bash
python tools/gpu_lock_run.py python modules/13-performance-engineering/code/roofline.py
```

```text
bandwidth: copy 148 GB/s, read-only 182 GB/s -> using 182
GPU: NVIDIA RTX 1000 Ada Generation Laptop GPU  ceilings (measured now): B = 182 GB/s, P = 31.8 TFLOP/s fp16, ridge = 175 FLOP/byte
kernel                          AI       ms  TFLOP/s    GB/s % of roof
linear M=1                     1.0    0.159     0.17     173        95
linear M=2                     2.0    0.160     0.34     172        95
linear M=4                     4.0    0.161     0.68     172        94
linear M=8                     8.0    0.162     1.36     171        94
linear M=16                   15.8    0.163     2.70     171        94
linear M=32                   31.2    0.167     5.28     169        93
linear M=64                   61.0    0.171    10.29     169        93
linear M=128                 116.6    0.202    17.47     150        82
linear M=256                 214.2    0.279    25.22     118        79
linear M=512                 368.2    0.489    28.83      78        91
linear M=1024                575.0    0.967    29.15      51        92
linear M=2048                799.4    3.721    15.15      19        48
linear M=4096                993.3    7.983    14.12      14        44
decode attn n=4096             6.0    0.993    0.025       4         2
```

![Roofline of the reference GPU](img/roofline_reference.png)

### 5.2 Quantized kernel efficiency

[`code/quant_kernel_efficiency.py`](code/quant_kernel_efficiency.py) times the same layer as bf16 `nn.Linear`,
bitsandbytes NF4 `Linear4bit` (bf16 compute) and bitsandbytes `Linear8bitLt` (LLM.int8(), threshold 6.0), plus
`dequantize_4bit` alone.

```bash
python tools/gpu_lock_run.py python modules/13-performance-engineering/code/quant_kernel_efficiency.py
```

Output on the reference machine (bitsandbytes 0.50.2):

```text
layer 1536->8960: bf16 weight 26.2 MiB, nf4 payload 6.6 MiB (+ absmax). dequantize_4bit alone: 0.270 ms
     M  bf16 ms   nf4 ms  int8 ms nf4/bf16 int8/bf16  verdict
     1    0.206    0.069    0.381     0.34      1.85  4-bit faster
     4    0.199    0.172    0.498     0.86      2.50  4-bit faster
    16    0.157    0.176    0.527     1.12      3.35  4-bit SLOWER
    64    0.171    0.201    0.478     1.17      2.79  4-bit SLOWER
   256    0.260    0.488    0.507     1.88      1.95  4-bit SLOWER
  1024    1.083    1.830    1.541     1.69      1.42  4-bit SLOWER
  2048    2.773    3.363    2.534     1.21      0.91  4-bit SLOWER
```

- **M = 1:** NF4 is **3× faster** than bf16 (0.069 vs 0.206 ms): bitsandbytes uses a dedicated 4-bit GEMV kernel that
  reads 6.6 MiB instead of 26.2 MiB. Ideal ratio 26.2/6.9 = 3.8×; achieved 3.0×.
- **M ≥ 16:** NF4 is 1.1–1.9× *slower*. For M > 1 bitsandbytes dequantizes the whole weight to bf16 (0.27 ms
  measured alone — more than the entire bf16 GEMM at M ≤ 64) and then runs the bf16 GEMM. That is the
  prefill penalty of 4-bit: prompt processing of an NF4 model is slower than of the bf16 model.
- **LLM.int8()** is slower than bf16 everywhere except M = 2048 on this GPU: it decomposes outlier columns into a
  separate fp16 matmul and quantizes activations on the fly; it saves memory, not time. (`int8/bf16 = 0.91` at
  M = 2048 is where int8 tensor cores finally pay for the overhead.)
- Note the bf16 column at M = 1 vs M = 16: 0.206 vs 0.157 ms — the batch-16 call was *faster* than batch 1 because
  cuBLAS picked a different kernel. Small-M GEMMs are where kernel selection is least stable.

This is the measured basis of the Checkpoint 3 question "why can a 4-bit model decode faster than FP16 yet prefill
slower?". In llama.cpp, Q4_K_M prefill uses kernels that work on quantized blocks directly (int8 dot products on
tensor cores), so its prefill penalty is much smaller than bitsandbytes' — kernel quality matters as much as the
format (compare with Project 6's measurements).

## 6. Performance implications

| Regime | AI vs ridge | What helps | What does not |
|---|---|---|---|
| Decode, batch 1 | AI ≈ 1 ≪ ridge | fewer bytes (quantization, KV quant), more tokens per read (batching, speculation), less overhead | more TFLOP/s, FP8 compute |
| Decode, batch 32–128 | AI ≈ batch, approaching ridge | larger batch until ITL target, paged KV to fit it | 4-bit with poor kernels (compute-bound dequant) |
| Long-context decode attention | AI ≈ g (6) | KV quantization, GQA/MLA models, split-KV kernels | batching (does not raise attention AI) |
| Prefill | AI ≫ ridge | tensor-core-friendly dtypes (bf16/fp8), fused attention, aligned shapes | weight quantization (≈ or slower) |

Theoretical vs measured on the reference GPU: decode GEMV at M = 1 reached roughly the read bandwidth (the GB/s column
in §5.1); the GEMM reached ~90 % of the burst matmul peak at M = 512–1024 but only ~45 % at M ≥ 2048 in this run; decode attention reached
only a small fraction of its bandwidth roof because a single query row cannot keep 20 SMs busy without a split-KV
kernel (PyTorch SDPA falls back to the math path for this GQA decode shape on this build).

## 7. Experiments

1. Re-run `roofline.py` three times: cold, after 2 minutes of load, on battery. How much do P, B and the ridge move?
2. Add the shape of Llama-3.1-8B's `gate_proj` (4096 → 14336) to `roofline.py`. At what M does it cross the ridge?
3. Change the decode attention probe to 1, 2, 8, 32 query heads per KV head. Plot AI and achieved TFLOP/s.
4. Run `quant_kernel_efficiency.py --k 4096 --n 14336` (8B shapes). Does the crossover M change?
5. Compute `B_seq*` (§4.2) for bf16 and 4-bit on your GPU, then verify with `llama-batched-bench` (Lesson 8.2) on the
   fp16 and Q4_K_M GGUFs of Qwen2.5-0.5B: at what batch does aggregate decode tok/s stop growing linearly?

## 8. Common mistakes

- Using datasheet peaks: measured ceilings are 20–40 % lower on a laptop and vary with power state.
- Computing AI with FLOPs only (or bytes only) — it is a ratio.
- Forgetting that a kernel can be *below* its roof for other reasons: launch overhead, low occupancy, uncoalesced
  access, poor tiling (decode attention above).
- Assuming 4-bit is always faster: it is a decode/memory optimisation; for prefill and large batches it depends on
  the kernel.
- Benchmarking a GEMV with the same weight in a loop when it fits in L2 cache: you measure L2 bandwidth. The 26 MiB
  weight here is larger than the L2 of this GPU, but small layers may not be.

## 9. Best practices

- Keep a per-GPU ceilings record (bandwidth, fp16/bf16/fp8 peaks, PCIe) measured under realistic sustained
  conditions; place every important kernel on the roofline.
- Classify each phase of your workload (prefill, decode at batch b, long-context attention) by AI before choosing an
  optimisation.
- Prefer runtimes whose quantized kernels are fused (llama.cpp MMQ, Marlin/Machete in vLLM, ExLlama) when prefill
  speed or batching matter.
- Pad or choose dimensions that are multiples of 8/16; batch tokens to move decode GEMMs right along the roof.

## 10. Knowledge checks

1. Define arithmetic intensity and ridge point. Compute the ridge point for 200 GB/s and 40 TFLOP/s.
2. What is the AI of a bf16 GEMV? Of the same layer at M = 64 (K = N = 4096)?
3. Why does batching raise the AI of the linear layers but not of decode attention?
4. A 4-bit model decodes 2.5× faster than bf16 but prefills 1.3× slower. Explain both with the roofline.
5. At what batch size (approximately) does bf16 decode on the reference GPU become compute-bound? 4-bit?
6. Why does the fp32 matmul run ~6× slower than fp16 on this GPU?
7. *Implementation:* add an fp8 point (`torch._scaled_mm`, cc ≥ 8.9) to `roofline.py` with its own (higher) ceiling.

<details>
<summary>Answers</summary>

1. AI = FLOPs / bytes moved. Ridge = P/B = 40e12 / 200e9 = 200 FLOP/byte.
2. ≈ 1 FLOP/byte (2 FLOPs per 2-byte weight). At M = 64, K = N = 4096: `F = 2·64·4096² = 2.15 G`,
   `Q = 2·4096² + 2·64·8192 = 33.6 MB + 1.05 MB` → I ≈ 62.
3. Linear weights are shared across sequences (read once per step for all), so FLOPs grow with batch while bytes
   stay ~constant; each sequence's KV cache is private, so bytes grow with batch in proportion to FLOPs.
4. Decode is memory-bound: 4-bit reads ~3.5–4× fewer bytes (minus dequant overhead) → faster. Prefill is
   compute-bound: the GEMM work is the same (in bf16 after dequantization) plus the dequantization → slower.
5. bf16: around the ridge, `B_seq ≈ 120–180` (theory; the measured plateau in §5.1 begins at M ≈ 256–512). 4-bit:
   ≈ 0.28 × that, ~35–50.
6. fp32 matmul uses CUDA cores (or tf32 tensor cores if enabled); fp16 uses tensor cores at much higher throughput.
7. Quantize X and W to `torch.float8_e4m3fn` with scales, call `torch._scaled_mm(x8, w8.t(), scale_a, scale_b,
   out_dtype=torch.bfloat16)`, time it, and plot against a separately measured fp8 peak.

</details>

## References

- Williams, Waterman, Patterson. *Roofline: An Insightful Visual Performance Model for Multicore Architectures*
  (CACM 2009). https://doi.org/10.1145/1498765.1498785
- Pope et al. *Efficiently Scaling Transformer Inference*, 2022. https://arxiv.org/abs/2211.05102
- NVIDIA, *Matrix Multiplication Background User's Guide* (tensor cores, alignment, wave quantization).
  https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html
- NVIDIA, *CUDA C++ Best Practices Guide* (coalescing, occupancy). https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- Dettmers et al. *QLoRA* (NF4), 2023. https://arxiv.org/abs/2305.14314 ; *LLM.int8()*, 2022. https://arxiv.org/abs/2208.07339
- Frantar et al. *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*, 2024.
  https://arxiv.org/abs/2408.11743
- bitsandbytes documentation: https://huggingface.co/docs/bitsandbytes

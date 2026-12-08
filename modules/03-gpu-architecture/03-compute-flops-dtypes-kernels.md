# Lesson 3.3 — Compute, FLOPS, data types, kernels

> **Track notes:** Scripts need an NVIDIA GPU. FP8 (`torch._scaled_mm`) needs compute capability ≥ 8.9 (Ada,
> Hopper, Blackwell); on older GPUs the script reports "not available" and continues. **Apple:** replace `cuda` with
> `mps` in `matmul_tflops.py` for fp32/fp16/bf16 (no TF32/FP8/INT8 paths), and use `torch.mps.synchronize()`.
> **Windows:** launch overhead is a little higher under WDDM than on Linux. **Prerequisites:** Lessons 3.1–3.2.
> **Effort:** 2.5–3 hours.

## 1. Learning objectives

1. Count the FLOPs of a matrix multiplication and of a transformer forward pass, and convert time into TFLOPS.
2. Explain the tensor-core throughput of FP32, TF32, FP16, BF16, FP8, INT8 and INT4, and why each step down in
   precision roughly doubles peak throughput.
3. Measure TFLOPS per dtype on your GPU and explain the gap to the datasheet (clocks, power, shapes).
4. Explain tensor layouts: contiguity, strides, views, and why dimensions that are multiples of 8/16/64 run faster.
5. Explain what nvidia-smi's "GPU-Util" measures (and what it does not).
6. Explain kernel launches, launch overhead, asynchronous execution, streams and synchronization; time GPU code
   correctly; read a `torch.profiler` trace of a model forward pass.

## 2. Conceptual explanation

### FLOPs and FLOPS

A matrix multiplication `C = A @ B` with `A` of shape M×K and `B` of shape K×N computes M·N dot products of length
K: M·N·K multiplies and M·N·K adds = **2·M·N·K FLOPs**. Throughput is FLOPs / seconds; 1 TFLOPS = 10¹² FLOP/s.

For a dense decoder-only transformer, the matmul FLOPs per token in a forward pass are ≈ **2 × (number of
parameters)** (each weight participates in one multiply and one add per token), plus attention-score FLOPs that
grow with context (≈ 4 × layers × context × hidden per token for QKᵀ and PV — small at short context). So a 0.5B
model needs ~1 GFLOP per token; an 8B model ~16 GFLOPs per token.

### Data types and tensor-core throughput

Smaller numbers are cheaper to multiply: the multiplier area scales roughly with the square of the mantissa
width, and more operands fit through the same data paths per clock. NVIDIA's tensor cores therefore double peak
throughput for each halving of input width. The RTX 4090 column of the Ada whitepaper shows it (dense, no
sparsity, boost clock):

| Input type | Accumulate | RTX 4090 peak | Ratio to FP16 (FP32 acc) | Notes |
|---|---|---|---|---|
| FP32 (CUDA cores, no tensor core) | FP32 | 82.6 TFLOPS | 0.5× | Not a tensor-core op |
| TF32 (tensor core) | FP32 | 82.6 TFLOPS | 0.5× | FP32 inputs truncated to 10-bit mantissa |
| FP16 | FP32 | 165.2 TFLOPS | 1× | What PyTorch uses for fp16 matmul |
| BF16 | FP32 | 165.2 TFLOPS | 1× | |
| FP16 | FP16 | 330.3 TFLOPS | 2× | Rarely used for LLMs (accumulation error, Module 4) |
| FP8 (E4M3/E5M2) | FP32 | 330.3 TFLOPS | 2× | cc ≥ 8.9 |
| FP8 | FP16 | 660.6 TFLOPS | 4× | |
| INT8 | INT32 | 660.6 TOPS | 4× | |
| INT4 | INT32 | 1,321.2 TOPS | 8× | Few LLM kernels use INT4×INT4 (activations rarely 4-bit) |

Source: [Ada whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf),
Appendix A. Datacenter and professional parts typically run FP16/BF16 with FP32 accumulate at the full rate
(no half-rate restriction); always read the footnotes for "with sparsity".

**Important nuance for local inference:** most popular low-bit formats (GGUF Q4_K, GPTQ-int4, AWQ, NF4) are
*weight-only* quantization. The weights are stored in 4 bits but are **dequantized to FP16/BF16 inside the
kernel** and multiplied on FP16/BF16 tensor cores. They save memory and bandwidth (which is what decode needs) but
do not use the INT4 tensor-core rate. True low-precision compute (FP8×FP8, INT8×INT8, FP4×FP4 on Blackwell)
requires quantizing the activations too (Module 5).

**TF32** deserves a note. It is a tensor-core mode that takes FP32 inputs, rounds them to a 10-bit mantissa
(FP16's precision with FP32's 8-bit exponent), multiplies, and accumulates in FP32. In PyTorch it is **off by
default for matmuls**: `torch.backends.cuda.matmul.allow_tf32` is `False` and
`torch.get_float32_matmul_precision()` returns `'highest'` (verified on torch 2.8). `torch.set_float32_matmul_precision("high")`
turns it on. For inference you would normally run in BF16 anyway.

### Layouts, strides and alignment

A tensor is a pointer to memory plus a **shape** and **strides** (how many elements to skip to move one step
along each dimension). A row-major (C-contiguous) 4×3 matrix has strides (3, 1). `x.t()` does not move data; it
returns a *view* with strides (1, 3). `x.is_contiguous()` tells you whether the strides are the canonical ones.
Kernels are written for specific layouts; given a non-contiguous input, PyTorch either picks a different kernel
(cuBLAS handles transposed operands natively) or makes a hidden copy (`.contiguous()`), which costs a full read
and write of the tensor.

**Why multiples of 8, 16, 64 matter:**

* **Vectorized loads.** Kernels load 16 bytes per thread per instruction (8 FP16 values). If a row length is not a
  multiple of 8 elements, rows are not 16-byte aligned and the kernel must fall back to narrower loads or a
  slower kernel. cuBLAS documentation has long recommended FP16 dimensions that are multiples of 8 (INT8: 16) for
  tensor-core use; modern cuBLAS handles other sizes, but more slowly.
* **Tile quantization.** A kernel computing 128×128 output tiles on a 4097-wide output needs 33 tiles per row,
  the last one computing 1 useful column and 127 wasted ones.
* **Wave quantization.** With 20 SMs, 1,024 tiles = 51.2 waves; the last partial wave leaves SMs idle.

This is why model designers pad dimensions: Qwen2.5's embedding has `vocab_size = 151936 = 64 × 2374` rows,
although its tokenizer has only 151,665 tokens (`len(tokenizer)`, checked locally): 271 rows of padding make the
LM-head matmul shape 64-aligned. Hidden sizes (896, 4096), head dims (64, 128) and MLP sizes (4864 = 64 × 76) are
all multiples of 64.

### GPU utilization is not what you think

`nvidia-smi`'s **GPU-Util** is the *percentage of time over the sample period during which one or more kernels
was executing* (NVML documentation). It says nothing about how many SMs, warps or tensor cores were busy. A single
kernel running *one thread* out of 30,720 for a long time reports **100%** (measured below with a spin kernel);
a Python loop of tiny 1-element kernels reports ~23%, because the GPU sits idle between launches. Real measures of
efficiency are **achieved TFLOPS / peak** (compute-bound work) and **achieved GB/s / peak** (memory-bound work),
or Nsight Compute's SM and DRAM throughput counters.

### Kernel launches, asynchrony and synchronization

The CPU never runs GPU work directly. It **enqueues** commands (kernel launches, copies) on a **stream**, a FIFO
queue the GPU drains in order. A launch call returns as soon as the command is queued — typically after
10–20 µs of CPU time in PyTorch on this Windows laptop (measured below: 16.9 µs; Python dispatch + the CUDA
driver; typically 5–10 µs on a fast Linux desktop). Then:

```
CPU (Python):  [launch k1][launch k2][launch k3]......................[sync: wait]──► reads result
GPU stream:          [ k1 running ][ k2 ][ k3 running .............. ]
                     ^ GPU starts as soon as k1 is queued
```

* If kernels are **long** (big matmuls), the CPU races ahead and the GPU is always busy: good.
* If kernels are **short** (decode at batch 1: hundreds of tiny kernels per token), the GPU finishes each kernel
  before the CPU has queued the next: the GPU sits idle between kernels and speed is set by the **CPU launch
  rate** ("launch-bound" or "CPU-bound").
* **Synchronization** points make the CPU wait for the GPU: `torch.cuda.synchronize()`, `.item()`, `.cpu()`,
  `print(tensor)`, `.tolist()`, a data-dependent Python `if` on a GPU tensor, and copying non-pinned memory.
  Every decode step has at least one: the sampled token must come back to the CPU to decide whether to stop.
* **Timing:** `time.perf_counter()` around GPU code without a synchronize measures only the launch. Use
  `torch.cuda.synchronize()` before both clock reads (as `llmlab.measure.timer` does) or CUDA events
  (`torch.cuda.Event(enable_timing=True)`), which timestamp on the GPU itself.
* **CUDA graphs** record a whole sequence of launches once and replay it with one launch, removing per-kernel CPU
  overhead. vLLM, SGLang, TensorRT-LLM and llama.cpp use them for decode; `torch.compile(mode="reduce-overhead")`
  uses them in PyTorch (Module 8).

## 3. Internal mechanics

### What a "kernel" is in an LLM forward pass

For one decoder layer in eager PyTorch (Hugging Face Transformers), a decode step launches roughly: RMSNorm
(several element-wise/reduction kernels, as it is written in Python ops: cast, pow, mean, rsqrt, mul, mul),
Q/K/V projections (3 GEMMs or 1 fused + bias adds), RoPE (several element-wise kernels), KV-cache update (copy
kernels), attention (1 SDPA kernel), output projection, residual add, RMSNorm again, gate and up GEMMs, SiLU,
multiply, down GEMM, residual add. Many of these are several kernels each; the profiler below counts **1,341 kernels per decode step for the
24-layer Qwen2.5-0.5B, ~56 per layer**.

### Inside a tensor-core GEMM

cuBLAS (or CUTLASS-generated kernels) choose a tile shape (e.g. 128×128×32), a number of pipeline stages (async
copies of the next K tile into shared memory while the current one is being multiplied), and a *split-K* factor
for skinny shapes. The first call with a new shape may be slower (heuristic selection, workspace allocation) —
hence warm-up iterations in every benchmark.

### Streams and overlap

Each stream executes in order; different streams may overlap. Copy engines run concurrently with compute, so a
pinned `non_blocking` copy on one stream overlaps a kernel on another (lesson 3.2). Offloading runtimes use this
to prefetch layer i+1's weights while computing layer i (lesson 3.5).

## 4. Mathematics

**Matmul FLOPs and TFLOPS.** `FLOPs = 2·M·N·K`; `TFLOPS = 2·M·N·K / t / 10¹²`.

Worked example: M = N = K = 4096 → 2 × 4096³ = 137.4 GFLOP. Measured BF16 time on the reference GPU: 7.44 ms →
137.4×10⁹ / 7.44×10⁻³ = **18.5 TFLOPS**.

**Implied per-SM rate.** `r = TFLOPS / (N_SM × f)`. With BF16 at 18.5 TFLOPS, 20 SMs and the nvidia-smi-sampled
clock of ~975 MHz: r = 18.5×10¹² / (20 × 0.975×10⁹) ≈ **950 FLOPs/clock/SM**. A GeForce Ada SM is specified at 512
(FP16/BF16 with FP32 accumulate, lesson 3.1). Getting ~950 means this *professional* Ada part runs FP32-accumulate
at the full 1,024/clock/SM rate — an inference from the measurement (the clock sample is coarse, so treat it as
±15%), not a published NVIDIA number. FP8 gave ~1,830 ≈ 2,048 × 0.9, consistent with that.

**Model FLOPs.** Qwen2.5-0.5B: 494 M parameters → ≈ 0.99 GFLOP per token. Prefilling a 2,048-token prompt costs
2,048 × 0.99 ≈ 2.0 TFLOP + attention ≈ 4 × 24 × 2,048 × 896 × 2,048/2 (causal, average half the context) ≈
0.18 TFLOP; at 18 TFLOPS: ≥ 0.12 s.

**Launch-bound decode ceiling.** If one token needs `n_k` kernels and each costs `t_l` of CPU launch time, then
`tok/s ≤ 1 / (n_k · t_l)`. With the measured n_k = 1,341 (profile below) and t_l = 16.9 µs (launch benchmark below): ≤ 44 tok/s
regardless of the GPU — and real Transformers decode adds Python work on top (measured 17.7 tok/s in lesson 3.4).

**Arithmetic intensity of a matmul (preview of 3.4).** Bytes moved ≈ 2(MK + KN + MN) for BF16. With M = 1 (one
token), K = N = 8192: FLOPs = 134 M, bytes ≈ 134 MB → 1 FLOP/byte. With M = 4096: 550 GFLOP over ~0.27 GB →
~2,050 FLOP/byte. The ridge point of the reference GPU is 18.5 TFLOPS / 180 GB/s ≈ 100 FLOP/byte.

## 5. Practical implementation

### 5.1 TFLOPS per dtype, alignment, and M: [`code/matmul_tflops.py`](code/matmul_tflops.py)

```bash
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/matmul_tflops.py
```

The script times with CUDA events for ≥ 1.5 s per measurement while polling nvidia-smi for the SM clock and power.

**Output on the reference machine:**

```
GPU: NVIDIA RTX 1000 Ada Generation Laptop GPU  cc 8.9  SMs 20  torch 2.8.0+cu128

Square matmul 4096x4096 @ 4096x4096  (137 GFLOP per call)
  fp32    50.35 ms    2.73 TFLOPS  SM clock ~825 MHz, 28.4 W  ->   165 ops per clock per SM
  tf32    21.57 ms    6.37 TFLOPS  SM clock ~690 MHz, 28.1 W  ->   462 ops per clock per SM
  fp16     7.69 ms   17.88 TFLOPS  SM clock ~990 MHz, 25.7 W  ->   903 ops per clock per SM
  bf16     7.44 ms   18.48 TFLOPS  SM clock ~975 MHz, 23.1 W  ->   948 ops per clock per SM
  fp8      3.62 ms   37.93 TFLOPS  SM clock ~1035 MHz, 25.3 W  ->  1832 ops per clock per SM
  int8     9.85 ms   13.95 TOPS    SM clock ~1365 MHz, 27.2 W  ->   511 ops per clock per SM

Shape alignment (fp16): multiples of 64 vs off-by-one sizes
  M=4096 N=4096 K=4096:    7.64 ms   17.98 TFLOPS
  M=4096 N=4096 K=4095:    8.79 ms   15.63 TFLOPS
  M=4096 N=4095 K=4095:    9.23 ms   14.88 TFLOPS
  M=4097 N=4097 K=4097:   10.04 ms   13.69 TFLOPS

M tokens x fp16 weight 8192x8192 (128 MiB, larger than L2): the weight is read once per call
  M=    1:    1.021 ms    0.13 TFLOPS   weight bytes / time =  131.5 GB/s
  M=    8:    0.983 ms    1.09 TFLOPS   weight bytes / time =  136.5 GB/s
  M=   64:    0.929 ms    9.25 TFLOPS   weight bytes / time =  144.5 GB/s
  M=  256:    2.082 ms   16.51 TFLOPS   weight bytes / time =   64.5 GB/s
  M= 1024:    6.525 ms   21.06 TFLOPS   weight bytes / time =   20.6 GB/s
  M= 4096:   27.872 ms   19.72 TFLOPS   weight bytes / time =    4.8 GB/s
```

What it shows:

* **The dtype ladder is real:** FP32 2.7 → TF32 6.4 → FP16/BF16 ~18 → FP8 38 TFLOPS. BF16 is 6.8× FP32 and FP8
  is 2.05× BF16, matching the 2× per halving rule.
* **FP8 works on this machine** via `torch._scaled_mm` (an underscore = private, subject to change API; it needs
  a per-tensor scale for each operand and a column-major B). Production FP8 inference goes through engines
  (vLLM, TensorRT-LLM) or `torchao`, not this call.
* **INT8 via `torch._int_mm` was slower than FP16** (14 TOPS vs the expected ~2× FP16). The silicon can do more;
  this particular PyTorch entry point did not select a well-tuned kernel for this shape on this GPU. Lesson:
  peak numbers are properties of *kernels*, not only of hardware. Measure the path you will actually use.
* **The SM clock under load was 0.7–1.4 GHz**, not 3.1 GHz, with power at the ~25–30 W limit. Lower-power dtypes
  ran at higher clocks (INT8 at 1,365 MHz).
* **Alignment:** changing one dimension from 4096 to 4095 cost 13%; making all three odd cost 24%.
* **M (tokens per matmul):** with M = 1 to 64, time is flat at ~1 ms: the kernel is reading the 128 MiB weight at
  ~135–145 GB/s and the extra rows are free. At M = 256 it becomes compute-bound and TFLOPS saturate near 20.
  **This single table is the reason batching makes decode cheaper per token and why prefill is so much faster
  per token than decode** (lesson 3.4).

### 5.2 Launch overhead, async timing, CUDA graphs, GPU-Util: [`code/launch_overhead.py`](code/launch_overhead.py)

```bash
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/launch_overhead.py
```

**Output on the reference machine:**

```
10000 tiny kernels: CPU spent 16.92 us per launch; all done after 16.93 us per kernel

4096^2 fp16 matmul timed WITHOUT synchronize: 0.140 ms (just the launch)
same matmul timed WITH synchronize:          4.246 ms (the real work)

CUDA graph replay of 10000 kernels: 1.55 us per kernel (10.9x faster than eager launches)

nvidia-smi GPU-Util, back-to-back 1-element add kernels: median 23%  samples [9, 9, 0, 0, 22, 22, 19, 19, 19, 23, 23, 23, 23, 25]
nvidia-smi GPU-Util, one 1-thread spin kernel at a time:  median 100%  samples [25, 25, 0, 0, 100, 100, 99, 99, 100, 100, 100, 100, 100, 100]
  -> 'util' = fraction of time at least one kernel was resident, not how much of the GPU it used (1 thread of 30,720).

A decode step launching 1341 kernels at 16.9 us each spends >= 22.71 ms/token on launches alone (caps decode at ~44 tok/s even if the math were free)
```

What it shows:

* **16.9 µs per launch** on Windows/WDDM with a Python loop; the GPU finished each 1-element kernel long before
  the next arrived ("all done" equals the launch time: the GPU was waiting for the CPU the whole time).
* **The timing bug, quantified:** without `synchronize()` the 4096³ FP16 matmul "took" 0.14 ms — only the
  launch; the real time was 4.25 ms. Note that 137 GFLOP / 4.25 ms = 32 TFLOPS, far above the 18 TFLOPS that
  `matmul_tflops.py` sustained: a *single* short call runs at a burst boost clock before the ~30 W power limit
  pulls the clock down to ~1 GHz (lesson 3.1). Short benchmarks on laptops overstate sustained performance —
  another reason to time ≥ 1 s of repeated calls.
* **CUDA graphs: 1.55 µs per kernel, 10.9× faster** than eager launches — the GPU-side cost of a tiny kernel once
  the CPU is out of the loop.
* **GPU-Util:** one thread spinning = 100% "utilization"; thousands of tiny kernels = 23%. Neither number says
  anything about how much of the chip did work.
* **Decode ceiling from launches alone: ≤ 44 tok/s** for 1,341 kernels/token on this machine.

(One earlier run of the same script, without a warm-up matmul, reported 113 ms for the "unsynchronized" matmul:
the first FP16 matmul creates the cuBLAS handle and selects an algorithm. Always warm up.)

### 5.3 Profiling a model forward pass: [`code/profile_forward.py`](code/profile_forward.py)

```bash
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/profile_forward.py
```

It runs Qwen2.5-0.5B-Instruct in BF16: one 256-token prefill and one decode step, each under
`torch.profiler.profile(activities=[CPU, CUDA])`, prints the top operators by GPU time, and writes the decode
trace to `~/llm-lab/results/m03_profile_decode_trace.json` (open it in https://ui.perfetto.dev).

**Output on the reference machine (tables trimmed to the top rows):**

```
===== PREFILL: 1533 GPU kernels, total kernel time 21.91 ms =====
                                    Name  ...   Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls
                            aten::matmul  ...       0.000us         0.00%      14.040ms      96.825us           145
                            aten::linear  ...       0.000us         0.00%      12.810ms      75.798us           169
                                aten::mm  ...      11.747ms        53.61%      11.747ms     121.104us            97
ampere_bf16_s1688gemm_bf16_128x128_ld...  ...       5.727ms        26.14%       5.727ms     119.318us            48
ampere_bf16_s1688gemm_bf16_128x128_ld...  ...       5.443ms        24.84%       5.443ms     217.717us            25
      aten::scaled_dot_product_attention  ...       0.000us         0.00%       5.316ms     221.492us            24
aten::_scaled_dot_product_attention_m...  ...       0.000us         0.00%       5.316ms     221.492us            24
                               aten::bmm  ...       2.293ms        10.46%       2.293ms      47.761us            48
                 ampere_sgemm_128x128_nn  ...       1.539ms         7.02%       1.539ms      64.131us            24
                               aten::mul  ...       1.335ms         6.09%       1.335ms       4.964us           269
                             aten::copy_  ...       1.270ms         5.80%       1.270ms       3.726us           341
                     aten::_safe_softmax  ...       0.000us         0.00%       1.254ms      52.247us            24
Self CPU time total: 76.688ms
Self CUDA time total: 21.913ms

===== DECODE (1 token): 1341 GPU kernels, total kernel time 8.99 ms =====
                                    Name  ...   Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls
                            aten::linear  ...       0.000us         0.00%       7.995ms      47.305us           169
                            aten::matmul  ...       0.000us         0.00%       7.569ms      52.202us           145
                                aten::mm  ...       5.773ms        64.20%       7.351ms      75.781us            97
_ZN7cutlass7Kernel2I68cutlass_80_wmma...  ...       2.576ms        28.65%       2.576ms      53.673us            48
                   Lazy Function Loading  ...       1.611ms        17.92%       1.611ms     201.430us             8
_ZN7cutlass7Kernel2I68cutlass_80_wmma...  ...       1.515ms        16.85%       1.515ms       1.515ms             1
_ZN8internal5gemvx6kernelIii13__nv_bf...  ...       1.320ms        14.68%       1.320ms      55.021us            24
      aten::scaled_dot_product_attention  ...       0.000us         0.00%       1.116ms      46.506us            24
_ZN8internal5gemvx6kernelIii13__nv_bf...  ...     952.713us        10.59%     952.713us       9.924us            96
                             aten::copy_  ...     749.085us         8.33%     749.085us       2.785us           269
                             aten::addmm  ...     591.780us         6.58%     643.812us       8.942us            72
Self CPU time total: 113.626ms
Self CUDA time total: 8.993ms

Chrome trace of the decode step: C:\Users\<you>\llm-lab\results\m03_profile_decode_trace.json
```

(The CPU columns are omitted here for width; the script prints them.) What the profile teaches:

* **One decode step launches 1,341 GPU kernels** for a 24-layer model: ~56 per layer. Eager Hugging Face code
  splits RMSNorm, RoPE, bias adds, casts and cache updates into many small kernels (`aten::copy_` alone: 269
  launches averaging 2.8 µs).
* **Kernel time is 9.0 ms per decode token, of which 1.6 ms is one-time "Lazy Function Loading"** (CUDA loading
  kernel code the first time a new shape appears; a second decode step would not pay it). So the GPU is busy for
  ~7.4 ms per token. Lesson 3.4 measures the real decode speed of this model in Transformers: 17.7 tok/s =
  56 ms per token. **The GPU is idle ~85% of the time; the CPU (Python + launch overhead for 1,341 kernels) is the
  bottleneck.** (The profiler itself inflates CPU time to 114 ms here; that is why we time without it.)
* **The GEMMs in decode are GEMV kernels** (`gemvx`) and small CUTLASS kernels; in prefill they are big tensor-core
  GEMMs (`ampere_bf16_s1688gemm_bf16_128x128` — cuBLAS reuses Ampere-generation kernels on Ada; the name says
  "BF16 inputs, 16×8×8 MMA, 128×128 tiles").
* **Prefill attention ran on the SDPA *math* fallback** (`_scaled_dot_product_attention_math`, with explicit
  `bmm` + `_safe_softmax`, and an FP32 `sgemm`), not on a fused FlashAttention/memory-efficient kernel. The math
  path materializes the full attention-score matrix, so its cost grows with context² — visible in lesson 3.4
  where prefill throughput *drops* from 512 to 2,048 tokens. Why the fused kernels were not selected, and how to
  check and force SDPA backends, is Module 8 (lesson 8.1).
* **Prefill: 1,533 kernels, 21.9 ms of GPU time for 256 tokens** = 0.086 ms per token, vs 7.4 ms per token for
  decode: an 86× per-token difference, from batching 256 tokens into one set of GEMMs.

## 6. Performance implications

* **Use BF16 (or FP16) for any GPU inference;** FP32 leaves 85% of the tensor-core throughput unused and doubles
  the bytes per weight. FP8 compute doubles prefill throughput again on cc ≥ 8.9 when the engine supports it.
* **Prefill is compute-bound, decode is memory- or launch-bound.** The M-sweep shows a 0.5B-class layer
  processes 64 tokens in the same time as 1. That is why time-to-first-token for a 500-token prompt is not
  500 × the time per generated token.
* **Small models on fast GPUs are launch-bound in eager PyTorch.** 1,341 kernels × ~17 µs each puts a
  ceiling of ~44 tok/s on this laptop's decode regardless of the GPU; CUDA graphs, `torch.compile`, or C++ runtimes
  (llama.cpp, vLLM) remove most of it.
* **Pad shapes to multiples of 64** in anything you design (LoRA ranks, vocab extensions, hidden sizes); odd
  shapes cost 10–25% in GEMM throughput.
* **Do not trust GPU-Util as an efficiency metric.** 100% util with 5% of peak bandwidth is common for launch-bound decode.

## 7. Experiments

1. **TF32 on/off on a real model.** Run Qwen2.5-0.5B in FP32 with `torch.set_float32_matmul_precision("highest")`
   vs `"high"`; record prefill time for a 1,024-token prompt and the max logit difference. Expect ~2× faster
   prefill and logit differences around 10⁻²–10⁻¹ (Module 4 explains why).
2. **Find the M where the matmul turns compute-bound.** Run the M-sweep with `--size 2048` (weight 4096²) and with
   `--size 4096`. Predict the crossover from the ridge point (≈ 100 FLOP/byte): M ≈ ridge/1 → around 64–128.
3. **Measure the hidden `.contiguous()`.** Time `x.t().contiguous()` for a 4096×4096 FP16 tensor and compute the
   effective GB/s (it reads and writes 32 MiB each).
4. **Launch-bound check.** In `profile_forward.py`, compare the decode step's total *kernel* time with its wall
   time (add a `timer()`); the difference is CPU overhead and GPU idle time.
5. **CUDA graphs on a model.** Generate 64 tokens with Transformers' static cache and
   `model.forward = torch.compile(model.forward, mode="reduce-overhead")` (Module 8 covers it properly) and compare
   decode tok/s to eager.

## 8. Common mistakes

* **Timing without synchronization** (or with `time.time()` around an async call) — you measure the launch.
* **Not warming up:** the first call includes cuBLAS handle creation, algorithm selection and memory allocation.
* **Quoting sparse or FP16-accumulate datasheet numbers** as the ceiling for an FP16 PyTorch model.
* **Expecting INT4 weights to run on INT4 tensor cores.** Weight-only quantization dequantizes to FP16/BF16 for
  the multiply.
* **Calling `.item()` or printing tensors inside a hot loop**, which inserts a synchronization every iteration.
* **Reading GPU-Util = 100% as "the GPU is saturated."**
* **Assuming the laptop runs at its max boost clock.**

## 9. Best practices

* Time GPU code with CUDA events or `llmlab.measure.timer()` (synchronizes on both ends), with warm-up, and for
  long enough that clocks settle (≥ 1 s).
* Report achieved TFLOPS or GB/s *and* the percentage of the relevant peak, with the measured clock.
* Profile before optimizing: `torch.profiler` for "which ops and how many kernels", Nsight Systems
  (`nsys profile python script.py`) for the CPU/GPU timeline, Nsight Compute (`ncu`) for one kernel's internals.
* Keep tensors contiguous and dimensions 64-aligned in anything you build; check `x.stride()` when a kernel is
  unexpectedly slow.
* For decode-heavy workloads in PyTorch, use static KV caches + CUDA graphs (via `torch.compile`) or a runtime
  that already does (Module 8–9).

## 10. Knowledge checks

1. How many FLOPs is a (1×896) @ (896×4864) matmul? How many bytes of BF16 weight does it read? What is its
   arithmetic intensity?
2. Why does the RTX 4090 list FP16 tensor throughput as both 165.2 and 330.3 TFLOPS? Which one applies to
   PyTorch's `a @ b` in FP16?
3. Why did the 4095-wide matmul run 13% slower than the 4096-wide one?
4. A colleague times `y = model(x)` with `time.perf_counter()` and reports 2 ms for a 7B model on a laptop. What
   is wrong?
5. nvidia-smi reports 98% GPU-Util during batch-1 decode of a 0.5B model. Does that mean the GPU is the
   bottleneck? How would you check?
6. In the M-sweep, why is M = 64 almost as fast as M = 1?
7. *Implementation:* modify `matmul_tflops.py` to test `torch.set_float32_matmul_precision("medium")` (bf16
   internal) and report its TFLOPS next to fp32 and tf32.

<details>
<summary>Answers</summary>

1. FLOPs = 2 × 1 × 4864 × 896 = 8.7 M. Bytes ≈ 896 × 4864 × 2 = 8.7 MB (activations are negligible). Intensity ≈
   1 FLOP/byte → deeply memory-bound (ridge ≈ 100 on the reference GPU, ≈ 165 on a 4090).
2. 165.2 is with FP32 accumulation, 330.3 with FP16 accumulation. PyTorch accumulates FP16/BF16 GEMMs in FP32
   (CUBLAS_COMPUTE_32F), so 165.2 applies.
3. Odd sizes break 16-byte alignment for vectorized loads and waste work in the last tile (tile quantization), so
   cuBLAS uses a less efficient kernel/tiling.
4. No synchronization: the call returned after queuing kernels. Add `torch.cuda.synchronize()` before stopping
   the clock (and warm up).
5. No. GPU-Util only says a kernel was running most of the time. Compare achieved bandwidth (weight bytes ×
   tok/s) with the measured ~180 GB/s, and look at the profiler: if kernel time per token is much less than wall
   time per token, it is launch/CPU-bound.
6. The kernel's time is dominated by reading the 128 MiB weight from VRAM; 64 rows of activations add only 64×
   more FLOPs, still below the ridge point, so the tensor cores finish them while waiting for memory.
7. Add a mode:
   ```python
   if dtype == "fp32-medium":
       torch.set_float32_matmul_precision("medium")
       a, b = torch.randn(m, k, device="cuda"), torch.randn(k, n, device="cuda")
       return lambda: a @ b
   ```
   and reset with `torch.set_float32_matmul_precision("highest")` afterwards. Expect a number close to BF16.
</details>

## References

* NVIDIA, *Ada GPU Architecture whitepaper*, Appendix A (per-dtype peak rates):
  https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf
* NVIDIA, *Matrix Multiplication Background User's Guide* (tile/wave quantization, alignment):
  https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html
* NVIDIA, *cuBLAS documentation*: https://docs.nvidia.com/cuda/cublas/
* NVIDIA, *NVML API reference — `nvmlDeviceGetUtilizationRates`* (definition of GPU utilization):
  https://docs.nvidia.com/deploy/nvml-api/
* PyTorch, *CUDA semantics — asynchronous execution, TF32, CUDA graphs*: https://pytorch.org/docs/stable/notes/cuda.html
* PyTorch, `torch.set_float32_matmul_precision`:
  https://pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html
* PyTorch, *torch.profiler*: https://pytorch.org/docs/stable/profiler.html
* NVIDIA Nsight Systems: https://developer.nvidia.com/nsight-systems

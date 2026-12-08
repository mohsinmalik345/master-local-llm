# Lesson 8.1 — FlashAttention & SDPA backends

> **Track notes:** The algorithm demo (`tiled_attention.py`) runs anywhere (CPU, CUDA, MPS). The SDPA backend benchmark
> needs an NVIDIA GPU; on Apple, `F.scaled_dot_product_attention` uses Metal kernels and `sdpa_kernel` backends other
> than `MATH` do not apply. The FlashAttention packages (`flash-attn`, FA3, FA4) are Linux-first: 🔒 Requires: Linux (or
> WSL2) + Ampere/Ada/Hopper/Blackwell GPU. On **NVIDIA Windows** the PyTorch wheel has no built-in flash kernel (we show
> this) but cuDNN and memory-efficient kernels give the same O(N) memory behaviour.
> **Prerequisites:** 2.2 (self-attention & causal masking), 3.2–3.4 (memory hierarchy, bandwidth, why decode is
> bandwidth-bound), 7.1–7.2 (KV cache). **Effort:** 3–4 hours.

## 1. Learning objectives

After this lesson you can:

1. Write down the FLOPs and the memory traffic of standard ("naive") attention and explain why its *memory*, not its
   arithmetic, is what breaks long prompts.
2. Explain FlashAttention's three ideas — **tiling**, **online softmax** and **IO-awareness** — and implement the
   algorithm in ~30 lines of PyTorch that provably gives the same output as naive attention.
3. Say what FlashAttention-2, -3 and -4 changed, which GPUs each supports (as of December 2026), and why your laptop
   might not be able to use any of them directly.
4. Use `torch.nn.attention.sdpa_kernel` to force each PyTorch SDPA backend (math / flash / efficient / cuDNN), measure
   them, and read the kernel names in `torch.profiler`.
5. Choose an `attn_implementation` in Hugging Face Transformers 5.x and predict the effect on prefill, decode and VRAM.

## 2. Conceptual explanation

### 2.1 Attention, restated

For one head, given queries `Q` (N×d), keys `K` (N×d) and values `V` (N×d):

```
S = Q Kᵀ / √d          (N×N "scores")
P = softmax(S)         (row-wise, after the causal mask sets future positions to −∞)
O = P V                (N×d output)
```

`N` is the number of tokens, `d` the head dimension (64 in Qwen2.5-0.5B, 128 in most 7B+ models). The naive
implementation computes `S` as a full N×N tensor, writes it to VRAM, reads it back for the softmax, writes `P`, reads
it back for the second matmul. In Lesson 2.2 that was fine: N was 10. At N = 8192 one head's `S` is 67 million numbers.

### 2.2 The two kinds of memory on a GPU

Recall from Module 3:

- **HBM / VRAM** (here 6 GiB of GDDR6): large, but every byte costs bandwidth — ~165–180 GB/s measured on the
  reference laptop GPU (Module 3), 3,350 GB/s on an H100 SXM.
- **SRAM** (shared memory + registers, *on* each streaming multiprocessor, SM): tiny — on Ada, 128 KB of combined
  L1/shared memory per SM, of which up to 100 KB can be shared memory — but an order of magnitude faster.

A kernel that reads `Q`, `K`, `V` from VRAM, does all the work on-chip and writes only `O` touches VRAM
`O(N·d)` times. A kernel that writes and re-reads `S` and `P` touches it `O(N²)` times. That is the whole story of
FlashAttention: it is an **IO-aware** algorithm — designed around the cost of moving bytes between memory levels,
not around FLOP count. It performs *the same* FLOPs as naive attention (slightly more, because of rescaling) and
gets the *exact same* answer (up to floating-point rounding): it is not an approximation.

### 2.3 The problem tiling has to solve: softmax needs the whole row

Matrix multiplication tiles easily: `O = P V` can be accumulated block by block. Softmax does not, at first sight:

```
softmax(s)_j = exp(s_j − max(s)) / Σ_i exp(s_i − max(s))
```

needs the row's maximum (for numerical stability) and the row's sum — both depend on *all* N scores. The **online
softmax** trick (Milakov & Gimelshein 2018) removes that dependency: keep a running max `m` and a running sum `l`;
when a new block of scores raises the max, rescale what you already accumulated by `exp(m_old − m_new)`. Section 4
derives it; `online_softmax_1d()` in the code implements it in eight lines.

### 2.4 The family tree

| Kernel | Year | Key idea | GPUs (as of Dec 2026) |
|---|---|---|---|
| Memory-efficient attention (Rabe & Staats; xFormers / CUTLASS "fmha") | 2021 | chunk keys, O(N) memory, log-sum-exp merging | any CUDA GPU (sm50+); PyTorch `EFFICIENT_ATTENTION` |
| FlashAttention (v1) | 2022 | tiling + online softmax in one fused kernel; recompute in backward | Turing/Ampere |
| FlashAttention-2 | 2023 | better work partitioning: parallelise over sequence, fewer non-matmul FLOPs, warps split Q not K | Ampere, Ada, Hopper (`flash-attn` 2.x, Linux; Windows "might work", untested upstream) |
| FlashAttention-3 | 2024 | Hopper-specific: warp specialisation with TMA async copies, overlap softmax with WGMMA matmuls, FP8 | Hopper only (H100/H800), CUDA ≥ 12.3; beta |
| FlashAttention-4 | 2025–26 | written in CuTe-DSL (Python), targets Hopper **and** Blackwell (B200) | `pip install flash-attn-4`; Hopper/Blackwell |
| cuDNN fused attention ("fort_native_sdpa ... flash_fprop") | 2023+ | NVIDIA's own flash-style kernel inside cuDNN 9 | Ampere and newer; PyTorch `CUDNN_ATTENTION` |

The GPU-support column for FA2/FA3/FA4 was checked against the Dao-AILab/flash-attention README on 2026-12-04: FA2
"Ampere, Ada, or Hopper GPUs", FA3 "optimized for Hopper GPUs … requires H100/H800", FA4 "optimized for Hopper and
Blackwell GPUs". No FA5 exists at the time of writing. The paper numbers (FA2: 50–73 % of A100 peak; FA3: up to
~740 TFLOP/s FP16 ≈ 75 % of H100 peak, ~1.2 PFLOP/s FP8) are the authors' published benchmarks, not ours.

**Consequence for the reference machine** (RTX 1000 Ada laptop, Windows): FA3/FA4 cannot run (not Hopper/Blackwell);
FA2 would run on Linux/WSL2 with the `flash-attn` wheel; and PyTorch's own Windows wheel prints *"Torch was not
compiled with flash attention"*. We still get FlashAttention-class behaviour through cuDNN and the memory-efficient
kernel, as the measurements in §5 show.

### 2.5 SDPA: PyTorch's dispatcher

`torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False, scale=None,
enable_gqa=False)` is one function with several implementations behind it (`torch.nn.attention.SDPBackend`):

| Backend | What it is | Constraints (PyTorch 2.8, CUDA) |
|---|---|---|
| `MATH` | the naive composite: matmul → softmax → matmul in ATen ops | none; materialises N×N |
| `FLASH_ATTENTION` | vendored FlashAttention-2 kernel | sm80+, fp16/bf16, head_dim ≤ 256, **not compiled into Windows wheels** |
| `EFFICIENT_ATTENTION` | xFormers/CUTLASS memory-efficient kernel | fp32/fp16/bf16, supports arbitrary masks |
| `CUDNN_ATTENTION` | cuDNN fused flash-style kernel | sm80+, fp16/bf16, recent cuDNN |
| `OVERRIDEABLE` | hook for out-of-tree backends (e.g. other accelerators) | — |

Without a context manager PyTorch tries the fast backends in a priority order and falls back to `MATH` (on the
reference machine the default choice turned out to be `EFFICIENT_ATTENTION`, not the faster cuDNN kernel — §5.2). Inside
`with sdpa_kernel(SDPBackend.X):` only `X` is allowed and an unsupported input raises
`RuntimeError: No available kernel` — which is exactly how you test what your machine supports.

### 2.6 Hugging Face `attn_implementation`

In Transformers 5.25.1 (verified in the installed `modeling_utils.py`, `AttentionInterface._global_mapping`) the
accepted values are:

| `attn_implementation=` | Backend | Needs |
|---|---|---|
| `"eager"` | the model's own Python attention: matmul, explicit mask, softmax in fp32, matmul | nothing |
| `"sdpa"` | `F.scaled_dot_product_attention` (default when available) | PyTorch ≥ 2.x |
| `"flash_attention_2"` | `flash_attn` package | `pip install flash-attn`, Ampere+, Linux |
| `"flash_attention_3"` | FA3 (Hopper) | H100-class GPU |
| `"flash_attention_4"` | FA4 (CuTe-DSL) | Hopper/Blackwell |
| `"flex_attention"` | `torch.nn.attention.flex_attention` (compiled, programmable masks) | torch.compile + Triton |
| `"paged|eager"` | eager over a paged cache, for `generate_batch` / continuous batching | — |
| `"<org>/<repo>[@rev][:fn]"` | a Hub kernel (e.g. `kernels-community/...`) loaded by the `kernels` package | `pip install kernels` |

You can switch at runtime with `model.set_attn_implementation("eager")` (used by `attn_impl_compare.py` so the model is
loaded only once).

## 3. Internal mechanics

### 3.1 Where the bytes go in naive attention

```
            VRAM (HBM)                                   SM (on-chip)
  ┌──────────────────────────┐
  │ Q, K  (N×d)              │ ──read──►  S = QKᵀ  ──write──►  S (N×N) in VRAM
  │ S (N×N)                  │ ──read──►  P = softmax(S) ──write──►  P (N×N) in VRAM
  │ P (N×N), V (N×d)         │ ──read──►  O = PV  ──write──►  O (N×d)
  └──────────────────────────┘
  traffic ≈ 4·N·d + 4·N²  elements per head        peak extra memory ≈ 2·N² elements per head
```

### 3.2 FlashAttention's loop (forward pass, FA2 loop order)

```
for each query block Qi (Br rows)              ← one thread block per (batch, head, Qi): runs in parallel
    load Qi into SRAM; m = −∞, l = 0, acc = 0
    for each key/value block Kj, Vj (Bc rows)  ← streamed through SRAM
        Sij = Qi Kjᵀ / √d                       (Br×Bc, lives in registers/SRAM only)
        m_new = max(m, rowmax(Sij))
        Pij = exp(Sij − m_new)
        l   = exp(m − m_new)·l + rowsum(Pij)
        acc = exp(m − m_new)·acc + Pij Vj
        m   = m_new
    Oi = acc / l ; write Oi to VRAM             ← the only N-sized write
    (also store logsumexp m + log l per row, for the backward pass)
```

Three details matter in practice:

- **Causal skipping.** Blocks entirely above the diagonal are never loaded: about half the work disappears.
  `tiled_attention()` does this with `k_stop`.
- **Backward pass recomputation.** For training, FlashAttention does not store P; it recomputes it from Q, K and the
  saved logsumexp. More FLOPs, far fewer bytes — the trade an IO-aware algorithm makes.
- **Decode is different.** At decode time Nq = 1: there is one query row and N cached keys. The N×N problem is gone;
  the cost is *reading the KV cache* (Lesson 7.2). FlashAttention's tiling still helps by splitting the key
  dimension across SMs ("Flash-Decoding", split-KV) so one query row does not leave 19 of 20 SMs idle.

### 3.3 FlashAttention-2 and -3 in one paragraph each

**FA2** keeps the algorithm and reorganises the work: the outer loop runs over *query* blocks (so different thread
blocks never need to combine partial results), it parallelises over the sequence dimension as well as batch×heads (so
batch-1 long-context runs fill the GPU), and it defers the division by `l` to the end so that the inner loop is almost
pure tensor-core matmul. **FA3** exploits Hopper hardware: the Tensor Memory Accelerator (TMA) copies tiles
asynchronously while *producer* warps load and *consumer* warps compute ("warp specialisation"); two warp groups
ping-pong so one does softmax (on the slow special-function units) while the other does matmul; and FP8 with
"incoherent processing" (a random orthogonal transform that spreads outliers before quantising). None of this exists
on Ada, which is why FA3 is Hopper-only.

### 3.4 What the backends look like in a profile

From the reference run (§5), the kernels `torch.profiler` recorded at N = 4096:

| Backend | CUDA kernel(s) | Note |
|---|---|---|
| math | `aten::bmm` ×2, `aten::_safe_softmax`, `aten::softmax`, masking ops | 5 separate kernels, N×N tensors between them |
| efficient | `fmha_cutlassF_f16_aligned_64x64_rf_sm80` | one fused CUTLASS kernel, 64×64 tiles |
| cudnn | `cudnn_generated_fort_native_sdpa_sm80_flash_fprop_wmma_f16...` | one fused cuDNN flash-style kernel |

`sm80` in a kernel name means "compiled for Ampere and up"; it runs on Ada (sm89) as well.

## 4. Mathematics

### 4.1 Cost of standard attention

Variables: `B` batch, `H` query heads, `N` sequence length, `d` head dimension, `b` bytes per element.

- FLOPs: `QKᵀ` is `2·N·N·d` per head (a multiply and an add per term), `PV` another `2·N·N·d`. Total
  **`F = 4·B·H·N²·d`**; with a causal mask, half the scores are wasted, so useful work is `≈ 2·B·H·N²·d`.
- Peak memory of the materialised score/probability tensors: `M ≈ k·B·H·N²·b` where `k` is how many N×N tensors are
  alive at once (≥ 2: S and P; PyTorch's math path keeps more — mask, fp32 softmax copy).

**Worked example (Qwen2.5-0.5B, one layer, B = 1, H = 14, N = 8192, d = 64, fp16):**

- one N×N tensor: `14 × 8192² × 2 B = 1,879,048,192 B = 1.75 GiB`;
- FLOPs (non-causal): `4 × 14 × 8192² × 64 = 2.41×10¹¹`; causal useful FLOPs `1.20×10¹¹`;
- at the reference GPU's ~18 TFLOP/s fp16 that is ~7 ms of pure compute for the causal case.

Our math-backend measurement at N = 8192 allocated **8,432 MiB extra** — about 4.7 copies of the 1.75 GiB score
matrix — on a 6 GiB GPU. The cuDNN kernel needed **14 MiB** (the output tensor and its log-sum-exp).

### 4.2 Online softmax, derived

Split a row of scores `s` into blocks `s⁽¹⁾, s⁽²⁾`. Define for each block its max `m⁽ʲ⁾` and its local sum
`l⁽ʲ⁾ = Σ exp(s⁽ʲ⁾ − m⁽ʲ⁾)`. The global quantities are

```
m = max(m⁽¹⁾, m⁽²⁾)
l = exp(m⁽¹⁾ − m)·l⁽¹⁾ + exp(m⁽²⁾ − m)·l⁽²⁾
```

because `exp(s − m) = exp(s − m⁽ʲ⁾)·exp(m⁽ʲ⁾ − m)`. The same factor rescales the partial outputs
`o⁽ʲ⁾ = Σ exp(s⁽ʲ⁾ − m⁽ʲ⁾)·v`, so

```
O = [exp(m⁽¹⁾ − m)·o⁽¹⁾ + exp(m⁽²⁾ − m)·o⁽²⁾] / l
```

Processing blocks left to right with a running `(m, l, acc)` is exactly this formula applied incrementally. Every
exponent is ≤ 0, so nothing overflows — the stability of the standard "subtract the max" softmax is preserved.

**Worked example** with scores `[3, 1 | 8, 0.5]` in two blocks of 2:

| step | block | m | l | 
|---|---|---|---|
| 1 | [3, 1] | 3 | e⁰ + e⁻² = 1.1353 |
| 2 | [8, 0.5] | 8 | 1.1353·e⁻⁵ + e⁰ + e⁻⁷·⁵ = 0.00765 + 1 + 0.00055 = 1.00820 |

Direct: `Σ exp(s − 8) = e⁻⁵ + e⁻⁷ + 1 + e⁻⁷·⁵ = 0.006738 + 0.000912 + 1 + 0.000553 = 1.00820`. Same value; the first
block's contribution was computed when the max was still 3 and rescaled by `e⁻⁵` later.

### 4.3 IO complexity

Let `M` be the SRAM size in elements. Dao et al. (2022, Theorem 2) show standard attention needs `Θ(N·d + N²)` HBM
accesses and FlashAttention `Θ(N²·d²/M)`. With `d = 64–128` and `M ≈ 100 KB`, `d²/M` is well below 1, so
FlashAttention moves several times fewer bytes. Our simple traffic model (`hbm_bytes()` in the code, block size 64)
prints, for N = 4096, H = 14, d = 64: naive 1,820 MiB, tiled 910 MiB, of which the score matrix alone is 448 MiB.
The bigger, cleaner win is *capacity*: extra memory goes from `O(N²)` to `O(N)`.

### 4.4 Arithmetic intensity of prefill attention

Arithmetic intensity (AI, Module 13) = FLOPs / bytes. Fused attention reads Q, K, V and writes O:
`4·N·d·b` bytes per head for `4·N²·d` FLOPs → `AI = N / b`. For fp16 (`b = 2`) and N = 4096, AI ≈ 2048 FLOP/byte —
far above the reference GPU's ridge point (~110 FLOP/byte), so fused prefill attention is **compute-bound**. Naive
attention adds `≥ 4·N²·b` bytes of S/P traffic, which caps AI near `d/b = 32` → **memory-bound**. Same FLOPs,
different roofline regime: that is what IO-awareness buys.

## 5. Practical implementation

### 5.1 The algorithm, proven equal to naive attention

[`code/tiled_attention.py`](code/tiled_attention.py) contains `naive_attention`, `tiled_attention` (the loop of §3.2),
`online_softmax_1d` and the traffic model. It compares against naive attention and against
`F.scaled_dot_product_attention`, for causal and non-causal masks and for a decode step (Nq = 1).

```bash
python tools/gpu_lock_run.py python modules/08-inference-optimization/code/tiled_attention.py --seq 4096
```

Output on the reference machine (RTX 1000 Ada Laptop, torch 2.8.0+cu128):

```text
online softmax == softmax (1-D toy): True
device=cuda dtype=torch.float16 shape [B,H,N,d]=[1, 14, 4096, 64] block=64
causal=False  max|tiled-naive|=6.10e-05  max|sdpa-naive|=1.22e-04
causal=True   max|tiled-naive|=2.44e-04  max|sdpa-naive|=9.77e-04
decode step (Nq=1, Nk=4096) max|tiled-naive|=3.05e-05
peak extra memory naive:   1836.0 MiB
peak extra memory tiled:      8.5 MiB
HBM traffic model (fp16, per sequence): naive 1820.0 MiB, tiled 910.0 MiB, score matrix alone 448.0 MiB
```

How to read it: the maximum absolute difference is ~10⁻⁴, the size of one fp16 rounding step for outputs of magnitude
~1 (fp16 has a 10-bit mantissa: spacing 2⁻¹⁰ ≈ 9.8×10⁻⁴ between 1 and 2). The tiled version is *closer* to the fp32
reference than PyTorch's fused kernel because our demo accumulates in fp32 and keeps fp32 tiles. The peak-memory line
is the point of the exercise: **1,836 MiB vs 8.5 MiB** for the same result. (Our naive version builds S in fp32, so
its footprint is 2× the fp16 figure in §4.1.)

The demo is *slower* than the naive version on GPU — every tile is a separate PyTorch op and kernel launch. The speed
of the real kernel comes from doing the whole double loop in one kernel with the tiles in SRAM; Python cannot express
that. Triton or CUDA can (see Experiments).

### 5.2 Measuring every SDPA backend

[`code/sdpa_backends_bench.py`](code/sdpa_backends_bench.py) forces each backend with `sdpa_kernel`, times 10 calls with
CUDA events after a warm-up, records the extra peak memory, and logs every row with `llmlab.measure.save_result`
(`~/llm-lab/results/m08_sdpa_backends.jsonl`). Shapes match Qwen2.5-0.5B (14 heads, d = 64), fp16, causal, batch 1.

```bash
python tools/gpu_lock_run.py python modules/08-inference-optimization/code/sdpa_backends_bench.py \
    --seqs 512 1024 2048 4096 8192 16384 --profile 4096
```

Output on the reference machine:

```text
GPU=NVIDIA RTX 1000 Ada Generation Laptop GPU  torch=2.8.0+cu128  dtype=float16  causal=True  B=1 H=14 d=64
flash compiled into this wheel: False  cuDNN: 91002
   seq   backend        ms  TFLOP/s  extra MiB  note
   512      math     1.134     0.41       39.5
   512 efficient     0.052     9.10        0.9
   512     flash         -        -          -  No available kernel. Aborting execution.
   512     cudnn     0.052     9.01        0.9
  1024      math     4.835     0.39      144.0
  1024 efficient     0.357     5.27        1.8
  1024     cudnn     0.112    16.74        1.8
  2048      math    26.862     0.28      548.0
  2048 efficient     1.710     4.40        3.5
  2048     cudnn     0.340    22.12        3.5
  4096      math   123.842     0.24     2136.1
  4096 efficient     3.562     8.44        7.0
  4096     cudnn     1.178    25.52        7.0
  8192      math  1975.035     0.06     8432.1
  8192 efficient     9.121    13.18       14.0
  8192     cudnn     3.950    30.45       14.0
 16384      math         -        -          -  CUDA out of memory. Tried to allocate 14.00 GiB. ...
 16384 efficient    33.166    14.50       28.0
 16384     cudnn    20.098    23.93       28.0
```

(`flash` printed "No available kernel" at every length; repeated rows are omitted above.) TFLOP/s counts the useful
causal FLOPs `2·B·H·N²·d`.

**Which backend does plain SDPA pick?** A second run added an `auto` row (no `sdpa_kernel` restriction):

```text
   seq   backend        ms  TFLOP/s  extra MiB  note
   512      auto     0.054     8.72        0.9
   512 efficient     0.054     8.74        0.9
   512     cudnn     0.043    10.92        0.9
  2048      auto     0.509    14.76        3.5
  2048 efficient     0.587    12.80        3.5
  2048     cudnn     0.266    28.27        3.5
  8192      auto     9.047    13.29       14.0
  8192      math  1756.080     0.07     8432.1
  8192 efficient     8.087    14.87       14.0
  8192     cudnn     4.520    26.61       14.0
 16384      auto    42.448    11.33       28.0
 16384 efficient    40.310    11.93       28.0
 16384     cudnn    19.661    24.47       28.0
```

`auto` tracks `efficient`, not the faster `cudnn`: on this torch 2.8 Windows build the default priority list puts the
memory-efficient kernel ahead of cuDNN (flash would be first if it were compiled in). Forcing cuDNN with
`with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):` would halve prefill-attention time at 8–16K tokens here — measure
before relying on it, because the priority order and cuDNN's kernel coverage change between releases.

Note also the **run-to-run variation** between the two runs: `efficient` at 2048 tokens took 1.71 ms in the first run
and 0.59 ms in the second; cuDNN 0.34 vs 0.27 ms. A laptop GPU changes clocks with temperature and power state, and
other processes share it. Module 13 (Lesson 13.2) turns this into a methodology: repeated runs, medians and
confidence intervals.

What the numbers say:

1. **Memory.** The fused kernels' extra memory grows *linearly* (0.9 → 28 MiB for 512 → 16384 tokens: ×32 for ×32
   tokens); math grows *quadratically* (39.5 → 8,432 MiB for ×16 tokens: ≈ ×213 ≈ 16² = 256, minus fixed costs).
   At 16K tokens math needs a single 14 GiB allocation and fails.
2. **Speed.** cuDNN is 21× faster than math at 512 tokens and 500× faster at 8192. The 8192-token math row (2 s)
   is far slower than the quadratic trend predicts (~0.5 s). The likely cause: 8.4 GiB does not fit in 6 GiB of VRAM,
   and the Windows WDDM driver's *sysmem fallback* lets CUDA allocations spill into shared system memory over PCIe
   (~6 GB/s here, Module 3) instead of raising OOM. On Linux you would get an OOM error. Treat any "it fits but is
   30× slower" result on Windows as a red flag (the NVIDIA Control Panel setting is *CUDA – Sysmem Fallback Policy*).
3. **cuDNN vs efficient.** Both are O(N) memory, but the cuDNN flash-style kernel reaches 25–30 TFLOP/s at 4–8K
   tokens — above the ~18 TFLOP/s we measured for a plain fp16 matmul in Module 3 (the clocks boost differently and
   the kernel exploits causal skipping; treat cross-benchmark comparisons as ±30 %). The CUTLASS efficient kernel
   (2021-era design, 64×64 tiles) reaches 4–14 TFLOP/s.
4. **Prefill attention is compute-bound** once fused (§4.4): time grows ~4× per doubling of N (3.95 → 20.1 ms for
   8K → 16K is ×5.1, the extra from cache effects and lower clocks under sustained load).

### 5.3 The profiler view

The `--profile 4096` flag prints `torch.profiler` tables (abridged here to the rows that matter):

```text
--- torch.profiler: backend=math (5 calls) ---
aten::_scaled_dot_product_attention_math   CUDA total 585.369ms   5 calls
aten::_safe_softmax                        CUDA total 263.710ms   5 calls
aten::bmm                                  CUDA total 142.596ms  10 calls
aten::softmax                              CUDA total 127.496ms   5 calls
--- torch.profiler: backend=efficient (5 calls) ---
_Z39fmha_cutlassF_f16_aligned_64x64_rf_sm80...   Self CUDA 6.978ms  100.00%   5 calls
--- torch.profiler: backend=cudnn (5 calls) ---
cudnn_generated_fort_native_sdpa_sm80_flash_fprop_wmma_f1...   Self CUDA 4.971ms  100.00%   5 calls
```

Two lessons from the profile: in the math path the **softmax costs more than both matmuls together** (264 + 127 ms vs
143 ms) — a memory-bound elementwise pass over an N×N tensor is slower than the tensor-core matmul that produced it;
and a fused backend is literally one kernel.

### 5.4 The same comparison inside a real model

[`code/attn_impl_compare.py`](code/attn_impl_compare.py) loads Qwen2.5-0.5B-Instruct (bf16) once and, for each
`attn_implementation`, measures a prefill (`model(ids, logits_to_keep=1)`), the decode speed (32 greedy tokens via
`llmlab.measure.time_generate`) and the peak allocator memory; `--profile` prints the top CUDA ops of a 2048-token
prefill for eager vs sdpa.

```bash
python tools/gpu_lock_run.py python modules/08-inference-optimization/code/attn_impl_compare.py --profile
```

Output on the reference machine (first run, all built-in options):

```text
model=Qwen/Qwen2.5-0.5B-Instruct device=cuda dtype=torch.bfloat16 default attn=sdpa
impl               prompt prefill ms prefill tok/s peak GiB decode tok/s
eager                 512       51.3          9989     0.98         18.1
eager                2048      404.6          5062     1.53         18.9
eager                8192    39039.2           210     9.99         17.2
sdpa                  512       63.8          8020     0.98         17.5
sdpa                 2048      600.7          3409     1.51         17.0
sdpa                 8192   102348.0            80     9.33         15.8
flex_attention        512  failed: Cannot find a working triton installation. Either the package is not installed or it is to
flash_attention_2  unavailable: FlashAttention2 has been toggled on, but it cannot be used due to the following error: the package for FlashAt
flash_attention_3  unavailable: FlashAttention3 has been toggled on, but it cannot be used due to the following error: the package for FlashAt
flash_attention_4  unavailable: FlashAttention4 has been toggled on, but it cannot be used due to the following error: the package for FlashAt
```

This contradicts §5.2: `sdpa` is *no better than eager* and both need 9–10 GiB at 8K tokens (on a 6 GiB GPU: the
WDDM sysmem fallback again, hence 39–102 *seconds*). The profiler explains it:

```text
--- sdpa: 2048-token prefill, top CUDA ops ---
aten::scaled_dot_product_attention                 CUDA total 504.131ms   24 calls
aten::_scaled_dot_product_attention_math           CUDA total 504.131ms   24 calls
aten::_safe_softmax                                CUDA total 198.618ms   24 calls
aten::bmm                                          Self CUDA  129.326ms   48 calls
```

Transformers' `sdpa` ran PyTorch's **math** backend. The reason is in the installed
`transformers/integrations/sdpa_attention.py`: for GQA models on CUDA, when no explicit mask is needed it calls SDPA
with `enable_gqa=True` (so K/V heads are not copied). In PyTorch 2.8 only the flash and math backends accept
`enable_gqa=True`; flash is not compiled into the Windows wheel; so the dispatcher falls back to math. On Linux with
the flash kernel present this path is fast.

**The fix is a five-line custom attention function.** `attn_impl_compare.py` registers `sdpa_repeat_kv` with
Transformers' `AttentionInterface` (and the matching mask function with `AttentionMaskInterface`): it expands the 2
KV heads to 14 with `repeat_kv` and calls SDPA *without* `enable_gqa`, which the memory-efficient kernel accepts.
(A `sdpa_cudnn` variant forces the cuDNN backend.) Second run:

```text
impl               prompt prefill ms prefill tok/s peak GiB decode tok/s
sdpa                  512       58.7          8716     0.98         21.4
sdpa                 2048      737.0          2779     1.51         24.6
sdpa                 8192    64916.3           126     9.33         15.8
sdpa_repeat_kv        512       61.3          8357     0.96         17.8
sdpa_repeat_kv       2048      135.4         15120     1.03         18.4
sdpa_repeat_kv       8192      745.2         10993     1.31         16.3
sdpa_cudnn            512  failed: No available kernel. Aborting execution.
```

At 2,048 tokens prefill is **5.4× faster** (737 → 135 ms) and at 8,192 tokens **87× faster** (64.9 s → 0.75 s) with
peak memory 1.31 GiB instead of 9.33 GiB. Repeating KV costs `(14 − 2) × N × 64 × 2 B` per K and V per layer
(25 MiB at 8K tokens, transient) — trivial next to an N×N matrix. Decode speed is unchanged (16–25 tok/s in all
variants): decode has no N×N matrix and is dominated by per-token overhead (Lessons 8.3, 13.4). The cuDNN backend
refused the in-model tensors (bf16, layouts produced by the model's transposes); the standalone benchmark used fp16
contiguous tensors. Run-to-run noise is visible too: plain `sdpa` decode measured 17.0 and 24.6 tok/s at 2,048
tokens in the two runs.

Lesson: **the name of the attention implementation is not evidence of the kernel that ran**. Profile.

## 6. Performance implications

| Quantity | Naive / eager | Fused (FlashAttention, cuDNN, efficient) |
|---|---|---|
| Accuracy | reference | identical up to fp rounding (not an approximation) |
| Extra VRAM at prefill | `O(H·N²)` per layer: 1.75 GiB per N×N tensor at 8K for a 14-head model | `O(H·N·d)`: 14 MiB at 8K |
| Prefill speed | memory-bound, falls off a cliff past VRAM | compute-bound; 20–500× faster on the reference GPU |
| Decode speed (Nq = 1) | small difference: no N×N matrix exists | small difference; split-KV kernels help long contexts |
| Max context on a small GPU | limited by the score matrix | limited by the KV cache and weights |
| KV cache size | unchanged | unchanged — FlashAttention does **not** shrink the KV cache |

Two misconceptions to retire: (1) FlashAttention does not reduce the KV cache (Module 7 tools do that); and (2) it
does not make decode much faster for short contexts, because decode at batch 1 is dominated by reading *weights*
(Lesson 3.4). Its big wins are prefill time and the ability to prefill long prompts at all.

## 7. Experiments

1. **Block size.** Run `tiled_attention.py --block 16`, `--block 128`, `--block 512`. Record the max error (should not
   change) and the peak extra memory (should grow ∝ block²). Why does accuracy not depend on block size?
2. **dtype.** Run `tiled_attention.py --dtype bfloat16`. bf16 has a 7-bit mantissa: predict the error (≈ 2⁻⁸ ≈ 4×10⁻³)
   before running.
3. **Non-causal and batched.** `sdpa_backends_bench.py --no-causal --batch 4 --seqs 1024 4096`. Predict the time
   change vs causal batch 1 (≈ 2× from the mask, ≈ 4× from the batch) and explain deviations.
4. **head_dim.** `--head-dim 128 --heads 12` (Qwen2.5-1.5B shapes). Which backends still work? At equal FLOPs, is
   d = 128 faster or slower per FLOP? (Larger tiles in the d dimension raise arithmetic intensity.)
5. **WDDM fallback.** On Windows, set *CUDA – Sysmem Fallback Policy* to *Prefer No Sysmem Fallback* in the NVIDIA
   Control Panel (requires admin) and re-run the 8192 math row: you should now see an OOM instead of a 2 s result.
6. **Linux track (🔒 Requires: Linux/WSL2 + Ampere+).** `pip install flash-attn --no-build-isolation`, then
   `attn_impl_compare.py --impls sdpa flash_attention_2` and compare prefill time and memory with cuDNN.
7. **Write it in Triton** (🔒 Requires: Linux + `triton`): port `tiled_attention` to a Triton kernel using the official
   "Fused Attention" tutorial as a guide, and compare to SDPA. This is the step from algorithm to IO-aware kernel.

## 8. Common mistakes

- **Believing FlashAttention is approximate.** It is exact; differences are fp rounding of the order shown above.
- **Expecting it to fix decode speed or KV memory.** Different bottlenecks (weights read per token; KV size).
- **Benchmarking without forcing the backend.** `sdpa` silently falls back to `MATH` when an input is unsupported (an
  explicit `attn_mask` with some backends, odd head dims, fp32 for flash). Force the backend or profile it.
- **Not checking that the kernel is compiled in.** `torch.backends.cuda.is_flash_attention_available()` returned
  `False` on the reference Windows wheel; the warning *"Torch was not compiled with flash attention"* is easy to miss.
- **Comparing `eager` vs `sdpa` at 50 tokens** and concluding "no difference". The difference is quadratic in N.
- **Installing `flash-attn` from source on a laptop** without `MAX_JOBS` set: the build can exhaust RAM. Prefer a
  prebuilt wheel matching your torch/CUDA/Python versions.
- **Assuming FA3 works on any new GPU.** FA3 is Hopper-only; consumer Blackwell (sm120) is not Hopper and is not in
  FA3's support list.

## 9. Best practices

- Default to `attn_implementation="sdpa"` (the Transformers default) and verify with the profiler which kernel ran.
- For long prompts, check the attention backend *first*: if the profiler shows `bmm` + `softmax` on N×N tensors, fix
  that before anything else.
- On Linux with Ampere+ GPUs, `flash_attention_2` is a reasonable second option; FA3/FA4 only on Hopper/Blackwell.
- Keep fp16/bf16 for fused kernels; fp32 inputs disable most of them.
- When you write your own attention, implement the online softmax in fp32 accumulators even if inputs are bf16.

## 10. Knowledge checks

1. How much memory does one fp16 N×N attention score tensor need for a 32-head model at N = 32,768, per layer?
2. Why can softmax not be tiled naively, and which two running statistics fix it?
3. Prefill attention with FlashAttention is compute-bound but naive attention is memory-bound, at the same FLOPs.
   Explain with arithmetic intensity.
4. Your Windows laptop prints "Torch was not compiled with flash attention". Does that mean long prompts will use
   O(N²) memory? How would you check?
5. Why does FA3 not run on an RTX 4090?
6. *Implementation:* extend `tiled_attention()` to return the per-row log-sum-exp `m + log(l)` and verify that
   `exp(S − lse)` sums to 1 per row.
7. *Implementation:* modify `sdpa_backends_bench.py` to pass an explicit boolean `attn_mask` instead of `is_causal=True`.
   Which backends still run, and how does memory change?

<details>
<summary>Answers</summary>

1. `32 × 32768² × 2 B = 68,719,476,736 B = 64 GiB` per layer — hence no one materialises it.
2. The normaliser and the max depend on the full row. Keep a running max `m` and running sum `l`; when the max grows,
   rescale old sums (and the output accumulator) by `exp(m_old − m_new)`.
3. Fused: bytes ≈ 4·N·d·b (Q, K, V, O) for 4·N²·d FLOPs → AI ≈ N/b ≫ ridge. Naive: adds ≥ 4·N²·b bytes of S/P
   traffic → AI ≈ d/(b·…) ≈ tens of FLOP/byte, below the ridge.
4. No — cuDNN and memory-efficient backends are O(N). Check with `sdpa_kernel` forcing (as in the bench) or with
   `torch.profiler`: look for `cudnn_..._flash_fprop` or `fmha_cutlass` kernels rather than `bmm` + `softmax`.
5. FA3 uses Hopper-only hardware features (TMA, WGMMA instructions, warp-group specialisation); the 4090 is Ada
   (sm89). Use FA2 or cuDNN there.
6. Add `lse = m + torch.log(l)` per query block and return it; check `torch.exp(s - lse).sum(-1) ≈ 1`.
7. With an explicit mask, flash (where compiled) refuses arbitrary masks; efficient and math accept it; cuDNN supports
   some mask types depending on version. The mask itself adds N² bytes (bool) of input, so memory rises, but the
   fused kernels still avoid N² fp16 intermediates.

</details>

## References

- Dao, Fu, Ermon, Rudra, Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, 2022.
  https://arxiv.org/abs/2205.14135
- Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, 2023.
  https://arxiv.org/abs/2307.08691
- Shah, Bikshandi, Zhang, Thakkar, Ramani, Dao. *FlashAttention-3: Fast and Accurate Attention with Asynchrony and
  Low-precision*, 2024. https://arxiv.org/abs/2407.08608
- Dao-AILab/flash-attention repository (FA2, FA3 `hopper/`, FA4 `flash_attn/cute`): https://github.com/Dao-AILab/flash-attention
- Milakov, Gimelshein. *Online normalizer calculation for softmax*, 2018. https://arxiv.org/abs/1805.02867
- Rabe, Staats. *Self-attention Does Not Need O(n²) Memory*, 2021. https://arxiv.org/abs/2112.05682
- PyTorch docs: `torch.nn.functional.scaled_dot_product_attention` and `torch.nn.attention.sdpa_kernel`.
  https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
- Hugging Face Transformers docs, "Attention backends": https://huggingface.co/docs/transformers/main/en/attention_interface
- NVIDIA Ada tuning guide (shared memory per SM): https://docs.nvidia.com/cuda/ada-tuning-guide/index.html

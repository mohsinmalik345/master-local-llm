# Lesson 5.5 — GGUF & llama.cpp quant types

> **Track notes:** Everything here runs on every track: the `gguf` Python package is pure Python/NumPy, and
> llama.cpp runs on CUDA, Metal, Vulkan, ROCm and CPU. Commands use the prebuilt Windows CUDA build b12952 in
> `~/llm-lab/llama.cpp`; on Linux/macOS drop the `.exe`. **Prerequisites:** Lessons 5.1–5.3. **Effort:** 3–4 hours.

## 1. Learning objectives

1. Describe the **GGUF file layout** (header, metadata key–values, tensor table, aligned tensor data) and read
   any GGUF file with the `gguf` Python package.
2. For the legacy quants (**Q4_0, Q4_1, Q5_0, Q8_0**), the **K-quants** (**Q2_K … Q6_K**) and the **I-quants**,
   state exactly what is stored per block, how the value is reconstructed, and the resulting bits per weight —
   verified against `ggml-common.h` and by decoding real bytes.
3. Explain what **Q4_K_M** vs **Q4_K_S** vs **Q3_K_L** means: which tensors get which type, per the rules in
   llama.cpp's `llama-quant.cpp`.
4. Explain the **importance matrix (imatrix)** and why I-quants need it.
5. Predict and verify the size of a GGUF file — and explain why for Qwen2.5-0.5B the real Q4_K_M file is 38 %
   bigger than the textbook estimate.
6. Describe how llama.cpp executes quantized tensors (mmap, per-type dot-product kernels, 8-bit activation
   re-quantization, partial GPU offload).

## 2. Conceptual explanation

### 2.1 GGUF: one self-contained file

**GGUF** ("GGML Universal File", successor of GGML/GGJT) is the file format of llama.cpp and everything built on it
(Ollama, LM Studio, llama-cpp-python, koboldcpp, GPT4All…). One `.gguf` file contains *everything* needed to run
the model: architecture hyperparameters, tokenizer vocabulary and merges, chat template, and every tensor in its
own (possibly quantized) type. Unlike a Hugging Face checkpoint (config.json + tokenizer.json + safetensors),
nothing else is needed.

```
 ┌──────────────────────────────────────────────────────────────────────────────────────────┐
 │ magic "GGUF" (4 bytes) │ version = 3 (uint32) │ tensor_count (uint64) │ kv_count (uint64)   │
 ├──────────────────────────────────────────────────────────────────────────────────────────┤
 │ metadata KV pairs: key string, value type, value                                          │
 │   general.architecture = "qwen2"        qwen2.block_count = 24     qwen2.context_length = 32768 │
 │   qwen2.embedding_length = 896          qwen2.attention.head_count_kv = 2                 │
 │   general.file_type = 15 (MOSTLY_Q4_K_M) general.quantization_version = 2                 │
 │   tokenizer.ggml.tokens = [151936 strings]   tokenizer.chat_template = "{%- if tools %}…"  │
 ├──────────────────────────────────────────────────────────────────────────────────────────┤
 │ tensor infos: name, n_dims, dims (ne0 = innermost = in_features first!), ggml type, offset │
 │   "blk.0.ffn_down.weight"  [4864, 896]  Q6_K  offset …                                    │
 ├──────────────────────────────────────────────────────────────────────────────────────────┤
 │ padding to general.alignment (default 32 bytes)                                           │
 │ tensor data: each tensor = rows × (row bytes), a row = ne0/block_size consecutive blocks   │
 └──────────────────────────────────────────────────────────────────────────────────────────┘
```

The data section is designed to be **memory-mapped**: llama.cpp `mmap`s the file, so "loading" a model costs
almost no RAM copy and the OS page cache shares it across processes. Tensor names follow llama.cpp's convention
(`token_embd`, `blk.N.attn_q`, `blk.N.ffn_down`, `output_norm`, `output`), not Hugging Face's.

**Dimension order:** GGUF lists `ne0` first, the *contiguous* dimension — for a weight that is `in_features`. A
Hugging Face `down_proj.weight` of shape `(896, 4864)` appears as `[4864, 896]`. Quantization blocks always run
along `ne0`, i.e. along each row's input dimension, exactly like per-group quantization in lesson 5.1.

### 2.2 Three generations of quant types

| Family | Types | Idea | Block |
|---|---|---|---|
| **Legacy** (2023) | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 | uniform per-block quantization; `_0` = symmetric (scale only), `_1` = asymmetric (scale + min) | 32 weights, fp16 scale(s) |
| **K-quants** (June 2023, PR #1684) | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K (+ Q8_K for activations) | **two-level scales**: a 256-weight *super-block* with fp16 scale(s); 8 or 16 *sub-blocks* whose own scales/mins are quantized to 4–8 bits | 256 weights |
| **I-quants** (2024) | IQ1_S, IQ1_M, IQ2_XXS/XS/S/M, IQ3_XXS/XS/S/M, IQ4_XS, IQ4_NL | **non-uniform / vector** codebooks: groups of 4–8 weights encoded jointly as an index into a lattice-derived grid (IQ2/IQ3), or a non-linear 16-level table (IQ4) | 256 (IQ4_NL: 32) |
| Others | TQ1_0, TQ2_0 (ternary), MXFP4 (OCP microscaling FP4), NVFP4, Q1_0 | for natively ternary/FP4-trained models | varies |

The **`_S` / `_M` / `_L` suffixes are not types**: they are *recipes* (file types) that mix several block types,
spending more bits on the tensors that hurt most when quantized (section 3.3).

### 2.3 The importance matrix (imatrix)

`llama-imatrix` runs calibration text through the model and records, for every weight matrix, the **mean squared
activation of each input channel**, `I_k = mean_t x_tk²` (the diagonal of `XᵀX/n` — the same quantity as the
diagonal of GPTQ's Hessian, and close to AWQ's `mean|x|`). `llama-quantize --imatrix file` then chooses each block's
scale (and, for I-quants, each grid point) to minimise the **importance-weighted** error
`Σ_k I_k (w_k − ŵ_k)²` instead of the plain error. It is cheap (one forward pass over ~100 k tokens), works with
every K- and I-quant, and is **required** for the lowest-bit I-quants (IQ1/IQ2; llama-quantize refuses or warns
without it). Introduced in llama.cpp PR #4861 (January 2024).

### 2.4 How llama.cpp runs a quantized tensor

* **Loading:** mmap the file; with `-ngl N` (GPU layers) the tensors of N transformer blocks are copied into VRAM
  in their *quantized* form; the rest stay in RAM and run on the CPU (*hybrid offload*). The token embedding is
  only ever row-gathered (`get_rows`), so it usually stays in host memory.
* **Matmul:** each type has a `vec_dot` routine. The activation vector is first quantized per block to an 8-bit
  "dot type" (`Q8_0`/`Q8_K` on CPU, `Q8_1` on CUDA), then integer dot products are computed block by block and
  multiplied by both blocks' scales (lesson 5.2, section 2.5). For large batches (prompt processing) CUDA uses
  "MMQ" tiled kernels that do the same at tile granularity, or dequantizes to FP16 and calls cuBLAS.
* **Rows must be a whole number of blocks.** K-quants need `ne0 % 256 == 0`; if not, llama-quantize *falls back*
  to a legacy type (Q4_K→Q5_0, Q5_K→Q5_1, Q6_K→Q8_0, Q2_K/Q3_K→Q4_0, per `llama-quant.cpp`). This matters a lot for
  Qwen2.5-0.5B, whose hidden size 896 = 3.5 × 256 (section 5).

## 3. Internal mechanics: byte layouts

All structs below are from `ggml/src/ggml-common.h` (llama.cpp master, fetched December 2026); sizes are confirmed
by `gguf.constants.GGML_QUANT_SIZES` in the installed `gguf` 0.19.0. `ggml_half` = fp16.

### 3.1 Legacy 32-weight blocks

```
block_q8_0  (34 bytes / 32 w = 8.5 bpw)      block_q4_0  (18 bytes / 32 w = 4.5 bpw)
┌────────┬────────────────────────────┐      ┌────────┬────────────────────────────┐
│ d fp16 │ qs[32] int8                │      │ d fp16 │ qs[16]: byte j = w_j (low nibble) │
└────────┴────────────────────────────┘      └────────┴──────── | w_{j+16} (high nibble) ┘
 w = d · q,  d = max|w|/127                    w = d · (q − 8),  d = (signed max)/−8, q ∈ 0..15

block_q4_1  (20 bytes = 5.0 bpw)              block_q5_0  (22 bytes = 5.5 bpw)
┌────────┬────────┬───────────────────┐      ┌────────┬───────────┬─────────────────┐
│ d fp16 │ m fp16 │ qs[16] nibbles    │      │ d fp16 │ qh[4]:    │ qs[16] low      │
└────────┴────────┴───────────────────┘      └────────┴ 5th bits  ┴ nibbles─────────┘
 w = d · q + m   (asymmetric: min, not zero)   w = d · (q − 16),  q = low4 | (bit << 4) ∈ 0..31
```

Note Q4_0 is symmetric but uses all 16 codes: the scale is set by the *signed* extreme value mapped to code 0
(value −8·d), so the grid is −8d … +7d and the extreme lands exactly. Q4_1 stores a float *minimum* `m` rather
than an integer zero point.

### 3.2 K-quants: 256-weight super-blocks with quantized sub-block scales

```
block_q4_K  (144 bytes / 256 w = 4.5 bpw)  — 8 sub-blocks × 32 weights
┌────────┬──────────┬───────────────────────────────┬──────────────────────────────────────┐
│ d fp16 │ dmin fp16│ scales[12]: 8×6-bit scale +   │ qs[128]: 4-bit codes                 │
│        │          │             8×6-bit min       │ (32-byte chunks: low nibbles = sub-block 2k, │
└────────┴──────────┴───────────────────────────────┴  high nibbles = sub-block 2k+1)      ┘
 w = (d · sc_j) · q − (dmin · m_j),   q ∈ 0..15,  sc_j, m_j ∈ 0..63   (j = sub-block index)

block_q5_K  (176 bytes = 5.5 bpw): same as Q4_K + qh[32] (5th bit of each code); q ∈ 0..31
block_q6_K  (210 bytes = 6.5625 bpw) — 16 sub-blocks × 16 weights, symmetric
  ql[128] low 4 bits │ qh[64] high 2 bits │ scales[16] int8 │ d fp16      w = d · scale_j · (q − 32), q ∈ 0..63
block_q3_K  (110 bytes = 3.4375 bpw) — 16 sub-blocks × 16
  hmask[32] high bit │ qs[64] low 2 bits │ scales[12] (16 × 6-bit) │ d fp16      w = d · (sc_j − 32) · (q − 4)
block_q2_K  (84 bytes = 2.625 bpw) — 16 sub-blocks × 16
  scales[16] (4-bit scale | 4-bit min per sub-block) │ qs[64] 2-bit codes │ d fp16 │ dmin fp16
                                                        w = d · sc_j · q − dmin · m_j,  q ∈ 0..3
block_q8_K  (292 bytes): float d, int8 qs[256], int16 bsums[16] — used only for ACTIVATIONS in CPU dot products
```

The 12-byte `scales` field of Q4_K/Q5_K packs eight 6-bit scales and eight 6-bit mins (16 × 6 = 96 bits = 12 bytes).
`get_scale_min_k4(j)` unpacks them: for j < 4 the low 6 bits of bytes j and j+4; for j ≥ 4 a nibble of byte
j+4 plus the top 2 bits of bytes j−4 / j (see `quantlib.q4_k_scale_min`).

**Why two levels?** A Q4_0-style block pays 16 bits of scale per 32 weights (+0.5 bpw). Q4_K pays 6+6 bits of
scale+min per 32 weights plus 32 bits per 256 (+0.5 bpw total), so for the *same* overhead it gets an asymmetric
grid (min + scale) per 32 weights. The sub-block scales are themselves quantized relative to the super-block's
`d`, `dmin` — "double quantization", the same trick bitsandbytes uses for NF4's absmax (lesson 5.4).

### 3.3 The mixes: which tensors get which type

From `llama_tensor_get_type` in `src/llama-quant.cpp` (llama.cpp master, read December 2026); `use_more_bits(i, n)`
is true for the first n/8 layers, the last n/8 layers, and every third layer in between
(`i < n/8 || i >= 7n/8 || (i − n/8) % 3 == 2`) — exactly half of the layers for n = 24:

| File type | default | `attn_v` | `ffn_down` | `attn_output` | `output.weight` |
|---|---|---|---|---|---|
| Q2_K | Q2_K | Q4_K if GQA ≥ 4 else Q3_K | Q3_K | Q3_K | Q6_K |
| Q3_K_S | Q3_K | — | — | — | Q6_K |
| Q3_K_M | Q3_K | Q5_K (first 2 layers), else Q4_K | Q5_K (first n/16), else Q4_K | Q4_K | Q6_K |
| Q3_K_L | Q3_K | Q5_K | Q5_K | Q5_K | Q6_K |
| Q4_K_S | Q4_K | Q5_K (first 4 layers) | Q5_K (first n/8) | — | Q6_K |
| **Q4_K_M** | Q4_K | **Q6_K if use_more_bits** | **Q6_K if use_more_bits** | — | Q6_K |
| Q5_K_S | Q5_K | — | — | — | Q6_K |
| Q5_K_M | Q5_K | Q6_K if use_more_bits | Q6_K if use_more_bits | — | Q6_K |
| Q6_K | Q6_K | — | — | — | Q6_K |

("—" = default type.) `output.weight` becomes Q8_0 instead when its rows are not a multiple of 256. The token
embedding follows the output rule when embeddings are tied; otherwise it keeps the default type. Overrides:
`--output-tensor-type`, `--token-embedding-type`, `--tensor-type name=type`, `--pure` (no mixing).
**Why these tensors?** `attn_v` and `ffn_down` were found empirically (perplexity per tensor) to be the most
sensitive — consistent with our lesson-5.1/5.3 measurements where `v_proj` and `down_proj` had the worst
quantization error — and the output projection directly produces the logits.

### 3.4 I-quants in one picture

```
 IQ2_XXS (2.06 bpw): 256 weights = 32 groups of 8. Each group stores an 8-bit index into a 256-entry grid of
   8-dimensional points (derived from the E8 lattice) + 7 sign bits; groups share 4-bit scales.
 IQ3_XXS (3.06 bpw): groups of 4 indexed into a 256-entry 4-D grid + signs.
 IQ4_NL (4.5 bpw, 32-blocks) / IQ4_XS (4.25 bpw, 256 super-blocks with 6-bit sub-block scales): 4-bit index into
   a fixed NON-LINEAR 16-level table (denser near 0, like NF4) instead of uniform levels.
```

Vector codebooks represent the *joint* distribution of several weights better than independent scalar rounding
at the same bit budget — the idea behind QuIP#/AQLM/QTIP too (EXL3 uses QTIP-style trellis codes, lesson 5.6).
The cost: decoding is a table lookup per group, which is fast on GPUs but slower than K-quants on many CPUs.

## 4. Mathematics

### 4.1 Bits per weight of each block type

`bpw = 8 × block_bytes / block_weights`:

| Type | Bytes / weights | bpw | Breakdown |
|---|---|---|---|
| Q8_0 | 34 / 32 | 8.500 | 32×8 + 16 |
| Q6_K | 210 / 256 | 6.5625 | 256×6 + 16×8 + 16 |
| Q5_0 | 22 / 32 | 5.500 | 32×5 + 16 |
| Q5_K | 176 / 256 | 5.500 | 1280 (5-bit codes) + 96 (8 scales + 8 mins × 6 bits) + 32 (d, dmin) |
| Q4_1 | 20 / 32 | 5.000 | 32×4 + 16 + 16 |
| Q4_0 | 18 / 32 | 4.500 | 32×4 + 16 |
| Q4_K | 144 / 256 | 4.500 | 1024 + 96 + 32 |
| IQ4_XS | 136 / 256 | 4.250 | 1024 + 48 (8 × 6-bit scales) + 16 (d) |
| Q3_K | 110 / 256 | 3.4375 | 768 + 96 + 16 |
| Q2_K | 84 / 256 | 2.625 | 512 + 128 + 32 |
| IQ2_XXS | 66 / 256 | 2.0625 | 512 + 16 |

(From `GGML_QUANT_SIZES`; llama-quantize's own help lists the *mix* sizes for Llama-3-8B: Q4_K_M 4.58 G,
Q5_K_M 5.33 G, Q6_K 6.14 G, Q8_0 7.96 G, Q3_K_M 3.74 G, Q2_K 2.96 G.)

### 4.2 Decoding a Q4_K weight — worked example from a real block

Part C of the script below prints the first super-block of `blk.11.ffn_down.weight` in the official Q4_K_M file:
`d = 2.20537e-05`, `dmin = 0.000164509`, sub-block 0 has 6-bit scale `sc₀ = 58` and min `m₀ = 62`, and the first
code byte is 138 = `0x8A`, whose low nibble is `q = 10`. Therefore

```
step₀   = d · sc₀    = 2.20537e-05 × 58 = 0.00127912
offset₀ = dmin · m₀  = 0.000164509 × 62 = 0.0101995
w₀      = step₀ · q − offset₀ = 0.00127912 × 10 − 0.0101995 = 0.0025917
```

Each of the 32 weights in sub-block 0 is one of 16 values `{−0.0102, −0.0089, …, +0.0090}`; sub-block 1 uses its
own `sc₁ = 63`, `m₁ = 63`. The script checks that our decoder (`quantlib.q4_k_decode`) reproduces
`gguf.quants.dequantize` exactly (max difference 0).

### 4.3 The weighted objective behind imatrix

For one block of weights `w_k` with importances `I_k`, llama.cpp's quantizers search the scale `d` (and min) to
minimise

```
E(d) = Σ_k I_k · (w_k − d · q_k(d))²,      q_k(d) = clamp(round(w_k / d), q_min, q_max)
```

Without an imatrix, `I_k` defaults to a weight-magnitude heuristic (e.g. `w_k²` or a constant). With it, the
scale is pulled towards representing the high-activation channels precisely — the per-block, closed-form cousin
of AWQ. A full GPTQ-style error feedback is *not* performed by llama-quantize.

### 4.4 Predicting a file size

`file ≈ Σ_tensors n_elements × bpw(type) / 8 + metadata`. For the official Qwen2.5-0.5B Q4_K_M file (section 5):
388.0 M elements in Q5_0 × 5.5/8 = 254.4 MiB… summing the type histogram gives 463.0 MiB of tensor data plus 5.6
MiB of metadata (mostly the 151,936-token vocabulary and merges) = 468.6 MiB on disk. ✔

## 5. Practical implementation

[`code/gguf_inspect.py`](code/gguf_inspect.py) opens every Qwen2.5-0.5B GGUF in `~/llm-lab/models/gguf` with
`gguf.GGUFReader`, prints the type histogram and per-role mix, computes bits per weight three ways, compares with
`llmlab.vram.WEIGHT_FORMATS`, decodes blocks by hand, and measures each quantized tensor's real reconstruction
error against the F16 file.

```bash
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/05-quantization/code/gguf_inspect.py
# or any files:  ... gguf_inspect.py ~/llm-lab/models/gguf/quant_lab/*.gguf
```

**Output on the reference machine** (the three files from `Qwen/Qwen2.5-0.5B-Instruct-GGUF`; gguf 0.19.0):

```
=== qwen2.5-0.5b-instruct-fp16.gguf  (1207.8 MiB on disk, 291 tensors, general.file_type=1) ===
  type   tensors params (M)      MiB  bits/w   block layout
  F16        170     630.10  1201.81  16.000   2 bytes / 1 weights
  F32        121       0.07     0.27  32.000   4 bytes / 1 weights
  role mix: token_embd: F16x1; output: F16x1; attn_q: F16x24; attn_k: F16x24; attn_v: F16x24; attn_output: F16x24; ffn_gate: F16x24; ffn_up: F16x24; ffn_down: F16x24
  stored elements 630.2 M (true model params 494.0 M)
  bits/weight: whole file / stored elements = 16.077;  tensor data / stored elements = 16.002;  file / true params = 20.508;  linear layers only = 16.000

=== qwen2.5-0.5b-instruct-q4_k_m.gguf  (468.6 MiB on disk, 291 tensors, general.file_type=15) ===
  type   tensors params (M)      MiB  bits/w   block layout
  Q5_0       133     387.99   254.39   5.500   22 bytes / 32 weights
  Q8_0        13     137.51   139.34   8.500   34 bytes / 32 weights
  Q6_K        12      52.30    40.91   6.562   210 bytes / 256 weights
  Q4_K        12      52.30    28.05   4.500   144 bytes / 256 weights
  F32        121       0.07     0.27  32.000   4 bytes / 1 weights
  role mix: token_embd: Q5_0x1; output: Q8_0x1; attn_q: Q5_0x24; attn_k: Q5_0x24; attn_v: Q8_0x12,Q5_0x12; attn_output: Q5_0x24; ffn_gate: Q5_0x24; ffn_up: Q5_0x24; ffn_down: Q6_Kx12,Q4_Kx12
  stored elements 630.2 M (true model params 494.0 M)
  bits/weight: whole file / stored elements = 6.238;  tensor data / stored elements = 6.163;  file / true params = 7.957;  linear layers only = 5.521

=== qwen2.5-0.5b-instruct-q8_0.gguf  (644.4 MiB on disk, 291 tensors, general.file_type=7) ===
  type   tensors params (M)      MiB  bits/w   block layout
  Q8_0       170     630.10   638.46   8.500   34 bytes / 32 weights
  F32        121       0.07     0.27  32.000   4 bytes / 1 weights
  role mix: token_embd: Q8_0x1; output: Q8_0x1; attn_q: Q8_0x24; attn_k: Q8_0x24; attn_v: Q8_0x24; attn_output: Q8_0x24; ffn_gate: Q8_0x24; ffn_up: Q8_0x24; ffn_down: Q8_0x24
  stored elements 630.2 M (true model params 494.0 M)
  bits/weight: whole file / stored elements = 8.578;  tensor data / stored elements = 8.503;  file / true params = 10.942;  linear layers only = 8.500

=== llmlab.vram.WEIGHT_FORMATS vs real files ===
  file                                   format   table bpw real linear bpw estimate MiB  real MiB   error
  qwen2.5-0.5b-instruct-q4_k_m.gguf      q4_k_m       4.850           5.521        285.6     463.0    -38%
  qwen2.5-0.5b-instruct-q8_0.gguf        q8_0         8.500           8.500        500.6     638.7    -22%

=== Byte-level decoding: quantlib (hand-written) vs gguf.quants.dequantize ===
  Q8_0  qwen2.5-0.5b-instruct-q4_k_m.gguf:output.weight  max |mine - gguf| = 0.000e+00
  Q4_K  qwen2.5-0.5b-instruct-q4_k_m.gguf:blk.11.ffn_down.weight  max |mine - gguf| = 0.000e+00

  First Q4_K super-block of blk.11.ffn_down.weight (144 bytes):
    bytes  0-1   d    (fp16) = 2.20537e-05
    bytes  2-3   dmin (fp16) = 0.000164509
    bytes  4-15  12 bytes = 8 x 6-bit scales + 8 x 6-bit mins: [186, 255, 244, 243, 190, 255, 226, 245, 141, 85, 84, 98]
                 scales = [58, 63, 52, 51, 45, 53, 52, 50]   mins = [62, 63, 34, 53, 40, 53, 53, 54]
                 sub-block 0 step = d*sc0 = 0.00127912, offset = dmin*m0 = 0.0101995
    bytes 16-143 128 bytes of 4-bit codes; first 8 bytes = [138, 150, 80, 121, 120, 166, 151, 197] -> low nibbles [10, 6, 0, 9, 8, 6, 7, 5] (weights 0-7)

=== Reconstruction error vs qwen2.5-0.5b-instruct-fp16.gguf: ||W - W_hat|| / ||W|| (type in brackets) ===
  file                                                token_embd           blk.12.attn_q           blk.12.attn_v         blk.12.ffn_down                  output
  qwen2.5-0.5b-instruct-q4_k_m.gguf                0.0441 [Q5_0]           0.0510 [Q5_0]           0.0499 [Q5_0]           0.0729 [Q4_K]           0.0055 [Q8_0]
  qwen2.5-0.5b-instruct-q8_0.gguf                  0.0055 [Q8_0]           0.0064 [Q8_0]           0.0062 [Q8_0]           0.0055 [Q8_0]           0.0055 [Q8_0]
```

### What this reveals (read carefully — these are real surprises)

1. **The tied embedding is stored twice.** Qwen2.5-0.5B ties its input embedding and LM head (one 151,936 × 896
   matrix, 136 M parameters). The GGUF contains both `token_embd.weight` *and* `output.weight`, so it stores
   630.2 M elements for a 494.0 M-parameter model. In the Q4_K_M file the two copies even have different types
   (Q5_0 and Q8_0). That alone adds ~139 MiB at Q8_0.
2. **"Q4_K_M" for this model is mostly Q5_0.** Every tensor whose rows are 896 wide (q, k, v, o, gate, up, and the
   embeddings) cannot use 256-weight K-quant blocks (896 = 3.5 × 256), so llama-quantize falls back: Q4_K → Q5_0,
   Q6_K → Q8_0 (that is why 12 `attn_v` tensors are Q8_0 — the `use_more_bits` layers wanted Q6_K). Only
   `ffn_down` (rows of 4,864 = 19 × 256) gets real K-quants: Q6_K in the 12 `use_more_bits` layers, Q4_K in the
   other 12. The linear layers average **5.52 bits/weight**, not ~4.85.
3. **`llmlab.vram.WEIGHT_FORMATS` underestimates this file by 38 % (Q4_K_M) and 22 % (Q8_0).** Its per-format
   bits are correct *for the block types* (Q8_0 linear layers measure exactly 8.500), and its Q4_K_M value (4.85)
   is a reasonable Llama-class average, but `weight_bytes()` counts the tied embedding once and cannot know about
   K-quant fallbacks. **Mismatch reported to the course lead**; the general lesson: *for small or unusually
   shaped models, measure the file*. For Llama-3.1-8B (hidden 4096 = 16 × 256, untied embeddings) the table is
   accurate to a few percent.
4. **Real reconstruction errors** match lesson 5.1's predictions: Q8_0 ≈ 0.55–0.64 % relative error on every
   tensor (≈ 44 dB); Q5_0 ≈ 4.4–5.1 %; Q4_K ≈ 7.3 % on `ffn_down` at 4.5 bpw — lower than our RTN 4-bit g32
   asymmetric average (8.4 % at 4.625 bpw) thanks to Q4_K's per-sub-block min and llama.cpp's scale search.

The complete set of mixes for this model, produced with llama-quantize b12952 from the F16 file by
`projects/p2-quantization-lab/gguf_quant_eval.py --steps quantize` (output on the reference machine):

```
quantized Q8_0     in   7.1s ->   644.4 MiB
quantized Q6_K     in   7.8s ->   620.2 MiB
quantized Q5_K_M   in   6.3s ->   498.0 MiB
quantized Q4_K_M   in   4.6s ->   468.6 MiB
quantized Q4_K_S   in   4.7s ->   456.9 MiB
quantized Q4_0     in   3.5s ->   408.9 MiB
quantized Q3_K_M   in   4.2s ->   412.0 MiB
quantized Q2_K     in   3.5s ->   395.9 MiB
imatrix computed on calib_wikitext.txt (40 x 512 tokens) in 12.0s
quantized Q4_K_M-imat  in   5.6s ->   468.6 MiB
quantized IQ4_XS-imat  in  10.5s ->   406.2 MiB
quantized Q3_K_M-imat  in   6.8s ->   412.0 MiB
quantized Q2_K-imat    in   5.6s ->   395.9 MiB
```

Note how compressed the range is: Q2_K is 396 MiB and Q6_K 620 MiB, and **Q3_K_M is larger than Q4_0** — the
fallbacks (896-wide rows → Q4_0/Q5_0/Q8_0) and the duplicated embedding dominate this model's size. Per-tensor mixes
for these files: run `gguf_inspect.py --no-error-table ~/llm-lab/models/gguf/quant_lab/*.gguf` (not yet run on the
reference machine).

### Creating quants yourself

```bash
Q=~/llm-lab/llama.cpp
# plain mixes from the F16 file (never requantize from another quant: --allow-requantize warns about quality)
$Q/llama-quantize.exe ~/llm-lab/models/gguf/qwen2.5-0.5b-instruct-fp16.gguf out-q4_k_m.gguf Q4_K_M
$Q/llama-quantize.exe --dry-run ~/llm-lab/models/gguf/qwen2.5-0.5b-instruct-fp16.gguf Q3_K_M   # size only
# importance matrix from calibration text, then an imatrix-guided quant
$Q/llama-imatrix.exe -m ~/llm-lab/models/gguf/qwen2.5-0.5b-instruct-fp16.gguf -f calib.txt -o imatrix.gguf -c 512 --chunks 40 -ngl 99
$Q/llama-quantize.exe --imatrix imatrix.gguf ~/llm-lab/models/gguf/qwen2.5-0.5b-instruct-fp16.gguf out-iq4_xs.gguf IQ4_XS
# custom mix: keep embeddings and output at Q8_0, everything else Q4_K (falls back where shapes require)
$Q/llama-quantize.exe --token-embedding-type q8_0 --output-tensor-type q8_0 in-f16.gguf out.gguf Q4_K_M
```

`projects/p2-quantization-lab/gguf_quant_eval.py` automates all of this.

## 6. Performance implications

* **Memory = file size + KV cache + compute buffers.** llama.cpp's load log reports them per device
  (`CUDA0 model buffer size`, `KV buffer size`, `compute buffer size`); Project 2 parses and records them.
* **Speed** follows bytes for decode (bandwidth-bound) but kernel efficiency differs by type: Q4_0/Q8_0 have the
  simplest, often fastest kernels; K-quants are close; I-quants are fast on GPUs but slower on CPUs (table
  lookups). For prompt processing on GPU, all types are dequantized/processed in tiles and run at a large fraction
  of FP16 tensor-core speed. Lesson 5.7 measures pp512/tg128 for every type on the reference GPU.
* **Quality ranking** (Llama-3-8B numbers from llama-quantize's own help text, Δ perplexity vs F16): Q8_0 +0.003,
  Q6_K +0.022, Q5_K_M +0.057, Q4_K_M +0.175, Q4_K_S +0.269, Q4_0 +0.469, Q3_K_M +0.657, Q3_K_S +1.63, Q2_K +3.52.
  Small models lose much more (lesson 5.7 measures 0.5B).
* **Hybrid CPU/GPU:** `-ngl` lets a model larger than VRAM run with some layers on the CPU; every CPU-resident
  layer runs at CPU memory bandwidth (~50–90 GB/s on DDR5 laptops), so speed drops roughly in proportion to the
  fraction of bytes left on the CPU.

## 7. Experiments

1. **Fallback check.** `llama-quantize --dry-run` the F16 file to Q4_K_M and compare its per-tensor log with the
   table above. Then try `--pure Q4_K_M`: what happens to the 896-wide tensors?
2. **Untie the duplicate.** Make a Q4_K_M with `--output-tensor-type q4_k --token-embedding-type q4_k` (both will
   fall back). Record size and perplexity: how much of the file was the duplicated embedding?
3. **Decode every type.** Extend `gguf_inspect.decode_checks` with your own Q6_K or Q5_K decoder and verify it
   against `gguf.quants.dequantize` (the Q6_K layout is in section 3.2).
4. **imatrix domain.** Build one imatrix from WikiText and one from code; quantize Q3_K_M with each; evaluate
   perplexity on both text types.
5. **Llama-shaped model.** If you can download a small model whose hidden size is divisible by 256 (e.g.
   Llama-3.2-1B, hidden 2048 — gated, needs a Hugging Face licence acceptance), repeat the inspection and confirm
   the mix table applies without fallbacks.

## 8. Common mistakes

* **Treating Q4_K_M as "4-bit".** It is a recipe averaging ~4.6–4.9 bpw on Llama-class models — and 5.5+ on
  models whose hidden size is not a multiple of 256.
* **Requantizing a quantized GGUF** (Q8_0 → Q4_K_M). Errors compound; always start from F16/BF16/F32.
* **Comparing perplexities across different `-c`, chunk counts, texts or tokenizers.** Only compare runs with
  identical settings (lesson 5.7).
* **Using IQ2/IQ1 without an imatrix**, or with a tiny/irrelevant one.
* **Assuming the HF parameter count gives the GGUF size** when embeddings are tied — the GGUF may store both.
* **Reading `ne` dimensions as PyTorch shapes.** GGUF lists the contiguous dimension first.

## 9. Best practices

* Default local choice: **Q4_K_M** (or IQ4_XS with an imatrix) for ≥ 7B models; **Q5_K_M/Q6_K** when VRAM allows
  or the model is small (< 3B); **Q8_0** as the "practically lossless" reference.
* Make imatrix quants for anything at or below ~4 bpw; calibrate on text resembling your workload.
* Always record: llama.cpp build, quant type, imatrix source, and the measured file size.
* Validate with `llama-perplexity --kl-divergence` against the F16 model (lesson 5.7) — KL is more sensitive than
  perplexity and needs fewer tokens.

## 10. Knowledge checks

1. How many bytes does a Q4_K super-block take, and how do they split between codes, sub-block scales/mins and
   super-block scales?
2. Why can't `blk.N.attn_q.weight` of Qwen2.5-0.5B be stored as Q4_K, and what does llama-quantize do instead?
3. In a 32-layer model quantized to Q4_K_M, which layers' `ffn_down` get Q6_K?
4. What does the importance matrix contain, and how is it used during quantization?
5. Decode: Q8_0 block with `d = 0.0021` (fp16) and code −37. Q4_0 block with `d = −0.0125` and nibble 3.
6. *Implementation:* write `q6_k_decode(raw)` from the struct in section 3.2 and check it against
   `gguf.quants.dequantize(raw, GGMLQuantizationType.Q6_K)` on `blk.0.ffn_down.weight` of the Q4_K_M file.

<details>
<summary>Answers</summary>

1. 144 bytes: 128 bytes of 4-bit codes (256 × 4 bits), 12 bytes of 6-bit scales and mins (8 + 8 values × 6 bits),
   4 bytes for the fp16 `d` and `dmin`. 144 × 8 / 256 = 4.5 bpw.
2. Its rows have 896 elements; K-quant blocks need multiples of 256. llama-quantize falls back to Q5_0 (the
   fallback for Q4_K), a 32-weight legacy type.
3. `use_more_bits(i, 32)`: i < 4, i ≥ 28, or (i − 4) % 3 == 2 → layers 0–3, 6, 9, 12, 15, 18, 21, 24, 27, 28–31
   (16 of 32).
4. Per weight matrix, per input channel, the mean squared activation over calibration tokens (diag of XᵀX/n). It
   weights the per-block quantization error so scales (and I-quant grid choices) favour high-activation
   channels.
5. Q8_0: `w = d·q = 0.0021 × (−37) = −0.0777`. Q4_0: `w = d·(q − 8) = −0.0125 × (3 − 8) = +0.0625`.
6. Split each 210-byte block into `ql[128]`, `qh[64]`, `scales[16]` (int8), `d` (fp16); for each 128-weight half,
   weights l = 0..31 take `ql` low/high nibbles at offsets 0 and 32 and 2-bit fields from `qh` at shifts 0, 2, 4,
   6; `w = d · scales[sub] · (q − 32)`. The reference implementation is `gguf/quants.py: Q6_K.dequantize_blocks`.
</details>

## References

* GGUF specification. https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
* `ggml/src/ggml-common.h` (block structs). https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h
* `src/llama-quant.cpp` (mix rules, fallbacks). https://github.com/ggml-org/llama.cpp/blob/master/src/llama-quant.cpp
* K-quants PR #1684 (ikawrakow). https://github.com/ggml-org/llama.cpp/pull/1684
* Importance matrix PR #4861. https://github.com/ggml-org/llama.cpp/pull/4861
* `tools/quantize/README.md` and `tools/imatrix/README.md` in llama.cpp.
* `gguf` Python package (gguf-py). https://github.com/ggml-org/llama.cpp/tree/master/gguf-py
* Tseng et al., *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*, 2024
  (E8 lattice codebooks). https://arxiv.org/abs/2402.04396

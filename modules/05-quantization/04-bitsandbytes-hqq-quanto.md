# Lesson 5.4 — bitsandbytes, HQQ, Quanto

> **Track notes:** bitsandbytes 4-bit/8-bit kernels: NVIDIA (Linux, Windows, WSL2); recent releases add CPU,
> Intel XPU and Apple backends with varying coverage — check the docs for your version. HQQ runs wherever PyTorch
> runs (its fast backends are CUDA-only). Quanto is device-agnostic in principle but JIT-compiles C++/CUDA
> extensions (needs `ninja` + a C++ compiler; on the reference Windows machine without Visual Studio it failed —
> section 5). The from-scratch parts of the code run anywhere. **Prerequisites:** Lessons 5.1–5.3.
> **Effort:** 3 hours.

## 1. Learning objectives

1. Explain the three "load-time" quantizers in the Hugging Face ecosystem — **bitsandbytes**, **HQQ**, **Quanto** —
   and why they need no calibration data.
2. Derive the **NF4** code book from normal-distribution quantiles, reproduce bitsandbytes' table to 6e-8, and
   explain **blocksize 64**, **double quantization** and why NF4 is 4.127 bits/weight, not 4.
3. Distinguish **NF4** from **FP4** (and from OCP MXFP4) and say which is better for LLM weights, with measurements.
4. Describe **LLM.int8()**'s storage and run-time behaviour.
5. Explain **HQQ**'s half-quadratic optimisation of the zero point and implement it.
6. Know what each tool stores, how inference uses it, its speed profile and its current maintenance status.

## 2. Conceptual explanation

### 2.1 Load-time, calibration-free quantization

GPTQ and AWQ (lesson 5.3) are *offline* algorithms: run once with calibration data, save a new checkpoint.
**bitsandbytes**, **HQQ** and **Quanto** are designed to quantize *while loading* an ordinary BF16/FP16 checkpoint:

```python
model = AutoModelForCausalLM.from_pretrained(name, quantization_config=BitsAndBytesConfig(load_in_4bit=True, ...))
```

Each `nn.Linear` is replaced, as its weights stream in, by a quantized module (`bnb.nn.Linear4bit`,
`bnb.nn.Linear8bitLt`, `hqq.core.quantize.HQQLinear`, `optimum.quanto.QLinear`). No data, no Hessians, seconds of
work — and the price is that the rounding decisions are purely local (per block), like RTN. The methods differ in
*what grid* they round to (NF4 vs uniform) and *how they choose the scale/zero* (absmax vs optimisation).

Why use them? **Convenience and fine-tuning.** QLoRA (Dettmers et al. 2023, lesson 11.3) trains LoRA adapters on
top of a frozen NF4 base — the dominant way to fine-tune 7B–70B models on one GPU. For pure inference speed,
dedicated runtimes (llama.cpp, ExLlama, vLLM with Marlin) are faster (lesson 5.2 part D, lesson 5.7).

### 2.2 bitsandbytes LLM.int8() (8-bit)

`BitsAndBytesConfig(load_in_8bit=True)` stores each weight matrix as int8 with **one fp32 absmax per output row**
(vector-wise quantization), and at run time applies the **outlier decomposition** of lesson 5.2: input feature
columns with any `|x| > llm_int8_threshold` (default 6.0) are multiplied in fp16, the rest in int8 with per-token
activation scales. It is near-lossless (our part C in 5.2: −0.3 % perplexity) and halves weight memory, but the
outlier bookkeeping makes it slower than FP16 for many shapes.

### 2.3 bitsandbytes 4-bit: NF4 and FP4

`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
bnb_4bit_compute_dtype=torch.bfloat16)`:

* Weights are flattened and cut into **blocks of 64**. Each block stores its **absmax** (largest |w|) and 64 4-bit
  indices into a **16-entry code book** of values in [−1, 1]: `w ≈ absmax · code[index]`.
* **NF4 ("NormalFloat4")** chooses the 16 code values as *quantiles of a normal distribution*, so that if the
  weights in a block are roughly Gaussian, each code is used equally often — the information-theoretically
  optimal use of 16 levels for that distribution. Levels are dense near 0 (where most weights are) and sparse in
  the tails. It is a **lookup table, not a floating-point format** (no sign/exponent/mantissa).
* **FP4** uses an actual tiny float (1 sign, 2 exponent, 1 mantissa bit; bitsandbytes' own variant) as the code
  book: levels {0, 0.0052, 0.167, 0.25, 0.333, 0.5, 0.667, 1} × sign after normalisation — note the odd gap near
  zero. OCP **MXFP4** (E2M1 values {0, 0.5, 1, 1.5, 2, 3, 4, 6} with a shared power-of-two scale per 32) is a
  different, hardware-standard format (lesson 5.6).
* **Double quantization**: the fp32 absmax per 64 weights costs 32/64 = 0.5 bits/weight. QLoRA quantizes those
  absmax values *again*: subtract their mean, store them as 8-bit codes (bitsandbytes' 8-bit "dynamic" map) in
  blocks of 256, with one fp32 scale per 256 absmax values. Cost: 8/64 + 32/(64·256) = 0.127 bits/weight. Saves
  ~0.37 bits/weight (≈ 0.3 GB on a 7B model) at negligible accuracy cost.
* **Compute dtype**: at matmul time, blocks are dequantized to `bnb_4bit_compute_dtype` (use bf16) — weight-only
  W4A16.

### 2.4 HQQ (Half-Quadratic Quantization)

HQQ (Badri & Shaji, Mobius Labs, 2023) keeps uniform asymmetric group quantization (like GPTQ's storage) but
*optimises the zero point* (and optionally the scale) per group to minimise a **robust, sparsity-promoting** error
`‖W − dequant(quant(W))‖_p^p` with `p < 1` (default 0.7), instead of plain min-max. The `p < 1` norm tolerates a
few large errors (outliers) in exchange for fitting the bulk of the weights well. It is solved with
*half-quadratic splitting*: alternate a closed-form shrinkage step and a closed-form zero-point update, ~20
iterations per group. **No calibration data**, and fast — the HQQ authors report quantizing Llama-2-70B in minutes.
Supports 1–8 bits, group sizes 16–256, and several CUDA backends (PyTorch, torchao/GemLite, Marlin, BitBLAS) for
speed; in Transformers via `HqqConfig(nbits=4, group_size=64)`.

### 2.5 Quanto (optimum-quanto)

**optimum-quanto** (Hugging Face) is a PyTorch-native quantization toolkit: `quantize(model, weights=qint4 |
qint8 | qfloat8, activations=None | qint8 | qfloat8)` then `freeze(model)`. Weights are uniform (int2/int4: group
size 128 with scale + shift; int8: per-axis) or FP8; optional activation quantization with calibration. It aims at
*device portability* (CUDA, MPS, CPU) rather than peak speed. **Status (verified December 2026): the repository
README states "This project is currently in maintenance mode"** — fixes only, no major features. Its int4
path JIT-compiles a C++ extension: on the reference Windows machine (no Visual Studio, `ninja` installed but no
compiler) it failed with `ImportError: DLL load failed while importing quanto_cpp`.

## 3. Internal mechanics

### 3.1 Byte layout of a bitsandbytes 4-bit layer (measured, part B)

For `model.layers.12.mlp.down_proj` (896 × 4,864 = 4,358,144 weights):

```
NF4, no double quant                              NF4 + double quant
┌─────────────────────────────────────┐           ┌─────────────────────────────────────┐
│ packed codes  uint8 (2,179,072,1)   │ 2,179,072 │ packed codes  uint8 (2,179,072,1)   │ 2,179,072
│   2 codes per byte                  │           │ absmax  uint8 (68,096)  ← 8-bit codes│    68,096
│ absmax  fp32 (68,096) = n/64        │   272,384 │ absmax2 fp32 (266) = 68,096/256     │     1,064
│ code    fp32 (16)                   │        64 │ code2   fp32 (256)  8-bit dynamic map│     1,024
│                                     │           │ code    fp32 (16)                   │        64
│ total 4.5001 bits/weight            │           │ total 4.1290 bits/weight            │
└─────────────────────────────────────┘           └─────────────────────────────────────┘
LLM.int8(): CB int8 (896, 4864) + SCB fp32 (896,) row absmax = 4,361,728 bytes = 8.0066 bits/weight
```

Note that the packed tensor is a flat `(n/2, 1)` uint8 buffer — the logical shape lives in the `QuantState`
object (`quant_state.shape`, `.blocksize`, `.quant_type`, `.dtype`, `.nested`, `.offset`). When saved with
`save_pretrained`, these become extra tensors such as `weight.absmax`, `weight.quant_map`,
`weight.nested_absmax`, `weight.quant_state.bitsandbytes__nf4` in the safetensors file.

### 3.2 The 4-bit matmul path

```
batch of 1 token  : x (1×K, bf16) ─► gemv_4bit kernel: for each block, read 32 bytes codes + absmax,
                                      look up code[idx]·absmax in registers, FMA with x ─► y
batch of many     : dequantize_4bit(W) ─► temporary bf16 W (N×K) in VRAM ─► cuBLAS GEMM ─► free temp
```

Part D of lesson 5.2 measured both on the reference GPU: the 1-token path ran at ~31 GB/s effective (no faster
than FP16), the 512-token path 1.4× slower than FP16. bitsandbytes optimises for *memory*, not speed.

### 3.3 HQQ's alternating optimisation

```
init (per group): scale s and zero z from min/max (HQQ stores 1/s and keeps z as a FLOAT, not an integer)
repeat ~20 times:
   W_q  = clamp(round(W/s + z))            quantize with current z
   W_r  = (W_q − z)·s                       dequantize
   W_e  = shrink_p(W − W_r, β)              robust "error" estimate: small errors → 0, large ones kept
   z    = mean_group( W_q − (W − W_e)/s )   closed-form zero-point update
   β   ← κ·β                                tighten the splitting (κ = 1.01)
   stop when the mean |W − W_r| stops improving
```

Our `quantlib.hqq_fake_quant` mirrors `hqq.core.optimize.optimize_weights_proximal_legacy` (installed hqq
0.2.8.post1) line by line.

## 4. Mathematics

### 4.1 Building NF4

Goal: 16 values `q₀ < … < q₁₅` in [−1, 1] such that, for normally distributed weights scaled by their block absmax,
each value is used about equally often, **and 0 is exactly representable** (padding and zero weights must stay
zero). QLoRA's construction: take quantiles of N(0, 1) separately for the two halves —

```
positive half: 9 equally spaced probabilities p from `offset` down to 0.5, drop the last (p = 0.5 → 0):
               v⁺ = Φ⁻¹(p),  p ∈ linspace(offset, 0.5, 9)[:-1]           → 8 positive values
negative half: v⁻ = −Φ⁻¹(p),  p ∈ linspace(offset, 0.5, 8)[:-1]          → 7 negative values
add 0, sort, divide by the largest value  → 16 values, max = +1, min = −1 (asymmetric: 8 positive, 7 negative)
offset = 1 − ½(1/32 + 1/30) = 0.9677083
```

Φ⁻¹ is the inverse normal CDF (`torch.special.ndtri`). Why not use p = 1? Φ⁻¹(1) = ∞; the offset is set midway
between the "16-level" and "15-level" choices of the extreme quantile so the largest code sits at Φ⁻¹(0.9677) =
1.848 σ before normalisation. Our `quantlib.nf4_codebook()` reproduces bitsandbytes' hard-coded table to 6e-8
(part A).

### 4.2 Effective bits

```
NF4, fp32 absmax per 64:            4 + 32/64                      = 4.5000 bits/weight
NF4 + double quant:                 4 + 8/64 + 32/(64·256)         = 4.1270 (+ two tiny code tables: 4.1290 measured)
LLM.int8():                         8 + 32/4864 (one fp32 absmax per 4,864-wide row)  = 8.0066 (measured)*
HQQ 4-bit g64 (fp16 scale + zero):  4 + 32/64                      = 4.5   (4.25 with quantized meta, quant_zero/quant_scale)
```

\*`SCB` has one fp32 per *output row* (896 rows of 4,864 inputs): 8 + 32/4864 = 8.0066.

### 4.3 Worked example: NF4 vs INT4 on one block

Block (8 values for brevity): `w = [0.031, −0.012, 0.004, −0.047, 0.019, 0.002, −0.009, 0.025]`, absmax = 0.047.
Normalised: `w/0.047 = [0.660, −0.255, 0.085, −1.000, 0.404, 0.043, −0.191, 0.532]`.

* **NF4** nearest codes (indices): `[14, 4, 8, 0, 12, 8, 5, 13]` → values `[0.7230, −0.2844, 0.0796, −1, 0.4407,
  0.0796, −0.1848, 0.5626]`. Reconstruction (×0.047): `[0.0340, −0.0134, 0.0037, −0.0470, 0.0207, 0.0037, −0.0087,
  0.0264]`; squared-error sum = 1.90e-5 → RMS error 1.54e-3.
* **INT4 symmetric absmax** (levels k/7, k = −7…7): codes `[5, −2, 1, −7, 3, 0, −1, 4]`. Reconstruction:
  `[0.0336, −0.0134, 0.0067, −0.0470, 0.0201, 0, −0.0067, 0.0269]`; squared-error sum = 3.00e-5 → RMS 1.94e-3.

(Checked numerically with `quantlib.nf4_codebook`.) NF4 wins on the small values (0.004, 0.002, −0.009) because its grid is finer near zero — exactly where
bell-shaped weight distributions put most of their mass.

### 4.4 HQQ's objective

For one group with fixed scale `s`, HQQ solves

```
min_z  ‖ W − s·(Q_z(W) − z) ‖_p^p ,   Q_z(W) = clamp(round(W/s + z)),   0 < p < 1
```

Introduce an auxiliary error variable `W_e` and split: `min_{z, W_e} ‖W_e‖_p^p + (β/2)‖W_e − (W − s(Q_z(W) − z))‖²`.
Alternating minimisation gives two closed forms:
(1) `W_e = shrink_p(W − W_r, β) = sign(·) · max(|·| − |·|^{p−1}/β, 0)` (generalised soft-thresholding);
(2) `z = mean(Q_z(W) − (W − W_e)/s)` (a least-squares fit of the zero point to the "inlier" part).
Increasing `β` each iteration (`β ← 1.01β`) gradually enforces `W_e ≈ W − W_r`.

## 5. Practical implementation

[`code/bnb_hqq_quanto.py`](code/bnb_hqq_quanto.py) (CUDA required for the bitsandbytes parts):

```bash
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/05-quantization/code/bnb_hqq_quanto.py
```

**Output on the reference machine** (bitsandbytes 0.50.2, hqq 0.2.8.post1, optimum-quanto 0.2.7):

```
== A. NF4 code book: rebuilt from N(0,1) quantiles vs bitsandbytes ==
index  ours        bitsandbytes
    0  -1.0000000  -1.0000000
    1  -0.6961929  -0.6961928
    2  -0.5250731  -0.5250731
    3  -0.3949175  -0.3949175
    4  -0.2844414  -0.2844414
    5  -0.1847734  -0.1847734
    6  -0.0910500  -0.0910500
    7  +0.0000000  +0.0000000
    8  +0.0795803  +0.0795803
    9  +0.1609302  +0.1609302
   10  +0.2461123  +0.2461123
   11  +0.3379153  +0.3379152
   12  +0.4407098  +0.4407098
   13  +0.5626169  +0.5626170
   14  +0.7229568  +0.7229568
   15  +1.0000000  +1.0000000
max |difference| = 5.96e-08
FP4 (E2M1, bnb variant) levels, normalised: [-1.0, -0.6667, -0.5, -0.3333, -0.25, -0.1667, -0.0052, 0.0, 0.0, 0.0052, 0.1667, 0.25, 0.3333, 0.5, 0.6667, 1.0]
INT4 asymmetric levels, normalised to [-1,1]: [-1.0, -0.8667, -0.7333, -0.6, -0.4667, -0.3333, -0.2, -0.0667, 0.0667, 0.2, 0.3333, 0.4667, 0.6, 0.7333, 0.8667, 1.0]

== B. What bitsandbytes stores for model.layers.12.mlp.down_proj (896 x 4864 = 4,358,144 weights) ==

-- NF4: blocksize=64, quant_type=nf4, nested=False
   packed codes                     shape=(2179072, 1)   dtype=torch.uint8    bytes= 2,179,072
   absmax                           shape=(68096,)       dtype=torch.float32  bytes=   272,384
   code (16-entry map)              shape=(16,)          dtype=torch.float32  bytes=        64
   total 2,451,520 bytes = 4.5001 bits/weight   (bf16: 8,716,288 bytes)

-- NF4 + double quant: blocksize=64, quant_type=nf4, nested=True
   packed codes                     shape=(2179072, 1)   dtype=torch.uint8    bytes= 2,179,072
   absmax                           shape=(68096,)       dtype=torch.uint8    bytes=    68,096
   absmax2 (fp32, per 256 absmax)   shape=(266,)         dtype=torch.float32  bytes=     1,064
   code2 (8-bit map, 256 fp32)      shape=(256,)         dtype=torch.float32  bytes=     1,024
   code (16-entry map)              shape=(16,)          dtype=torch.float32  bytes=        64
   total 2,249,320 bytes = 4.1290 bits/weight   (bf16: 8,716,288 bytes)

-- FP4: blocksize=64, quant_type=fp4, nested=False
   ... (same layout as NF4: 4.5001 bits/weight)

-- LLM.int8(): CB (896, 4864) torch.int8 + SCB (row absmax) (896,) torch.float32 = 4,361,728 bytes = 8.0066 bits/weight; threshold for outlier features = 6.0

== C. Our NF4 vs the bitsandbytes CUDA kernel on down_proj ==
absmax per block identical: True
dequantized weights identical (bf16): 100.000%   max |diff| = 2.98e-08

== D. 4-bit methods on real layers: weight rel.err / layer-output rel.err on 2,048 held-out tokens ==
   quanto skipped: RuntimeError: Ninja is required to load C++ extensions (pip install ninja to get it)
   quanto skipped: ImportError: DLL load failed while importing quanto_cpp: The specified module could not be found.
method                       L2.self_attn.q_proj    L12.self_attn.v_proj       L12.mlp.gate_proj       L12.mlp.down_proj
INT4 RTN asym g64            0.0988 /  0.0751        0.0982 /  0.0975        0.0966 /  0.0631        0.0973 /  0.0946
INT4 RTN sym g64             0.1210 /  0.0928        0.1194 /  0.1200        0.1167 /  0.0751        0.1186 /  0.1154
NF4 b64 (ours)               0.0957 /  0.0716        0.0954 /  0.0872        0.0946 /  0.0642        0.0950 /  0.0918
NF4 b64 + double quant       0.0958 /  0.0716        0.0954 /  0.0872        0.0947 /  0.0643        0.0951 /  0.0919
FP4 b64                      0.1320 /  0.0993        0.1303 /  0.1305        0.1287 /  0.0858        0.1300 /  0.1261
HQQ g64 (ours)               0.0935 /  0.0713        0.0928 /  0.0937        0.0912 /  0.0585        0.0919 /  0.0896
HQQ g64 (hqq lib)            0.0945 /  0.0728        0.0941 /  0.0930        0.0923 /  0.0597        0.0930 /  0.0905
```

### How to read it

* **A:** the quantile recipe reproduces bitsandbytes' NF4 table exactly (float32 rounding only).
* **B:** without double quant, the fp32 absmax costs a full 0.5 bits/weight (4.50 total); double quant brings it
  to 4.13 — matching `llmlab.vram.WEIGHT_FORMATS["nf4"] = 4.127`. LLM.int8() is 8.0066 bits/weight.
* **C:** our 30-line NF4 produces *bit-identical* dequantized weights to bitsandbytes' CUDA kernel on 4.36 M
  weights: NF4 is nothing more than "absmax per 64, nearest of 16 table values".
* **D (all 4-bit, block/group 64):**
  * **NF4 beats symmetric INT4 by ~20 %** and edges out *asymmetric* INT4 (which spends 4 extra bits per group on a
    zero point) on weight error; on output error they trade places by layer.
  * **Double quantization costs nothing measurable** (4th decimal).
  * **bitsandbytes FP4 is the worst grid** (+35–40 % error vs NF4): its levels waste resolution (the 0.0052 code)
    and are too sparse at mid-range. Use NF4.
  * **HQQ has the lowest weight error** and wins on output error on 3 of 4 layers, without any data. Our
    implementation and the hqq library agree to ~1 % (the library computes in fp16 on the GPU).
  * None of these data-free methods closes the gap to GPTQ (lesson 5.3: GPTQ at g128 reached 0.062/0.072/0.049/
    0.091 output error on the same layers at *coarser* groups).
* **Quanto** could not run here (C++ extension build). Whole-model numbers for bnb int8/NF4/FP4 and HQQ are in
  lesson 5.7.

### Using them in Transformers 5.x (verified against the installed source)

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, HqqConfig, QuantoConfig
m8   = AutoModelForCausalLM.from_pretrained(name, device_map="cuda",
          quantization_config=BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0))
mnf4 = AutoModelForCausalLM.from_pretrained(name, device_map="cuda", dtype=torch.bfloat16,
          quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                 bnb_4bit_use_double_quant=True,
                                                 bnb_4bit_compute_dtype=torch.bfloat16))
mhqq = AutoModelForCausalLM.from_pretrained(name, device_map="cuda", dtype=torch.bfloat16,
          quantization_config=HqqConfig(nbits=4, group_size=64))          # skip_modules=['lm_head'] by default
mq   = AutoModelForCausalLM.from_pretrained(name, device_map="cuda", dtype=torch.bfloat16,
          quantization_config=QuantoConfig(weights="int4"))               # needs quanto's C++ extension
print(mnf4.get_memory_footprint() / 2**30, "GiB")
```

All of them leave the embedding and `lm_head` in 16-bit by default.

## 6. Performance implications

| | LLM.int8() | NF4 (+DQ) | FP4 | HQQ 4-bit g64 | Quanto int4 |
|---|---|---|---|---|---|
| bits/weight (linear layers) | 8.007 | 4.50 (4.13) | 4.50 | 4.5 (4.25 with quantized meta) | ~4.25 (g128 scale+shift) |
| Embeddings / lm_head | 16-bit | 16-bit | 16-bit | 16-bit | 16-bit |
| Calibration data | none | none | none | none | none (weights) |
| Quantization time (7B) | seconds at load | seconds at load | seconds | ~1 min | seconds |
| Decode speed vs FP16 (this GPU, part D of 5.2) | 1.2× faster (GEMV) | ≈1× | ≈1× | backend-dependent | slower (not optimised) |
| Prefill speed vs FP16 | faster on INT8 tensor cores if few outliers | 1.4× slower | 1.4× slower | backend-dependent | slower |
| Accuracy (0.5B, layer error) | ≈ lossless | good | poor | best data-free | RTN-like |
| Main use | memory saving, 8-bit inference | **QLoRA**, quick 4-bit loads | legacy | quick high-quality 4-bit, fast backends | portability (MPS/CPU) |

Memory for Llama-3.1-8B (llmlab): NF4 ≈ 5.3 GiB, LLM.int8() ≈ 8.5 GiB (vs 15.0 GiB BF16) — the 16-bit
embeddings (1.05 B parameters = 1.96 GiB) are a large share.

## 7. Experiments

1. **Block size.** Quantize `down_proj` with bitsandbytes at blocksize 32, 64, 128, 256
   (`bnb.functional.quantize_4bit(..., blocksize=)`). Plot error vs effective bits.
2. **A Laplace code book.** Replace normal quantiles with Laplace quantiles in `nf4_codebook` (heavier tails). Is
   it better for `q_proj` (kurtosis 23) than for `down_proj` (kurtosis 5)?
3. **HQQ's p.** Run `hqq_fake_quant` with `lp ∈ {0.4, 0.7, 1.0}` and plot weight MSE vs output error. Does lower `p`
   trade MSE for output error?
4. **HQQ at 3 and 2 bits** vs RTN and GPTQ (lesson 5.3 code) on the same layers.
5. **Outlier threshold in LLM.int8().** Load with `llm_int8_threshold=0` (no decomposition), 6 and 20; compare
   whole-model perplexity with `quantlib.perplexity`.

## 8. Common mistakes

* **Forgetting `bnb_4bit_compute_dtype`.** Leaving it unset can make the matmul run in a slower/less accurate dtype;
  set bf16 on Ampere+ GPUs (fp16 on older ones).
* **Expecting 4-bit bitsandbytes to be fast.** It saves memory; measured decode speed was no better than FP16 here.
* **Comparing NF4 "4-bit" with GGUF Q4_K_M by name.** Different grids, blocks, embedding handling and kernels.
* **Saving a bnb-quantized model and expecting other runtimes to load it.** bnb checkpoints load in Transformers
  (and vLLM's bitsandbytes path); llama.cpp/ExLlama need their own formats.
* **Installing quanto on Windows without a compiler** and assuming int4 works — the extension build fails at run
  time, not at install time.
* **Merging LoRA adapters into an NF4 base directly** — dequantize to BF16 first (lesson 11.4).

## 9. Best practices

* Need to *fine-tune* on one GPU → NF4 + double quant + bf16 compute (QLoRA).
* Need a quick, data-free 4-bit model with good quality in Transformers → HQQ (4-bit, g64), with a fast backend.
* Need near-lossless 8-bit in Transformers → LLM.int8() (memory) — or FP8 on Ada/Hopper GPUs (lesson 5.6) for speed.
* Need speed for local inference → a dedicated runtime and format (GGUF / EXL2/EXL3 / AWQ-Marlin), not load-time
  quantization.
* Pin versions: bitsandbytes and hqq change kernels and defaults between releases.

## 10. Knowledge checks

1. Why does NF4 put more levels near zero than INT4, and why is that good for LLM weights?
2. Compute the effective bits of NF4 with blocksize 128 and double quantization (second-level block 256, fp32).
3. What three things does double quantization store, and what does it save on a 70B model's linear layers (~68 B
   parameters)?
4. Why is NF4 asymmetric (8 positive, 7 negative levels)?
5. HQQ keeps the min-max *scale* but optimises the *zero point*. Why does a float zero point help, and why does
   `p < 1` help with outliers?
6. *Implementation:* add `"bnb-nf4-b32"` to Project 2's `hf_quant_eval.py` using `bnb_4bit_blocksize` if your
   Transformers version exposes it (check `BitsAndBytesConfig` in site-packages; if not, quantize layers manually
   with `bnb.functional.quantize_4bit(blocksize=32)`) and compare KL with blocksize 64.

<details>
<summary>Answers</summary>

1. NF4 levels are normal quantiles, so each level covers an equal share of a Gaussian's probability mass; most
   weights are near zero, so equal-mass bins are narrow there. Uniform INT4 spends as many levels on the rare
   tails as on the crowded centre, so typical small weights get coarser rounding (worked example 4.3).
2. 4 + 8/128 + 32/(128·256) = 4 + 0.0625 + 0.00098 = 4.063 bits/weight.
3. The 8-bit codes of the (mean-subtracted) absmax values, one fp32 scale per 256 absmax values, and the mean
   offset (plus the 8-bit map). It cuts metadata from 0.5 to 0.127 bits/weight: 0.373 × 68e9 / 8 ≈ 3.2 GB.
4. It must represent 0 exactly *and* use all 16 codes; with an exact zero, 15 remaining codes cannot be split
   evenly, so one side gets 8 and the other 7.
5. Min-max zero points must make the extreme values representable; a float zero point lets HQQ shift the grid to
   fit the bulk of the weights better. With `p < 1`, the loss grows sub-linearly in large errors, so a few outliers
   can be "given up" (large error) to reduce the error of the many ordinary weights — which minimises the error
   that matters on average.
6. Expect a small KL improvement at +0.5 bits/weight of absmax overhead without double quant (≈ +0.06 with it).
</details>

## References

* Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, 2023 (NF4, double quantization).
  https://arxiv.org/abs/2305.14314
* Dettmers et al., *LLM.int8()*, 2022. https://arxiv.org/abs/2208.07339
* Dettmers et al., *8-bit Optimizers via Block-wise Quantization*, 2021 (dynamic 8-bit map, blockwise).
  https://arxiv.org/abs/2110.02861
* bitsandbytes docs. https://huggingface.co/docs/bitsandbytes/main/en/index · Transformers bitsandbytes guide
  https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes
* Badri & Shaji, *Half-Quadratic Quantization of Large Machine Learning Models* (blog, 2023).
  https://mobiusml.github.io/hqq_blog/ · code https://github.com/mobiusml/hqq · Transformers HQQ guide
  https://huggingface.co/docs/transformers/main/en/quantization/hqq
* optimum-quanto (maintenance mode). https://github.com/huggingface/optimum-quanto · Transformers guide
  https://huggingface.co/docs/transformers/main/en/quantization/quanto

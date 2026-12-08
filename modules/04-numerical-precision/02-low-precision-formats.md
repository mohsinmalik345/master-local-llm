# Lesson 4.2 — Low-precision formats (FP8, INT8, INT4, INT3, INT2)

> **Track notes:** `dtype_tour.py` runs on the CPU anywhere. `quant_error.py` reads three weight tensors of the lab
> model from its safetensors file on the CPU (no GPU, ~1 s). FP8 *storage* works in PyTorch on any device
> (`torch.float8_e4m3fn`); FP8 *tensor-core math* needs cc ≥ 8.9 (lesson 3.3), FP4 math needs Blackwell
> (🔒 Requires: RTX 50xx / B200-class GPU — emulated here). **Prerequisites:** Lesson 4.1. **Effort:** 2–2.5 hours.

## 1. Learning objectives

1. Decode FP8 E4M3 and E5M2 numbers and explain the OCP FP8 conventions (no infinity in E4M3, a single NaN code).
2. Explain microscaling (MX) formats — MXFP8/MXFP6/MXFP4 with a shared E8M0 scale per 32 values — and NVIDIA's
   NVFP4 (E2M1 with an FP8 scale per 16 values plus a per-tensor scale).
3. Explain integer quantization with a scale (INT8, INT4, INT3, INT2): levels, step size, symmetric vs asymmetric,
   per-tensor vs per-channel vs per-group.
4. Compare dynamic range and precision across all formats, and compute effective bits per weight including scales.
5. Explain with measured numbers why INT8 keeps high accuracy, why INT4 degrades more, and why outliers and scale
   granularity matter more than the bit count alone.

## 2. Conceptual explanation

### Why go below 16 bits?

Lesson 3.4: decode speed ≈ bandwidth / bytes per token. Going from 16 to 8 bits halves the bytes (2× the decode
ceiling and half the memory); to 4 bits, a quarter. Lesson 3.3: FP8 tensor cores also double matmul throughput
over BF16 (38 vs 18 TFLOPS measured on the reference GPU). The price is precision. This lesson describes the
formats; Module 5 describes the algorithms (GPTQ, AWQ, GGUF k-quants…) that choose how to round into them.

### Two families

1. **Low-bit floats** (FP8, FP6, FP4): keep an exponent, so each value carries its own scale. Spacing is
   relative (fine near zero, coarse for big values), which matches the bell-shaped distribution of weights and
   activations.
2. **Integers with an external scale** (INT8, INT4, INT3, INT2): the stored code q is an integer on a uniform
   grid; the real value is `x ≈ scale × (q − zero_point)`. One scale is shared by a group of values (a whole
   tensor, one row/"channel", or a block of 32–128 values).

**Microscaling** formats (MX, NVFP4) combine both: tiny floats *plus* a shared per-block scale.

### FP8: two formats (OCP OFP8 / NVIDIA / Arm / Intel, 2022–2023)

| | E4M3 (`torch.float8_e4m3fn`) | E5M2 (`torch.float8_e5m2`) |
|---|---|---|
| Bits | 1 sign, 4 exponent (bias 7), 3 mantissa | 1 sign, 5 exponent (bias 15), 2 mantissa |
| Max | **448** | **57,344** |
| Min normal / subnormal | 2⁻⁶ = 0.0156 / 2⁻⁹ = 0.00195 | 2⁻¹⁴ = 6.1×10⁻⁵ / 2⁻¹⁶ = 1.5×10⁻⁵ |
| ε | 0.125 | 0.25 |
| Infinity | **none** | yes (IEEE-like) |
| NaN | only S.1111.111 | IEEE-like (exponent all ones, mantissa ≠ 0) |
| Typical use | weights and activations (inference, forward pass) | gradients (training), where range matters more |

E4M3 deviates from IEEE: instead of reserving the whole top exponent for inf/NaN, it reserves a single code
(`S 1111 111`) for NaN and uses the other top-exponent codes as normal numbers. That buys one extra binade, so its
max is 448 instead of 240. The "fn" in PyTorch's name means "finite, NaN only". Casting an out-of-range value to
`float8_e4m3fn` gives **NaN** (no inf to fall back to) — the emulator and PyTorch agree (`dtype_tour.py` shows
1000.5 → NaN) — so **FP8 is always used with a scale** chosen so that the tensor's max maps below 448:
`x_fp8 = cast(x / s)`, `s = amax(|x|) / 448` (per tensor, per channel or per block). (PyTorch also has
`float8_e4m3fnuz`/`float8_e5m2fnuz`, variants without negative zero used by some AMD and Graphcore hardware.)

### Microscaling (OCP MX v1.0, September 2023)

The OCP Microscaling specification defines formats where **a block of k = 32 elements shares one 8-bit scale
in E8M0** (an 8-bit exponent only: the scale is a power of two, 2^(e−127)). Element types:

| MX format | Element | Bits per element incl. scale |
|---|---|---|
| MXFP8 | E4M3 or E5M2 | 8 + 8/32 = 8.25 |
| MXFP6 | E2M3 or E3M2 | 6.25 |
| MXFP4 | E2M1 | 4.25 |
| MXINT8 | 8-bit integer | 8.25 |

**E2M1** (FP4) can represent only ±{0, 0.5, 1, 1.5, 2, 3, 4, 6} — 15 distinct values. The shared power-of-two scale
moves this tiny grid to wherever the block's values live. The spec's scale choice is
`2^(floor(log2(amax)) − emax_elem)` with emax_elem = 2 for E2M1 (6 = 1.5 × 2²); values that land above 6 after
scaling are clamped. OpenAI's gpt-oss models (2025) were released with their MoE weights in MXFP4, and Blackwell
tensor cores execute MX formats natively.

**NVFP4** (NVIDIA, Blackwell) keeps E2M1 elements but changes the scaling: **one FP8 E4M3 scale per 16
elements** (not a power of two, so it fits the block more tightly; smaller blocks adapt to local range) **plus
one FP32 scale per tensor** that keeps the block scales inside E4M3's range. Element value =
`e2m1 × s_block × s_tensor`. Storage: 4 + 8/16 = **4.5 bits per element**. NVIDIA reports ≤ 1% accuracy loss vs
FP8 on DeepSeek-R1 benchmarks (vendor figure; see references).

### Integers with scales

For **b** bits, signed symmetric quantization uses codes −(2^{b−1}−1) … 2^{b−1}−1 (dropping the most negative
code so ±max are symmetric):

| Format | Codes | Distinct levels | Step for weights in [−1, 1] |
|---|---|---|---|
| INT8 | −127 … 127 | 255 | 1/127 = 0.0079 |
| INT4 | −7 … 7 | 15 | 1/7 = 0.143 |
| INT3 | −3 … 3 | 7 | 1/3 = 0.333 |
| INT2 | −1 … 1 (symmetric) or 4 levels asymmetric | 3–4 | 1 |

**Asymmetric (affine) quantization** uses all 2^b codes with a zero point: `x ≈ scale × (q − z)`,
`scale = (max − min) / (2^b − 1)`. It wastes no codes when the data is not centred (common after ReLU-like
activations; less so for weights).

**Granularity** — how many values share a scale:

* **per-tensor**: one scale for millions of weights; one outlier sets the step for all.
* **per-channel** (per output row): a scale per row; standard for INT8 weights.
* **per-group / block** (32, 64, 128 values): the standard for 4-bit (GPTQ/AWQ g128, GGUF blocks of 32/256,
  NF4 blocks of 64). Costs extra bits: a 16-bit scale per 128 weights adds 0.125 bits/weight; per 32 adds 0.5.

### Dynamic range vs precision in one table

Dynamic range here = largest / smallest positive representable magnitude (within one scale):

| Format | Bits | Levels | Range (max/min>0) | Relative step near max |
|---|---|---|---|---|
| FP32 | 32 | ~4.3×10⁹ | ~10⁸³ | 1.2×10⁻⁷ |
| BF16 | 16 | 65,536 | ~10⁷⁸ | 7.8×10⁻³ |
| FP16 | 16 | 65,536 | 65,504 / 5.96×10⁻⁸ ≈ 1.1×10¹² | 9.8×10⁻⁴ |
| FP8 E5M2 | 8 | 256 | 57,344 / 1.5×10⁻⁵ ≈ 3.8×10⁹ | 0.25 |
| FP8 E4M3 | 8 | 256 | 448 / 0.00195 ≈ 2.3×10⁵ | 0.125 |
| INT8 | 8 | 255 | 127 | 1/127 at max, 100% near zero |
| FP4 E2M1 | 4 | 15 | 6 / 0.5 = 12 | 0.33 |
| INT4 | 4 | 15 | 7 | 1/7 at max |
| INT3 | 3 | 7 | 3 | 1/3 |
| INT2 | 2 | 3–4 | 1–3 | — |

With 4 bits there is almost no dynamic range left inside a group; everything depends on the per-group scale.

## 3. Internal mechanics

### Quantize → store → dequantize

```
                        offline (once)                            at inference (every forward pass)
 bf16 weights ──► compute scale per group ──► q = clamp(round(w / s))  ──►  storage: q (b bits) + s (fp16/fp8/e8m0)
                                                                              │
                                    weight-only kernels: w_hat = s × q (in registers) ──► BF16/FP16 tensor-core MMA
                                    FP8/INT8/FP4 compute: activations quantized too ──► low-precision MMA, FP32 acc,
                                                                                         then × s_w × s_x
```

The quantization error per weight is `w − ŵ`; with round-to-nearest it is uniformly distributed in
[−s/2, s/2] for values inside the range, and the clamp adds a large error for values outside it (*clipping*).

### Outliers

LLM weight rows are roughly Gaussian but heavy-tailed: in the lab model, the largest weight in a layer is 12–29
standard deviations from zero (measured below; a Gaussian with this many values would rarely exceed ~5σ). With
absmax scaling, the outlier sets s = max|w|/q_max, and every ordinary weight is quantized with a step sized for
the outlier. INT8's 127 steps leave enough resolution for the bulk anyway; INT4's 7 steps do not: most ordinary
weights round to 0 or ±1 step. Fixes: smaller groups (an outlier only spoils its own group), non-uniform grids
(NF4, FP4, k-quant tables), outlier-aware algorithms (AWQ scales salient channels; GPTQ compensates errors;
LLM.int8() keeps outlier *activation* columns in FP16) — Module 5.

## 4. Mathematics

**Symmetric absmax quantization** with b bits: `q_max = 2^{b−1} − 1`, `s = max|w| / q_max`,
`q = clamp(round(w/s), −q_max, q_max)`, `ŵ = s·q`.
Rounding error per weight ≤ s/2; for uniformly distributed error, RMS error = s/√12.

**SQNR** (signal-to-quantization-noise ratio): `SQNR = 10·log₁₀(Σw² / Σ(w−ŵ)²)` dB. Rule of thumb for a uniform
quantizer over a full-scale uniform signal: **≈ 6.02 dB per bit** (each extra bit halves the step). Relative error
‖w−ŵ‖/‖w‖ = 10^(−SQNR/20).

**Effective bits per weight** = b + (scale bits + zero-point bits)/group size. Examples: INT4 g128 with FP16
scale: 4 + 16/128 = 4.125; MXFP4: 4 + 8/32 = 4.25; NVFP4: 4 + 8/16 = 4.5 (+ negligible per-tensor FP32);
GPTQ g128 with an FP16 scale and a 4-bit zero: 4 + 20/128 = 4.156 (the value `llmlab.vram` uses).

### Worked example: one block of 32 weights with one outlier

Weights ~ N(0, 0.02²) with one outlier 0.15 (7.5σ). Absmax INT4: s = 0.15/7 = 0.0214. A typical weight of
0.0188 → round(0.0188/0.0214) = round(0.878) = 1 → ŵ = 0.0214 (error 0.0026, 14%). A weight of 0.0074 → round(0.35)
= 0 → ŵ = 0 (100% error). Without the outlier, s = max ≈ 0.04/7 = 0.0057 and both weights are represented within
~0.003. INT8: s = 0.15/127 = 0.00118 → 0.0188 → 16 codes → 0.0189 (0.4% error). Output of the script below confirms
these numbers.

### Worked example: memory for a 7B model

7.24 × 10⁹ parameters (Mistral-7B): BF16 14.5 GB; FP8 7.2 GB; INT8 per-channel 7.2 GB; INT4 g128 (4.156 bits)
3.76 GB + embeddings/LM head usually kept in 16-bit (2 × 32,000 × 4,096 × 2 B = 0.52 GB) → ~4.2 GB;
NVFP4 4.07 GB. These are the numbers Module 6 builds on.

## 5. Practical implementation

### 5.1 One block of weights in every integer and 4-bit float format

`dtype_tour.py` part 3 (CPU, instant):

```bash
cd modules/04-numerical-precision/code && python dtype_tour.py
```

**Output on the reference machine (part 3):**

```
== Part 3: one block of 32 weights, integer and microscaled 4-bit formats ==
weights: std 0.02 Gaussian + one outlier of 0.15 at index 7
format                 levels bits/w      scale max abs err  SQNR dB  first 4 dequantized
(original)                                                            [0.01883, -0.02793, -0.01359, 0.00741]
int8 absmax (block 32)    255   8.50    0.00118     0.00058     40.4  [0.0189, -0.02835, -0.01417, 0.00709]   codes [16, -24, -12, 6]
int4 absmax (block 32)     15   4.50     0.0214     0.01038     14.9  [0.02143, -0.02143, -0.02143, 0.0]   codes [1, -1, -1, 0]
int3 absmax (block 32)      7   3.50       0.05     0.02484      7.5  [0.0, -0.05, 0.0, 0.0]   codes [0, -1, 0, 0]
int2 absmax (block 32)      3   2.50       0.15     0.04808      3.7  [0.0, 0.0, 0.0, 0.0]   codes [0, 0, 0, 0]
int4, outlier removed      15   4.50                0.00341     21.2  <- the outlier set the scale for everyone
MXFP4 (E2M1, E8M0/32)      15   4.25                0.02500     15.0  [0.01562, -0.03125, -0.01562, 0.0]
NVFP4 (E2M1, E4M3/16)      15   4.50                0.00724     20.2  [0.0127, -0.02539, -0.0127, 0.0127]

E2M1 (FP4) representable magnitudes: [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
```

* **INT8 (255 levels): 40 dB SQNR, max error 0.0006** — every weight keeps ~2 significant digits.
* **INT4 (15 levels): 14.9 dB** — the first four weights collapse to three values (±0.0214, 0). The outlier forced
  a step of 0.0214, larger than the typical weight (0.02).
* **Removing the outlier gains 6.3 dB at the same 4 bits.** Outlier handling is worth about one bit.
* **INT3 and INT2 destroy the block** (7.5 and 3.7 dB; INT2 symmetric maps every ordinary weight to 0).
* **NVFP4 beats MXFP4 by 5 dB here**: two blocks of 16 instead of one block of 32 isolate the outlier, and the E4M3
  scale is not restricted to powers of two. (MXFP4's max error 0.025 is the outlier itself: 0.15 / 2⁻⁵ = 4.8,
  rounded to E2M1's 4.)

### 5.2 Real weights of Qwen2.5-0.5B: [`code/quant_error.py`](code/quant_error.py)

```bash
python tools/gpu_lock_run.py python modules/04-numerical-precision/code/quant_error.py
```

(It reads three tensors from the cached `model.safetensors` on the CPU.)

**Output on the reference machine:**

```
model.layers.0.mlp.down_proj.weight  shape (896, 4864)  std 0.0182  max|w| 0.3047 (17 sigma)  kurtosis 4.6 (Gaussian = 3)
  format                             bits/weight rel. error  SQNR dB
  bf16 (as stored)                        16.000     0.000%      inf
  fp8 e4m3, per-tensor scale               8.000     2.645%     31.6
  int8 per-tensor                          8.000     3.813%     28.4
  int8 per-channel                         8.003     1.140%     38.9
  int8 group 128                           8.125     0.726%     42.8
  int4 per-tensor                          4.000    66.318%      3.6
  int4 per-channel                         4.003    20.495%     13.8
  int4 group 128                           4.125    13.142%     17.6
  int3 per-tensor                          3.000    96.696%      0.3
  int3 per-channel                         3.003    44.619%      7.0
  int3 group 128                           3.125    30.278%     10.4
  int2 per-tensor                          2.000    99.873%      0.0
  int2 per-channel                         2.003    92.774%      0.7
  int2 group 128                           2.125    77.732%      2.2
  MXFP4 (E2M1, E8M0 scale / 32)            4.250    11.685%     18.6
  NVFP4 (E2M1, E4M3 scale / 16)            4.500     9.430%     20.5

model.layers.12.self_attn.q_proj.weight  shape (896, 896)  std 0.0215  max|w| 0.2598 (12 sigma)  kurtosis 5.3 (Gaussian = 3)
  format                             bits/weight rel. error  SQNR dB
  bf16 (as stored)                        16.000     0.000%      inf
  fp8 e4m3, per-tensor scale               8.000     2.646%     31.5
  int8 per-tensor                          8.000     2.743%     31.2
  int8 per-channel                         8.018     0.916%     40.8
  int8 group 128                           8.125     0.702%     43.1
  int4 per-tensor                          4.000    47.903%      6.4
  int4 per-channel                         4.018    16.610%     15.6
  int4 group 128                           4.125    12.739%     17.9
  int3 per-tensor                          3.000    85.097%      1.4
  int3 per-channel                         3.018    38.358%      8.3
  int3 group 128                           3.125    29.608%     10.6
  int2 per-tensor                          2.000    99.806%      0.0
  int2 per-channel                         2.018    88.594%      1.1
  int2 group 128                           2.125    78.055%      2.2
  MXFP4 (E2M1, E8M0 scale / 32)            4.250    11.695%     18.6
  NVFP4 (E2M1, E4M3 scale / 16)            4.500     9.446%     20.5

model.layers.23.mlp.down_proj.weight  shape (896, 4864)  std 0.0179  max|w| 0.5273 (29 sigma)  kurtosis 4.7 (Gaussian = 3)
  format                             bits/weight rel. error  SQNR dB
  bf16 (as stored)                        16.000     0.000%      inf
  fp8 e4m3, per-tensor scale               8.000     2.651%     31.5
  int8 per-tensor                          8.000     6.703%     23.5
  int8 per-channel                         8.003     1.137%     38.9
  int8 group 128                           8.125     0.714%     42.9
  int4 per-tensor                          4.000    91.571%      0.8
  int4 per-channel                         4.003    20.533%     13.8
  int4 group 128                           4.125    12.940%     17.8
  int3 per-tensor                          3.000    99.597%      0.0
  int3 per-channel                         3.003    45.287%      6.9
  int3 group 128                           3.125    29.946%     10.5
  int2 per-tensor                          2.000    99.958%      0.0
  int2 per-channel                         2.003    93.060%      0.6
  int2 group 128                           2.125    77.778%      2.2
  MXFP4 (E2M1, E8M0 scale / 32)            4.250    11.635%     18.7
  NVFP4 (E2M1, E4M3 scale / 16)            4.500     9.438%     20.5
```

What the real weights say:

1. **Heavy tails are real:** max |w| is 12–29σ, kurtosis 4.6–5.3 (Gaussian = 3).
2. **INT8 is near-lossless with per-channel or group scales: 0.7–1.1% relative error, ~39–43 dB.** That is
   below the noise the model already tolerates (BF16 storage itself has ~0.3% relative rounding error per value).
   Per-tensor INT8 suffers from the 29σ outlier in layer 23 (6.7% error).
3. **FP8 E4M3 with a single per-tensor scale gives 2.65% error regardless of outliers** — its exponent provides
   range *inside* the tensor, so its error is set only by the 3-bit mantissa. Theory: RNE with M = 3 gives a
   relative error uniform in ±2⁻⁴/m for mantissa value m ∈ [1, 2); averaged over log-uniformly spread values the
   RMS is (2⁻⁴/√3) × √0.541 ≈ **2.66%** — exactly what we measured. Per-channel INT8 is more precise; FP8 is more
   robust and runs on FP8 tensor cores.
4. **INT4 per-tensor is unusable (48–92% error)**; per-channel 17–21%; **group 128 ~13%** (≈ 17.8 dB, about 25 dB
   worse than INT8 = 4 bits × 6 dB). This is the precision budget 4-bit methods work with; GPTQ/AWQ/k-quants
   don't reduce this weight-space error dramatically, they place it where it hurts the *output* least (Module 5).
5. **MXFP4 (11.7%) and NVFP4 (9.4%) beat INT4 g128 (13%)** at similar storage: smaller blocks + a non-uniform
   (float) grid that spends levels near zero, where most weights are.
6. **3 and 2 bits:** 30% and 78% error even with group 128. Usable 2–3-bit models need non-uniform codebooks,
   importance matrices and mixed precision (GGUF IQ2/IQ3, Module 5), and still lose noticeably on small models.

## 6. Performance implications

| Format | Bytes/param | Memory vs BF16 | Decode bound vs BF16 | Compute path | Accuracy (typical, heuristic) |
|---|---|---|---|---|---|
| BF16 | 2 | 1× | 1× | BF16 tensor cores | reference |
| FP8 E4M3 (W8A8) | 1 | 0.5× | ~2× | FP8 tensor cores (cc ≥ 8.9): 2× BF16 FLOPS | ≈ lossless for most LLMs with per-channel/block scales |
| INT8 weight-only / W8A8 | ~1 | 0.5× | ~2× | dequant→BF16, or INT8 tensor cores | ≈ lossless (per-channel) |
| INT4 g128 (GPTQ/AWQ) | ~0.52 | 0.26× | ~3.5× (16-bit embeddings remain) | dequant→FP16/BF16 MMA | small loss on 7B+, larger on <3B models |
| NVFP4 / MXFP4 | 0.56 / 0.53 | ~0.27× | ~3.6× | FP4 tensor cores on Blackwell; emulated elsewhere | NVFP4 within ~1% of FP8 on large models (vendor) |
| INT3 / INT2 | 0.4 / 0.27 | 0.2× / 0.13× | 4–6× | dequant | large loss unless codebooks/imatrix; avoid on small models |

The accuracy column is a heuristic summary; Module 12 shows how to measure it (perplexity, KL, task accuracy).
Smaller models are more sensitive: each weight carries more of the function.

## 7. Experiments

1. **E4M3 vs E5M2.** Quantize the real weights with E5M2 instead of E4M3 (edit `fp8_tensor` to divide by 57,344 and
   cast to `torch.float8_e5m2`). Predict the error ratio from the mantissa bits (3 vs 2 → ~2×).
2. **Group-size sweep.** For INT4, measure group sizes 16, 32, 64, 128, 256 on `layers.23.mlp.down_proj`, and plot
   relative error against *effective* bits per weight (4 + 16/g). Where is the knee?
3. **Asymmetric INT2/INT3.** Implement min-max (asymmetric) quantization (`numerics.quantize_asymmetric`
   vectorized) for the real weights. How much does using all 2^b codes help at 2 and 3 bits?
4. **Clip instead of absmax.** For INT4 per-channel, set the scale from the 99.9th percentile of |w| instead of the
   max (clamping outliers). Does the total relative error go down? What happens to the outliers themselves, and
   why might that hurt the model more than the error number suggests?
5. **Bit patterns.** Use `numerics.encode_bits(x, "fp4_e2m1")` for x = 0.3, 0.8, 2.5, 5, 7 and explain each
   rounding.

## 8. Common mistakes

* **Casting to FP8 without a scale.** Values above 448 become NaN in `float8_e4m3fn`; values below ~0.002 become 0.
* **Counting INT4 as exactly 4 bits per weight.** Scales, zero points, and 16-bit embeddings/LM head add 3–20%.
* **Comparing formats by bit count alone.** Granularity (per-tensor vs group 128) changed INT4 error from 92% to 13%
  on the same tensor.
* **Assuming "INT4 model" means INT4 math.** Most 4-bit inference is weight-only: dequantized and computed in FP16/BF16.
* **Treating weight-space error as model accuracy.** 13% relative weight error does not mean 13% worse answers;
  errors partially cancel in dot products and the model is redundant. Measure outputs (lesson 4.3, Module 12).
* **Mixing up E8M0 (power-of-two scale, MX) with E4M3 scale (NVFP4).**

## 9. Best practices

* For **8 bits**, prefer FP8 E4M3 with per-channel/block scales on cc ≥ 8.9 hardware (fast compute + robust
  range), or INT8 per-channel where FP8 is unavailable.
* For **4 bits**, always use small groups (32–128) or block-scaled floats (NVFP4/MXFP4 on Blackwell), and an
  outlier-aware algorithm (Module 5).
* Below 4 bits, only with codebook/importance-aware methods, and only after measuring quality on your task.
* Keep embeddings, LM head and norms in higher precision unless the format is designed for them (GGUF quantizes
  embeddings with its own rules).
* Report formats with their granularity and effective bits ("INT4 g128, 4.16 bpw"), not just "INT4".

## 10. Knowledge checks

1. Why does E4M3 have max 448 while an IEEE-style E4M3 would have max 240?
2. Compute the effective bits per weight of MXFP4 and NVFP4.
3. A row of weights has max |w| = 0.5 and typical |w| ≈ 0.02. With per-row symmetric INT4, what is the step size,
   and what happens to a weight of 0.02?
4. Why does per-tensor FP8 E4M3 give the same ~2.65% error on all three tensors while per-tensor INT8 varies from
   2.7% to 6.7%?
5. How many dB of SQNR would you expect to lose going from INT8 to INT4 with the same granularity? Compare with
   the measured numbers.
6. Name three techniques that reduce the damage outliers do to 4-bit quantization.
7. *Implementation:* write `int_quant_error(w, bits, group)` in PyTorch that returns relative error for an
   *asymmetric* quantizer, and compare with `int_absmax` from `quant_error.py` at 3 bits, group 128.

<details>
<summary>Answers</summary>

1. IEEE-style reserves the whole top exponent (1111) for inf/NaN, so the largest normal is 1.875 × 2^(14−7) = 240.
   OCP E4M3 reserves only the single code S.1111.111 for NaN and has no infinity, so exponent 1111 holds normal
   numbers up to 1.75 × 2^(15−7) = 448.
2. MXFP4: 4 + 8/32 = 4.25. NVFP4: 4 + 8/16 = 4.5 (+ 32 bits per tensor, negligible).
3. s = 0.5/7 = 0.0714. 0.02/0.0714 = 0.28 → rounds to 0 → the weight becomes 0 (100% error). Most typical weights
   of the row are zeroed.
4. FP8 has an exponent: each value gets its own scale within the tensor, so relative error is set by the 3-bit
   mantissa (roughly constant), not by the ratio of outlier to typical value. INT8 is a uniform grid: its step is
   set by the per-tensor max, so a 29σ outlier coarsens the grid for everyone.
5. 4 fewer bits × ~6 dB = ~24 dB. Measured (group 128): 42.8 → 17.6 dB (25.2 dB) and 43.1 → 17.9 (25.2); per-channel
   38.9 → 13.8 (25.1). Matches the rule well.
6. Smaller groups/blocks; non-uniform grids (NF4, FP4, k-quant lookup); activation-aware scaling (AWQ),
   error-compensating rounding (GPTQ); keeping outliers in higher precision (LLM.int8(), mixed-precision GGUF);
   rotations that spread outliers (QuaRot/SpinQuant, Module 5).
7. ```python
   def int_quant_error(w, bits, group):
       g = w.reshape(-1, group)
       lo, hi = g.amin(1, keepdim=True), g.amax(1, keepdim=True)
       s = (hi - lo).clamp_min(1e-12) / (2**bits - 1)
       z = torch.round(-lo / s)
       wq = (torch.clamp(torch.round(g / s) + z, 0, 2**bits - 1) - z) * s
       return float((g - wq).norm() / g.norm())
   ```
   Asymmetric uses 8 levels instead of 7 at 3 bits; expect a modest improvement (a few % relative error), paid for
   with a zero point per group.
</details>

## References

* Open Compute Project, *OCP 8-bit Floating Point Specification (OFP8) rev 1.0*, and *OCP Microscaling Formats
  (MX) Specification v1.0* (Sept 2023): https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
* P. Micikevicius et al., *FP8 Formats for Deep Learning*, 2022: https://arxiv.org/abs/2209.05433
* B. Rouhani et al., *Microscaling Data Formats for Deep Learning*, 2023: https://arxiv.org/abs/2310.10537
* NVIDIA Technical Blog, *Introducing NVFP4 for Efficient and Accurate Low-Precision Inference*:
  https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
* NVIDIA Transformer Engine docs, *NVFP4*: https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/features/low_precision_training/nvfp4/nvfp4.html
* T. Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*, 2022: https://arxiv.org/abs/2208.07339
* PyTorch, float8 dtypes (`torch.float8_e4m3fn`, `torch.float8_e5m2`): https://pytorch.org/docs/stable/tensor_attributes.html

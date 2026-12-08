# Lesson 5.1 — Quantization from first principles

> **Track notes:** All code runs on NVIDIA Linux, NVIDIA Windows and WSL2 (CUDA), Apple (`--device mps`) and
> CPU (`--device cpu`; part D then takes ~5–10 min instead of ~30 s). Only PyTorch + Transformers are needed.
> **Prerequisites:** Lessons 4.1–4.3 (floating-point formats, INT8/INT4 ranges, rounding error), 2.4 (what a
> linear layer is). **Effort:** 3–4 hours including the experiments.

## 1. Learning objectives

After this lesson you can:

1. Define quantization precisely as a *mapping from real numbers to a small set of integers plus a recipe to map
   back*, and name what is stored (integers, scales, zero points) and what is computed.
2. Explain, with numbers, why LLM inference is quantized: weight memory, and the memory-bandwidth limit on
   tokens per second.
3. Distinguish weight quantization, activation quantization and KV-cache quantization.
4. Derive the scale and zero point of symmetric and asymmetric uniform quantization, quantize and dequantize a
   vector by hand, and predict the error with the Δ²/12 rule and the 6 dB-per-bit rule.
5. Explain per-tensor, per-channel and per-group granularity and compute the *effective* bits per weight
   (payload + metadata) for each.
6. Implement all of the above from scratch in PyTorch on the real Qwen2.5-0.5B weights and read the
   resulting error/perplexity table.

## 2. Conceptual explanation

### 2.1 What quantization is

A trained LLM is a few hundred million to a few hundred billion numbers ("weights" or "parameters"), each normally
stored as a 16-bit floating-point value (BF16 or FP16, lesson 4.2). **Quantization** replaces each of those numbers
with a *short integer code* — 8, 6, 5, 4, 3 or even 2 bits — plus a small amount of shared metadata (a **scale**,
and sometimes a **zero point**) that tells you how to turn the code back into an approximate real number.

```
 real weight  w = 0.0213  ──quantize──►  code q = 6  (4 bits: 0110)     + shared scale s = 0.00355
                                                                          (one per 32-256 weights)
 reconstructed ŵ = q · s = 0.0213        ◄──dequantize──
 quantization error  e = w − ŵ  (never zero in general; bounded by s/2 for in-range values)
```

Two facts follow immediately and drive the rest of this module:

* **It is lossy.** 4 bits can represent only 16 distinct values per group. Every weight is snapped to the nearest
  of them. The art of quantization is choosing *which* 16 values (the grid), *how many weights share a grid*
  (granularity), and *how to round* (round-to-nearest vs error-compensating methods like GPTQ, lesson 5.3).
* **It is a storage/bandwidth format, not (usually) a compute format.** Most local-inference schemes ("weight-only
  quantization") store weights in 4 bits but convert them back to 16-bit floats *inside the matrix-multiply kernel*
  just before multiplying with 16-bit activations. Lesson 5.2 shows exactly where.

### 2.2 Why quantize LLMs — the two numbers that matter

**Memory.** Weight memory is `parameters × bits / 8` bytes. Llama-3.1-8B has 8.03 billion parameters:

| Format | Bits/weight | Weights of Llama-3.1-8B | Fits a 6 GiB laptop GPU? | Fits 8 GiB? | Fits 12 GiB? |
|---|---|---|---|---|---|
| FP32 | 32 | 29.9 GiB | no | no | no |
| BF16 | 16 | 15.0 GiB | no | no | no |
| INT8 (bitsandbytes, embeddings kept 16-bit) | ~8 | 8.5 GiB | no | no | yes |
| GGUF Q4_K_M | ~4.85 | 4.5 GiB | barely (no room for KV cache) | yes | yes |
| NF4 (embeddings kept 16-bit) | ~4.13 | 5.3 GiB | barely | yes | yes |

(Computed with `llmlab.vram.weight_bytes`; GiB = 2³⁰ bytes. The KV cache and runtime overhead come on top —
Module 6.)

**Speed.** When a model generates text one token at a time (the *decode* phase), every new token requires reading
*every* weight from VRAM once, while doing only ~2 floating-point operations per weight. GPUs can do far more
arithmetic than that per byte they read, so decode speed is limited by memory bandwidth (lesson 3.4):

```
tokens/s (upper bound)  ≈  memory bandwidth (bytes/s)  /  bytes read per token (≈ weight bytes)
```

On the reference laptop GPU (measured ~134 GB/s) the bound for Llama-3.1-8B is ~8 tok/s in BF16 (if it fitted),
~15 tok/s at Q8_0 and ~25 tok/s at Q4_K_M. **Halving the bytes per weight roughly doubles the decode ceiling.**
That is why a 4-bit model can *generate* faster than a 16-bit one even though it does extra work (dequantization)
— and why it can be *slower* in compute-bound phases such as processing a long prompt (lesson 5.2, section 6).

**The price** is accuracy. Our own measurements below show Qwen2.5-0.5B going from perplexity 16.35 (BF16) to
16.38 with good INT8 (+0.2 %), 19.7 with plain 4-bit round-to-nearest per-group quantization (+21 %), and to
nonsense with 3-bit per-channel or any 2-bit RTN. Better algorithms (GPTQ, AWQ, K-quants, imatrix) recover much
of that, and bigger models suffer much less (lesson 5.6) — but the trade-off never disappears.

### 2.3 What can be quantized

| Tensor | What it is | Typical quantization | Why |
|---|---|---|---|
| **Weights** | the fixed matrices of every linear layer (Q/K/V/O projections, gate/up/down MLP projections), embeddings, LM head | 8, 6, 5, 4, 3, 2 bits | They are 95–99 % of the bytes and are known in advance, so slow, careful quantization is done once offline |
| **Activations** | the vectors flowing between layers, one row per token | 8-bit or FP8 (W8A8), rarely 4-bit | They change with every input; must be quantized on the fly; have extreme outlier channels (lesson 5.2) |
| **KV cache** | stored keys/values of past tokens (Module 7) | FP8, Q8_0, Q4_0 | Dominates memory at long context; quantized like activations |

**Weight-only** schemes (written W4A16, W8A16: "4-bit weights, 16-bit activations") are what GGUF, GPTQ, AWQ, EXL2/3,
bitsandbytes 4-bit and HQQ produce, and they are what you will use for local, batch-size-1 inference. **Weight +
activation** schemes (W8A8-INT8, W8A8-FP8, W4A8) let the matmul itself run on low-precision tensor cores; they pay
off when inference is compute-bound (large batches on servers). Lesson 5.2 covers activations.

### 2.4 The vocabulary used in the rest of the module

* **Uniform (linear) quantization:** the representable values are evenly spaced: `ŵ = s·(q − z)`. INT8, INT4,
  GPTQ, AWQ, GGUF Q4_0/Q8_0/K-quants are uniform. **Non-uniform:** the values come from a lookup table
  (*codebook*): NF4, FP4, GGUF IQ4_NL/IQ4_XS, trellis/vector codes (EXL3, QuIP#).
* **Symmetric vs asymmetric:** whether the integer grid is centred on zero (no zero point) or shifted to fit the
  actual [min, max] of the data (zero point stored).
* **Granularity:** how many weights share one scale: the whole tensor, one output channel (row), or a *group*
  (block) of 32–256 consecutive weights.
* **Round-to-nearest (RTN):** quantize each weight independently to the nearest grid value. The baseline every
  advanced method is compared with.
* **PTQ / QAT:** post-training quantization (quantize a finished model; everything in this module except where
  noted) vs quantization-aware training (train with quantization in the loop). Lesson 5.2.
* **Calibration data:** a few hundred sample sequences run through the model so a method can see real activations
  (needed by static activation quantization, GPTQ, AWQ, imatrix; not by RTN, bitsandbytes or HQQ). Lesson 5.2.

## 3. Internal mechanics

### 3.1 The grid

Uniform `b`-bit quantization lays `2^b` evenly spaced points over a range and snaps each value to the nearest one.
For 3 bits (8 levels), symmetric vs asymmetric on a skewed group of weights:

```
 data:              x  x   xx x  x    x       x                            x
                  -0.62           0                                       1.10
 symmetric 3-bit  |-----|-----|-----|-----|-----|-----|-----|      range [-absmax, +absmax] = [-1.10, 1.10]
 (levels -3..3)  -1.10                    0                    1.10    7 levels used (range restricted),
                                                                      ~1/3 of the grid wasted below -0.62
 asymmetric 3-bit    |------|------|------|------|------|------|------|  range [min, max] = [-0.62, 1.10]
 (levels 0..7)     -0.62           ↑zero point                    1.10   all 8 levels cover real data
```

Asymmetric quantization spends the grid only where the data is, at the cost of storing a zero point and an extra
subtraction during dequantization. LLM weight groups are *roughly* symmetric around 0, so the gain is modest at 8
bits but real at 4 and below (our sweep: 4-bit g128 asymmetric has 16 % lower relative error than symmetric).

### 3.2 Granularity: who shares a scale

The scale is set by the largest value in its group (absmax or max−min). **One outlier inflates the step size for
every weight that shares its scale**, so all the small weights get rounded coarsely. Granularity controls how far
the damage of one outlier spreads:

```
W (out_features × in_features), e.g. q_proj 896 × 896

per-tensor          per-channel (per row)        per-group, g = 128 (along each row)
┌───────────────┐   ┌───────────────┐ s₀         ┌───┬───┬───┬───┬───┬───┬───┐ s₀,₀ … s₀,₆
│               │   ├───────────────┤ s₁         ├───┼───┼───┼───┼───┼───┼───┤
│   one scale   │   ├───────────────┤ s₂         ├───┼───┼───┼───┼───┼───┼───┤ 7 scales per row
│               │   │      …        │ …          │ … │   │   │   │   │   │   │ (896 / 128)
└───────────────┘   └───────────────┘ s₈₉₅       └───┴───┴───┴───┴───┴───┴───┘
1 scale             896 scales                   6,272 scales
+0.00 bits/weight   +16/896 = +0.018 b/w         +16/128 = +0.125 b/w (+4/128 more for a 4-bit zero)
```

Why rows (output channels)? Because in `y = x Wᵀ` each output element `y_j = Σᵢ xᵢ W_ji` uses exactly one row, so a
per-row scale can be pulled *out of the sum*: `y_j = s_j · Σᵢ xᵢ q_ji`. The kernel multiplies by the scale once per
output instead of once per weight. Per-group scales cannot be factored out of the whole sum, only out of each
group's partial sum — which is fine for weight-only kernels that dequantize anyway (5.2).

Every production 4-bit format is per-group: bitsandbytes NF4 (64), GPTQ/AWQ (usually 128), GGUF Q4_0/Q8_0 (32),
GGUF K-quants (256-weight super-blocks split into 16- or 32-weight sub-blocks).

### 3.3 What is physically stored

A 4-bit asymmetric g128 GPTQ-style layer of shape 896 × 896 stores (byte layout details per format in 5.3–5.5):

| Array | Shape | Dtype | Bytes |
|---|---|---|---|
| packed codes (`qweight`) | 896 × 896 codes, 8 per int32 | int32 | 401,408 |
| scales | 896 × 7 | fp16 | 12,544 |
| zero points (`qzeros`) | 896 × 7 codes, 8 per int32 | int32 | 3,136 |
| **total** | | | **417,088 = 4.156 bits/weight** (vs 1,605,632 bytes in BF16: 3.85× smaller) |

Note that **nominal bit width ≠ total memory**: "4-bit" is 4.156 bits here, 4.5 for GGUF Q4_0, ~4.85 for a
Q4_K_M file, and — because bitsandbytes/GPTQ/AWQ keep embeddings and the LM head in 16 bits — a "4-bit" Qwen2.5-0.5B
is still ~0.46 GB, almost half its BF16 size (section 6).

## 4. Mathematics

### 4.1 Definitions

Let `x₁ … x_n` be the real values in one quantization group, `b` the bit width.

* `q ∈ ℤ` — the stored integer code, restricted to `[q_min, q_max]`.
* `s > 0` — the **scale** (step size Δ between adjacent grid points), a float.
* `z ∈ ℤ` — the **zero point**: the integer code that represents the real value 0.
* `round(·)` — round to nearest integer; `clamp(v, a, b) = min(max(v, a), b)`.

**Quantize:** `q = clamp( round(x / s) + z , q_min , q_max )`
**Dequantize:** `x̂ = s · (q − z)`

### 4.2 Symmetric (absmax) quantization

Choose `z = 0` and make the grid symmetric: `q ∈ [−(2^{b−1}−1), 2^{b−1}−1]` (we deliberately leave `−2^{b−1}`
unused — the *restricted range* — so that +x and −x get mirror-image codes; INT8 uses ±127, INT4 ±7).
To make the largest magnitude land exactly on the top code:

```
s = max_i |x_i| / (2^{b−1} − 1)
```

### 4.3 Asymmetric (min-max / affine) quantization

Use all `2^b` codes `q ∈ [0, 2^b − 1]` and map `[x_min, x_max]` onto them. Requiring `x_min → 0` and
`x_max → 2^b − 1`:

```
s = (x_max − x_min) / (2^b − 1)            z = round( −x_min / s )
```

`z` is rounded to an integer so that 0.0 is represented *exactly* (important for zero padding and ReLU-like
sparsity, and for integer-only arithmetic, Jacob et al. 2018). Our implementation also widens the range to
include 0 (`x_min ← min(x_min, 0)`, `x_max ← max(x_max, 0)`), as GPTQ's quantizer does, so `z` is always a valid
code. Rounding `z` shifts the grid slightly, which is why the asymmetric example below does not reproduce `x_min`
exactly.

### 4.4 Worked numerical example

Eight weights: `x = [−0.62, −0.15, 0.00, 0.08, 0.21, 0.33, 0.47, 1.10]`, `b = 4`.

**Symmetric:** `s = 1.10 / 7 = 0.157143`.

| x | x/s | q = round | x̂ = q·s | error |
|---|---|---|---|---|
| −0.62 | −3.945 | −4 | −0.6286 | +0.0086 |
| −0.15 | −0.955 | −1 | −0.1571 | +0.0071 |
| 0.00 | 0 | 0 | 0 | 0 |
| 0.08 | 0.509 | 1 | 0.1571 | −0.0771 |
| 0.21 | 1.336 | 1 | 0.1571 | +0.0529 |
| 0.33 | 2.100 | 2 | 0.3143 | +0.0157 |
| 0.47 | 2.991 | 3 | 0.4714 | −0.0014 |
| 1.10 | 7.000 | 7 | 1.1000 | 0 |

Codes used: −4…7 only — codes −7…−5 are wasted because the data is skewed. MSE = **0.001140**.

**Asymmetric:** `s = (1.10 − (−0.62)) / 15 = 0.114667`, `z = round(0.62 / 0.114667) = round(5.407) = 5`.

| x | x/s | round(x/s) + z = q | x̂ = s(q − z) | error |
|---|---|---|---|---|
| −0.62 | −5.407 | −5 + 5 = 0 | −0.5733 | −0.0467 |
| −0.15 | −1.308 | −1 + 5 = 4 | −0.1147 | −0.0353 |
| 0.00 | 0 | 5 | 0 | 0 |
| 0.08 | 0.698 | 6 | 0.1147 | −0.0347 |
| 0.21 | 1.831 | 7 | 0.2293 | −0.0193 |
| 0.33 | 2.878 | 8 | 0.3440 | −0.0140 |
| 0.47 | 4.099 | 9 | 0.4587 | +0.0113 |
| 1.10 | 9.593 | 15 (10+5) | 1.1467 | −0.0467 |

All 16 codes span the data; MSE = **0.000938** (18 % lower). The ±0.047 error at both ends comes from rounding
`z`: the grid was shifted by 0.407 steps. (These are exactly the numbers printed by part A of the script and
checked by `tests/test_quantization.py`.)

**Storage for this group:** 8 × 4 bits + one FP16 scale (+ one 4-bit zero) = 32 + 16 (+4) bits → 6.0 (6.5)
bits/weight. Metadata is amortised over the group size: with 128 weights it is 4 + 20/128 = 4.156.

### 4.5 How big is the error? The Δ²/12 and 6 dB-per-bit rules

For a value that falls inside the range, the rounding error `e = x − x̂` lies in `[−s/2, s/2]`. If values are
spread smoothly over many steps, `e` is approximately uniformly distributed on that interval, so

```
E[e] = 0          E[e²] = (1/s)∫_{−s/2}^{s/2} e² de = s² / 12          (the Δ²/12 rule)
```

Let the group have standard deviation `σ` and *crest factor* `c = max|x| / σ` (how many standard deviations the
largest value is). For symmetric quantization `s = cσ / (2^{b−1} − 1) ≈ 2cσ / 2^b`, so

```
MSE ≈ (2cσ/2^b)² / 12 = c²σ² / (3 · 4^b)
SQNR = 10·log10(σ² / MSE) = 10·log10(3 · 4^b / c²) ≈ 6.02·b + 4.77 − 20·log10(c)   [dB]
```

(SQNR = signal-to-quantization-noise ratio.) Three engineering consequences:

1. **Each extra bit buys ~6 dB** (halves the RMS error). Going 8 → 4 bits costs ~24 dB: the error becomes 16×
   larger in amplitude.
2. **Outliers cost as much as bits.** Doubling the crest factor costs 6 dB — exactly one bit. A tensor whose max is
   24σ loses `20·log10(24) ≈ 27.6 dB` ≈ 4.6 bits of its budget to the outlier.
3. **Smaller groups have smaller crest factors** (fewer chances to contain an extreme value), which is the whole
   reason per-group quantization works.

Check against the measured sweep (section 5): 4-bit symmetric per-tensor on real weights (c ≈ 18–30) predicts
`24.1 + 4.8 − 27.6 ≈ 1.3 dB`; measured 2.4 dB. 8-bit per-channel with typical per-row c ≈ 5 predicts
`48.2 + 4.8 − 14.0 ≈ 39 dB`; measured 39.9 dB. Relative error and SQNR are linked by `rel_err = 10^(−SQNR/20)`.

### 4.6 Effective bits per weight

```
bits_eff = b + (number_of_groups × (scale_bits + zero_bits)) / number_of_weights
         = b + (scale_bits + zero_bits) / group_size            (per-group)
```

| Scheme | Formula | bits/weight |
|---|---|---|
| INT8 per-channel, 896-wide rows, FP16 scale | 8 + 16/896 | 8.018 |
| INT4 g128 symmetric, FP16 scale | 4 + 16/128 | 4.125 |
| INT4 g128 asymmetric, FP16 scale + 4-bit zero (GPTQ) | 4 + 20/128 | 4.156 |
| INT4 g32 symmetric (GGUF Q4_0) | 4 + 16/32 | 4.5 |
| INT8 g32 symmetric (GGUF Q8_0) | 8 + 16/32 | 8.5 |
| NF4 g64 + double-quantized absmax (bitsandbytes) | 4 + 8/64 + 32/(64·256) | 4.127 |

### 4.7 Which error metric?

* **MSE / relative error / SQNR of the weights** — cheap, comparable across schemes, but blind to *which* weights
  matter. A large error on a weight that multiplies an always-near-zero input is harmless.
* **Layer-output error** `‖XWᵀ − XŴᵀ‖ / ‖XWᵀ‖` on real inputs `X` — what GPTQ and AWQ minimise (5.3).
* **Model-level:** perplexity (exp of the average negative log-likelihood of real text), KL divergence between the
  full-precision and quantized next-token distributions, top-1 token agreement, and task accuracy (lesson 5.7,
  Module 12). Weight error predicts these only roughly. In our sweep, 4.7 % weight error (8-bit per-tensor)
  cost +2.7 % perplexity, 10.8 % (4-bit g128 asym) cost +21 %, and 15.4 % (4-bit per-channel asym) cost +74 %:
  monotone, but strongly non-linear — errors compound through 24 layers.

## 5. Practical implementation

All primitives live in [`code/quantlib.py`](code/quantlib.py) (≈ 400 lines, read it alongside this lesson; it is
reused by every lesson in this module and by Project 2). The core of uniform quantization is four functions:

```python
def quant_params(x, bits, symmetric):            # x: (groups, group_len)
    if symmetric:
        qmax = 2 ** (bits - 1) - 1; qmin = -qmax
        scale = x.abs().amax(dim=1, keepdim=True) / qmax
        zero = torch.zeros_like(scale)
    else:
        qmin, qmax = 0, 2**bits - 1
        lo = x.amin(dim=1, keepdim=True).clamp(max=0); hi = x.amax(dim=1, keepdim=True).clamp(min=0)
        scale = (hi - lo) / qmax
        zero = torch.round(-lo / scale.clamp(min=1e-12))
    return scale.clamp(min=1e-12), zero, qmin, qmax

def quantize(x, scale, zero, qmin, qmax):  return torch.clamp(torch.round(x / scale) + zero, qmin, qmax)
def dequantize(q, scale, zero):            return (q - zero) * scale
def fake_quant(w, bits=4, symmetric=True, granularity="group", group_size=128):
    x = group_view(w.float(), granularity, group_size)   # rows of x = groups that share a scale
    s, z, qmin, qmax = quant_params(x, bits, symmetric)
    return dequantize(quantize(x, s, z, qmin, qmax), s, z).reshape(w.shape).to(w.dtype)
```

`fake_quant` is *simulated* quantization: it returns the dequantized weights in the original dtype, so we can
drop them into the unmodified model and measure accuracy. Real deployments store the packed integers and
dequantize inside the kernel; the arithmetic result is identical (up to kernel accumulation order).

[`code/quant_error_sweep.py`](code/quant_error_sweep.py) loads Qwen2.5-0.5B-Instruct in BF16 and:

* **A** reproduces the worked example;
* **B** prints distribution statistics (kurtosis: 3 for a Gaussian; larger = heavier tails / more outliers);
* **C** quantizes all 168 linear layers (24 layers × q,k,v,o,gate,up,down; embeddings and the tied LM head are
  left in BF16, as bitsandbytes/GPTQ/AWQ do) for every combination of 8/4/3/2 bits × symmetric/asymmetric ×
  per-tensor/per-channel/g128/g32, and reports the aggregate relative error `‖W − Ŵ‖/‖W‖` over all layers;
* **D** (`--ppl`) writes the fake-quantized weights into the model and measures perplexity on the first 4,096
  tokens of the WikiText-2 test set (512-token windows, stride 256 — the method is explained in lesson 5.7).

```bash
# from the course root; the lock prevents two GPU jobs from running at once
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/05-quantization/code/quant_error_sweep.py --ppl
```

**Output on the reference machine** (RTX 1000 Ada 6 GiB, torch 2.8.0+cu128, transformers 5.25.1; total 40 s):

```
model=Qwen/Qwen2.5-0.5B-Instruct device=cuda dtype=bf16 loaded in 9.3s

== A. Worked example (4-bit) ==
sym    scale=0.15714 zero=0 range=[-7,7]
  q    = [-4, -1, 0, 1, 1, 2, 3, 7]
  x_hat= [-0.6286, -0.1571, 0.0, 0.1571, 0.1571, 0.3143, 0.4714, 1.1]
  MSE  = 0.001140
asym   scale=0.11467 zero=5 range=[0,15]
  q    = [0, 4, 5, 6, 7, 8, 9, 15]
  x_hat= [-0.5733, -0.1147, 0.0, 0.1147, 0.2293, 0.344, 0.4587, 1.1467]
  MSE  = 0.000938

== B. Weight distributions (outliers) ==
tensor                                             std   absmax  max/std    kurt     >6std
model.embed_tokens                              0.0152    0.201     13.2     3.5  3.17e-05
model.layers.0.self_attn.q_proj                 0.0667    1.227     18.4    22.8  2.47e-03
model.layers.0.self_attn.k_proj                 0.0806    1.023     12.7    14.0  1.87e-03
model.layers.12.mlp.down_proj                   0.0182    0.439     24.1     5.0  1.59e-04
model.layers.23.mlp.down_proj                   0.0179    0.527     29.5     4.7  1.05e-04

== C. Weight reconstruction error, all 168 linear layers (embeddings/lm_head excluded) ==
bits scheme granularity  eff.bits  rel.err  SQNR dB  worst layer rel.err
   8 sym   per-tensor      8.000   0.0528     25.5   0.149 L8.self_attn.q_proj
   8 sym   per-channel     8.014   0.0102     39.9   0.015 L16.mlp.down_proj
   8 sym   g128            8.125   0.0074     42.7   0.011 L16.self_attn.v_proj
   8 sym   g32             8.500   0.0059     44.6   0.008 L16.self_attn.v_proj
   8 asym  per-tensor      8.000   0.0473     26.5   0.097 L23.self_attn.o_proj
   8 asym  per-channel     8.020   0.0093     40.7   0.014 L16.self_attn.v_proj
   8 asym  g128            8.188   0.0066     43.6   0.010 L16.self_attn.v_proj
   8 asym  g32             8.750   0.0052     45.7   0.006 L16.self_attn.v_proj
   4 sym   per-tensor      4.000   0.7576      2.4   0.993 L5.mlp.up_proj
   4 sym   per-channel     4.014   0.1790     14.9   0.259 L16.mlp.down_proj
   4 sym   g128            4.125   0.1292     17.8   0.199 L16.self_attn.v_proj
   4 sym   g32             4.500   0.1025     19.8   0.145 L16.self_attn.v_proj
   4 asym  per-tensor      4.000   0.6941      3.2   0.953 L2.mlp.up_proj
   4 asym  per-channel     4.017   0.1535     16.3   0.222 L16.self_attn.v_proj
   4 asym  g128            4.156   0.1079     19.3   0.161 L16.self_attn.v_proj
   4 asym  g32             4.625   0.0835     21.6   0.107 L16.self_attn.v_proj
   3 sym   per-tensor      3.000   0.9618      0.3   0.999 L5.mlp.up_proj
   3 sym   per-channel     3.014   0.3991      8.0   0.533 L20.self_attn.v_proj
   3 sym   g128            3.125   0.2979     10.5   0.412 L20.self_attn.v_proj
   3 sym   g32             3.500   0.2379     12.5   0.301 L16.self_attn.v_proj
   3 asym  per-tensor      3.000   0.9335      0.6   0.998 L5.mlp.up_proj
   3 asym  per-channel     3.016   0.3209      9.9   0.438 L20.self_attn.v_proj
   3 asym  g128            3.148   0.2302     12.8   0.315 L16.self_attn.v_proj
   3 asym  g32             3.594   0.1786     15.0   0.219 L16.self_attn.v_proj
   2 sym   per-tensor      2.000   0.9979      0.0   1.000 L18.mlp.up_proj
   2 sym   per-channel     2.014   0.8918      1.0   0.950 L13.mlp.down_proj
   2 sym   g128            2.125   0.7772      2.2   0.808 L21.self_attn.v_proj
   2 sym   g32             2.500   0.6619      3.6   0.675 L22.self_attn.v_proj
   2 asym  per-tensor      2.000   0.9917      0.1   0.999 L5.mlp.up_proj
   2 asym  per-channel     2.015   0.6788      3.4   0.800 L13.mlp.down_proj
   2 asym  g128            2.141   0.5245      5.6   0.607 L20.self_attn.v_proj
   2 asym  g32             2.562   0.4147      7.6   0.449 L20.self_attn.v_proj

== D. Perplexity, WikiText-2 test, first 4096 tokens, window 512 / stride 256 ==
bf16 baseline                ppl=  16.347  (3840 scored tokens)
int8 asym per-tensor         ppl=  16.783  (+2.7%)
int8 asym per-channel        ppl=  16.383  (+0.2%)
int4 asym per-tensor         ppl=66091627.500  (+404312130.7%)
int4 asym per-channel        ppl=  28.367  (+73.5%)
int4 sym g128                ppl=  22.473  (+37.5%)
int4 asym g128               ppl=  19.727  (+20.7%)
int4 asym g32                ppl=  18.620  (+13.9%)
int3 asym per-channel        ppl=2404.741  (+14610.9%)
int3 asym g128               ppl=  61.897  (+278.6%)
int3 asym g32                ppl=  31.551  (+93.0%)
int2 asym g32                ppl=17091.678  (+104457.5%)

saved -> C:\Users\<you>\llm-lab\results\m05_rtn_sweep.jsonl   total 40s
```

### How to read it

* **Part B:** attention Q/K projections in the first layer have kurtosis 14–23 (a Gaussian has 3): a few weights
  are 12–18 standard deviations out. The MLP `down_proj` layers have the largest max/std ratios (24–30). These are
  the tensors that make per-tensor quantization collapse and that GGUF mixes keep at higher precision (5.5).
* **Part C, granularity:** at 4 bits, going per-tensor → per-channel cuts the error 4.2× (0.758 → 0.179) for
  +0.014 bits/weight; per-channel → g128 another 1.4× for +0.11 bits; g128 → g32 another 1.3× for +0.375 bits.
  Diminishing returns — which is why g128 (GPTQ/AWQ) and g32–g64 (GGUF, bitsandbytes) are the common choices.
* **Part C, bits:** each bit removed costs ≈ 5–6 dB of SQNR at fixed granularity (8→4 bits per-channel symmetric:
  39.9 → 14.9 dB = 25 dB for 4 bits), confirming section 4.5.
* **Part C, symmetric vs asymmetric:** asymmetric wins by 0.3–2.5 dB at the same granularity at 3–8 bits (up to 4 dB at 2 bits) — at a cost of
  +4/128 bits for the zero point.
* **Part D:** model-level damage grows much faster than weight error. INT8 per-channel is essentially lossless
  (+0.2 %). **Plain RTN INT4 is not good enough on a 0.5B model**: +21 % perplexity at g128 asymmetric, +14 % at
  g32. 3-bit RTN is unusable except with very small groups, and 2-bit RTN destroys the model. The rest of the
  module is about closing this gap: better rounding (GPTQ), protecting important channels (AWQ, imatrix), better
  grids (NF4, K-quants with per-sub-block mins), and keeping sensitive tensors at higher precision (GGUF mixes).

## 6. Performance implications

**Memory, exact arithmetic for Qwen2.5-0.5B** (494.0 M parameters, of which 136.1 M are the tied
embedding/LM-head matrix 151,936 × 896 and ~357.9 M are in linear layers):

| Format | Linear layers | Embedding | Total weights | vs BF16 |
|---|---|---|---|---|
| BF16 | 716 MB | 272 MB | 988 MB | 1.00× |
| INT8 per-channel, embedding BF16 | 359 MB | 272 MB | 631 MB | 0.64× |
| INT4 g128 asym, embedding BF16 | 186 MB | 272 MB | 458 MB | 0.46× |
| INT4 g128 asym, embedding INT8 | 186 MB | 137 MB | 323 MB | 0.33× |

For a 0.5B model the 16-bit embedding is 59 % of the "4-bit" checkpoint. For Llama-3.1-8B the embeddings are
1.05 B of 8.03 B parameters, so NF4 lands at 5.3 GiB (2.8× smaller than BF16), not the 4× the "4-bit" label
suggests. GGUF quantizes the embedding too, which is one reason GGUF files are smaller than GPTQ/bitsandbytes
checkpoints of the same nominal bit width.

**Speed.** Decode bound on the reference GPU (134 GB/s measured, `llmlab.vram.decode_tok_s_upper_bound`):
Qwen2.5-0.5B ≈ 135 tok/s BF16, ≈ 250 tok/s Q8_0, ≈ 440 tok/s Q4_K_M. Real numbers are lower (kernel launch
overhead dominates such a small model; lesson 5.7 measures them) but the ordering holds for big models.

**Quantization time.** RTN is essentially free (the 32-config sweep over 358 M weights took ~20 s on the laptop
GPU). GPTQ/AWQ need calibration data and minutes to hours; that cost is paid once, offline.

**Accuracy.** Measured above for 0.5B; for 7B+ models INT8 and 4-bit g128 RTN are both far less damaging (lesson
5.6 cites published numbers). Never transfer a 0.5B conclusion to a 70B model, or vice versa, without measuring.

## 7. Experiments

1. **Predict, then measure, the 6 dB rule.** Before running, predict the SQNR of 5-bit and 6-bit asymmetric g128.
   Add `5, 6` to the bit list in `part_c`. Expected: ≈ 25 dB and ≈ 31 dB (adding 6 dB per bit to 19.3).
2. **Find the break point.** Extend part D with 4-bit asymmetric g64 and g16. Plot perplexity vs effective bits.
   You should see a knee: below g32 the extra metadata buys little.
3. **Locate the damage.** Quantize *only* one layer type at a time (`q_proj`, …, `down_proj`) to 3-bit g128 and
   leave the rest BF16. Which type hurts perplexity most per byte saved? (Typically `down_proj` and `v_proj` —
   compare with the worst-layer column of part C and with the tensors GGUF Q4_K_M promotes to Q6_K in 5.5.)
4. **Quantize the embedding.** Quantize `model.embed_tokens` (tied to the LM head) to INT8 per-row and INT4 g32.
   Record the memory saved and the perplexity change. Explain why the LM head is more sensitive than a middle
   layer (its output *is* the logits).
5. **Crest factor experiment.** Take one weight row, multiply its largest element by 4 (inject an outlier),
   re-quantize per-channel and g128. Measure how far the error spreads in each case.

## 8. Common mistakes

* **Quoting nominal bits as memory.** "4-bit" checkpoints are 4.13–4.85 bits/weight *plus* whatever was left in
  16 bits. Always compute or measure the actual bytes.
* **Using per-tensor scales for 4-bit weights.** Our measurement: perplexity 66 million. One outlier sets the step
  size for 800 k weights.
* **Forgetting the clamp.** Without `clamp`, values outside the calibrated range produce codes that do not fit in
  `b` bits; with packing, they silently overwrite neighbouring nibbles.
* **Using `round()` semantics you did not intend.** NumPy/PyTorch round half to even; C's `roundf` (used by ggml)
  rounds half away from zero. Byte-exact reproductions of a format must match (see `quantlib._roundf`).
* **Dividing by a zero scale.** An all-zero group (common in pruned or padded weights) gives `s = 0`. Clamp it.
* **Judging a method by weight MSE alone.** A method can have *higher* weight MSE yet better perplexity (AWQ and
  HQQ do exactly that, lessons 5.3–5.4) because what matters is the error on the outputs.
* **Measuring perplexity on too few tokens.** With < 1,000 tokens the noise between runs can exceed the effect of
  a good 8-bit quantization. We use 3,840 scored tokens; Project 2 uses more.

## 9. Best practices

* Default for weight-only quantization: **asymmetric (or symmetric with a good grid), per-group with 32–128
  weights, FP16 scales**. That is what every successful format converged on.
* Keep the most sensitive tensors (embedding/LM head, sometimes `v_proj`/`down_proj`) at higher precision when you
  control the recipe; GGUF mixes do this automatically.
* Report quantization as **effective bits per weight measured on the whole file**, plus a model-level metric (KL
  divergence or perplexity on a fixed text with fixed settings), plus a task metric for anything important.
* Treat RTN as the baseline, not the answer, below 8 bits — especially for models under ~3B parameters.
* Always keep a full-precision copy (or the original HF repo revision) so you can re-quantize with a better method.

## 10. Knowledge checks

1. A group of 64 weights has min −0.30 and max 0.90. Compute the 4-bit asymmetric scale and zero point, then
   quantize and dequantize the value 0.41.
2. Why can a per-channel (per-row) scale be applied *after* the integer dot product, while a per-group scale
   cannot be applied after the full dot product?
3. Using the 6 dB rule, how many dB of SQNR do you expect to lose going from INT8 to INT4 at the same granularity?
   What did the sweep measure for per-channel symmetric?
4. A 4-bit format uses groups of 32 with an FP16 scale and an FP16 minimum per group. What is its effective bit
   width? Which GGUF type is this?
5. Why does the bitsandbytes NF4 version of Qwen2.5-0.5B take ~0.46 GB instead of 494 M × 4.127 / 8 ≈ 0.25 GB?
6. *Implementation:* write `fake_quant_rows_clip(w, bits, ratio)` that uses `ratio × absmax` instead of absmax as
   the symmetric range (clipping outliers) and search `ratio ∈ {1.0, 0.95, …, 0.7}` per tensor to minimise MSE at
   4-bit per-channel. How much SQNR do you gain on `model.layers.0.self_attn.q_proj`?

<details>
<summary>Answers</summary>

1. Range already includes 0. `s = (0.90 − (−0.30)) / 15 = 0.08`; `z = round(0.30/0.08) = round(3.75) = 4`.
   `q = round(0.41/0.08) + 4 = round(5.125) + 4 = 9`; `x̂ = 0.08·(9 − 4) = 0.40` (error 0.01 ≤ s/2 = 0.04).
2. `y_j = Σᵢ xᵢ W_ji = Σᵢ xᵢ s_j q_ji = s_j Σᵢ xᵢ q_ji`: the scale is constant over the summation index `i`, so it
   factors out. A per-group scale varies with `i` (every 128 inputs), so only each group's partial sum can be
   rescaled: `y_j = Σ_g s_jg Σ_{i∈g} xᵢ q_ji`. Kernels do exactly this (or dequantize before multiplying).
3. 4 bits × 6.02 ≈ 24 dB. Measured per-channel symmetric: 39.9 → 14.9 dB = 25.0 dB.
4. 4 + (16 + 16)/32 = 5.0 bits/weight — GGUF **Q4_1** (lesson 5.5).
5. bitsandbytes leaves the 151,936 × 896 embedding (tied LM head) — 136 M parameters, 28 % of the model — in
   16 bits: 272 MB. Only the 358 M linear-layer weights become NF4 (~185 MB), plus norms/biases.
6. Typical result: a ratio around 0.8–0.9 for heavy-tailed tensors gains 1–3 dB at 4 bits (clipping a handful of
   outliers reduces the step for every other weight). AWQ's and llama.cpp's quantizers both include such a
   clipping/scale search. Your exact number depends on the tensor; report it with the ratio chosen.
</details>

## References

* Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*,
  2017 — affine quantization with integer zero points. https://arxiv.org/abs/1712.05877
* Nagel et al., *A White Paper on Neural Network Quantization*, 2021 — the standard tutorial on scales, zero
  points, granularity, PTQ/QAT. https://arxiv.org/abs/2106.08295
* Gholami et al., *A Survey of Quantization Methods for Efficient Neural Network Inference*, 2021.
  https://arxiv.org/abs/2103.13630
* Dettmers & Zettlemoyer, *The case for 4-bit precision: k-bit Inference Scaling Laws*, 2022 — block size vs
  bits trade-off at model scale. https://arxiv.org/abs/2212.09720
* Hugging Face Transformers, *Quantization overview*. https://huggingface.co/docs/transformers/main/en/quantization/overview
* Course code: [`code/quantlib.py`](code/quantlib.py), [`code/quant_error_sweep.py`](code/quant_error_sweep.py),
  [`tests/test_quantization.py`](../../tests/test_quantization.py).

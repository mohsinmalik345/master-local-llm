# Lesson 4.3 — Error, accumulation & precision vs accuracy

> **Track notes:** `accumulation_demo.py` runs on the CPU anywhere (NumPy + PyTorch, ~8 s). `precision_agreement.py`
> loads Qwen2.5-0.5B three times (FP32 ≈ 2 GB, BF16/FP16 ≈ 1 GB each) and picks CUDA > MPS > CPU automatically; on
> CPU it takes a few minutes and FP16 matmuls on CPU are slow but correct. **Prerequisites:** Lessons 4.1–4.2.
> **Effort:** 2–2.5 hours.

## 1. Learning objectives

1. Distinguish absolute error, relative error, ULP error, quantization error and accumulated (propagated) error.
2. Explain *swamping* and why matmuls and reductions accumulate low-precision inputs in FP32; demonstrate it by
   summing 100,000 values with an FP16 vs FP32 accumulator.
3. Explain round-to-nearest-even vs stochastic rounding and when each is used.
4. Recognise overflow and underflow in LLM computations (RMSNorm statistics, softmax, activation outliers) and the
   standard defences.
5. Explain the difference between **numerical precision** and **model accuracy**, and measure how compute dtype
   changes a real model's logits and next-token choices (FP32 vs BF16 vs FP16).

## 2. Conceptual explanation

### Kinds of error

For a true value x and its computed approximation x̂:

* **absolute error** |x − x̂|; **relative error** |x − x̂| / |x|;
* **ULP error**: |x − x̂| measured in units of the format's spacing at x (a correctly rounded result has ≤ 0.5 ULP);
* **representation (rounding) error**: storing x in a format (lesson 4.1); **quantization error**: storing it as
  scaled integers or tiny floats (lesson 4.2);
* **accumulated error**: rounding errors of many operations adding up, plus amplification by the computation.

### Swamping: why accumulators need more bits than inputs

Floating-point addition first aligns exponents: the smaller operand is shifted right by the exponent difference,
and the bits that fall off the end are lost. If the running total T is large and the addend a is small,
`T + a` rounds back to T whenever |a| < ½ ulp(T). This is **swamping** (or absorption).

Summing 100,000 numbers around 0.01 in FP16: the total climbs until it reaches 64, where ulp(64) in FP16 = 2⁻⁴ =
0.0625. Every addend (≤ 0.02) is now smaller than half an ULP (0.03125), so the sum **stops growing at 64**
although the true answer is ~999. Measured below: the FP16 accumulator returns 64.0 (93.6% error); a BF16
accumulator stops at 8.

A dot product inside a matmul is exactly such a sum: K terms (K = 896 … 18,944 in our models). That is why
**every tensor-core GEMM used for LLMs multiplies FP16/BF16/FP8 inputs but accumulates in FP32**, and why
PyTorch's `sum`, `mean`, softmax and norm kernels accumulate low-precision inputs in FP32 internally. The FP16
*accumulate* mode of tensor cores (2× faster on GeForce, lesson 3.3) is not used for LLM matmuls for this reason.

Defences against swamping, in order of use: wider accumulator (FP32); **pairwise/tree summation** (GPU reductions
do this naturally: error grows ~log n instead of ~n); **Kahan compensated summation** (carries the lost low bits
in a second variable); **stochastic rounding**.

### Rounding modes

* **Round-to-nearest-even (RNE)**: the IEEE default and what all casts use. Error ≤ ½ ULP, unbiased on average
  *for random inputs* — but deterministic: adding the same tiny value repeatedly is rounded away every time.
* **Stochastic rounding (SR)**: round up with probability equal to the fractional distance to the lower
  neighbour. Each result has *more* error than RNE, but the *expected* value is exact, so many tiny updates add
  up correctly. Used in low-precision training (BF16 weight updates, FP8 training recipes) and supported in
  hardware on some accelerators; inference rarely needs it. Measured below: a BF16 accumulator with SR sums the
  100,000 values to within 1.1%, versus 99.2% error with RNE.

### Overflow and underflow in LLMs

* **Overflow** (|x| > max → inf in IEEE formats, NaN in FP8 E4M3): FP16 is the usual victim. LLM hidden states
  carry a few *massive activations* in specific channels — Sun et al. (2024) report values of many thousands in
  Llama-class models, and LLM.int8() (Dettmers et al., 2022) showed outlier features emerging with scale. The
  lab model's largest hidden-state magnitude on our prompts is **1,632** (measured below). That fits FP16, but
  **its square, 2.7×10⁶, does not**: RMSNorm computes mean(x²), which overflows to inf in FP16; then
  rsqrt(inf) = 0 and the whole row is silently multiplied by zero (demonstrated below). This is why Hugging
  Face's `Qwen2RMSNorm.forward` begins with `hidden_states.to(torch.float32)`.
* **Softmax overflow**: exp(x) overflows FP32 at x ≈ 88.7 and FP16 at x ≈ 11.1. Every softmax implementation
  subtracts the row max first (`exp(x − max)`), and FlashAttention does it blockwise with a running max.
* **Underflow** (|x| < smallest subnormal → 0): attention probabilities, small gradients, small weights in FP8.
  FP16 loses values below 6×10⁻⁸ entirely and keeps only a few bits below 6×10⁻⁵; BF16 keeps them (range to
  10⁻³⁸, but only 8 bits of precision).

### Numerical precision vs model accuracy

*Numerical precision* is how close each computed number is to the exact one. *Model accuracy* is whether the
model still produces the same (or equally good) outputs. They are related but not proportional:

* A network is a long chain of smooth functions trained with noise (dropout, SGD noise, BF16 rounding). It is
  robust to small, *random* perturbations: per-value relative errors of 10⁻³ (FP16) or 4×10⁻³ (BF16) barely move
  the logits.
* What matters at the output is the **margin**: next-token choice changes only where the top two logits are
  within the perturbation of each other. Most positions have large margins; a few are near-ties, and those flip.
* Errors that are *systematic* or *structured* hurt far more than their size suggests: clipping outliers, an
  overflow, a biased rounding, a scale chosen for the wrong distribution. One inf ruins everything; a million
  tiny random errors usually cancel.
* Small models are less redundant and therefore more sensitive than large ones to the same weight error.
* Autoregressive generation **amplifies** one flipped token: everything after it is conditioned on a different
  prefix, so a single near-tie changes the rest of the text, even though the model is not "worse".

Hence the measurement protocol used here and in Module 12: compare **teacher-forced** logits on identical inputs
(top-1 agreement, KL divergence to the reference) separately from free-running generation (where divergence
point is reported, not "accuracy").

## 3. Internal mechanics

### Where precision is lost in one decoder layer (BF16 inference)

```
x (bf16) ─► RMSNorm: upcast fp32, mean(x²) fp32, rsqrt, × weight, downcast bf16   (range-safe)
        ─► QKV GEMM: bf16 × bf16 → fp32 accumulate → round to bf16 output          (one rounding per output)
        ─► RoPE (often fp32 cos/sin, bf16 result)
        ─► attention: QKᵀ fp32 acc, softmax in fp32 (max-subtracted), PV fp32 acc → bf16
        ─► O GEMM (fp32 acc) → bf16 ; residual add in bf16  ◄── the residual stream is re-rounded every layer
        ─► MLP: gate/up GEMMs (fp32 acc), SiLU, multiply, down GEMM (fp32 acc) → bf16 ; residual add
```

The dominant error sources are (1) rounding of weights to BF16 (done once, at training/export time — Qwen2.5 is
*stored* in BF16, so running it in FP32 merely upcasts already-rounded weights exactly) and (2) rounding
of each layer's outputs and the residual stream to BF16/FP16. Accumulations are FP32 and contribute little.

### The error budget of a dot product

For a length-K dot product with inputs rounded to unit roundoff u_in and an accumulator with unit roundoff
u_acc, a standard bound is |error| ≲ (2u_in + K·u_acc) Σ|a_i b_i| (sequential summation; pairwise summation
replaces K by ~log₂K). With u_acc = 2⁻²⁴ (FP32) and K = 4,864, K·u_acc ≈ 3×10⁻⁴ — negligible next to
2u_in for BF16 (2 × 2⁻⁸ = 7.8×10⁻³). With an FP16 accumulator, K·u_acc = 4,864 × 2⁻¹¹ ≈ 2.4 — the bound is
meaningless: the result can be garbage. The worst-case bound is pessimistic (random errors partially cancel,
growing like √K), but the conclusion stands.

## 4. Mathematics

**Swamping threshold.** In a format with M mantissa bits, `T + a == T` when `|a| < ½·ulp(T) = 2^(floor(log₂T) − M − 1)`.
For FP16 (M = 10) and increments a ≤ 0.02: the sum stalls at the smallest power of two T with 2^(log₂T − 11) > 0.02 →
T > 41 → **T = 64** (the binade [64, 128)). For BF16 (M = 7): 2^(log₂T − 8) > 0.02 → T > 5.1 → **T = 8**.
Both match the measurements below exactly.

**Kahan summation** keeps a compensation c: `y = a − c; t = s + y; c = (t − s) − y; s = t`. Error bound becomes
~2u Σ|a_i|, independent of n.

**Stochastic rounding.** For x between neighbours ℓ and ℓ + δ: round up with probability p = (x − ℓ)/δ.
E[SR(x)] = ℓ + pδ = x (unbiased). Var = δ²p(1 − p) ≤ δ²/4.

**KL divergence** between reference distribution P (FP32 softmax) and test Q: `KL(P‖Q) = Σ P log(P/Q)` nats.
A KL of 6×10⁻⁴ nats per token means the distributions are nearly identical; for orientation (heuristic), good
8-bit quantization of a 7B model typically gives KL of order 10⁻³, 4-bit 10⁻²–10⁻¹ (Module 12 measures these).

**Expected top-1 flips.** If the logit perturbation at a position has standard deviation σ and the gap between the
top two logits is g, a flip needs the perturbation of the difference to exceed g: with independent Gaussian
noise, P(flip) ≈ Φ(−g / (σ√2)). Positions with g ≫ σ never flip; near-ties (g ≲ σ) flip ~half the time.

## 5. Practical implementation

### 5.1 Accumulation, rounding, overflow, underflow: [`code/accumulation_demo.py`](code/accumulation_demo.py)

```bash
cd modules/04-numerical-precision/code && python accumulation_demo.py
```

**Output on the reference machine:**

```
== 1. Sum of 100,000 fp16 values in [0, 0.02] (exact = 999.1490) ==
  fp16 accumulator (sequential)                     64.0000   rel err  93.595%
  fp32 accumulator (sequential)                    999.1519   rel err   0.000%
  fp16 + Kahan compensation                        999.0000   rel err   0.015%
  torch.sum(fp16 tensor) [fp32 internally]         999.0000   rel err   0.015%
  why: at a running total of 64 the fp16 ULP is 0.0625; every increment (<= 0.02) is less than half a ULP (0.03125), so total + x rounds back to total (swamping).
  torch.sum accumulates in fp32 but returns an fp16 result: 999.149 rounds to 999.0 (ULP at 512-1024 = 0.5).

== 2. bf16 accumulator, and stochastic rounding ==
  bf16 accumulator, round-to-nearest-even:     8.0000   rel err  99.20%
  bf16 accumulator, stochastic rounding:     988.0000   rel err   1.12%

== 3. Dot product of two length-4096 vectors (fp16 inputs) ==
  float64 reference                     -65.0573
  fp16 products, fp16 running sum       -65.4375   abs err 0.3802
  fp16 inputs, fp32 accumulate (torch) -65.0279   abs err 0.0294

== 4. Overflow: RMSNorm statistic mean(x^2) on an activation row with an outlier ==
  torch.float16   x^2 max        inf  mean(x^2)        inf  normalized outlier   0.0000  max|out|   0.0000
  torch.bfloat16  x^2 max  9.011e+04  mean(x^2)      104.5  normalized outlier  29.2500  max|out|  29.2500
  torch.float32   x^2 max      9e+04  mean(x^2)      104.4  normalized outlier  29.3581  max|out|  29.3581
  fp16: mean(x^2) = inf, rsqrt(inf) = 0, so the whole row is silently zeroed (no NaN, no error).
  -> HF's Qwen2RMSNorm/LlamaRMSNorm cast to float32 before this computation for exactly this reason.

== 5. Underflow: values below the smallest subnormal become 0 ==
    1e-05: fp16 -> 1.001e-05   bf16 -> 1.001e-05   fp8 e4m3 -> 0.000e+00
    1e-08: fp16 -> 0.000e+00   bf16 -> 1.001e-08   fp8 e4m3 -> 0.000e+00
    1e-30: fp16 -> 0.000e+00   bf16 -> 9.984e-31   fp8 e4m3 -> 0.000e+00
```

Reading it:

1. **FP16 accumulator: 64 instead of 999** — swamping, exactly at the predicted binade. FP32 accumulator: exact to
   7 digits. Kahan rescues FP16 completely (its 0.015% error is just the final rounding to FP16).
2. **BF16 with RNE stalls at 8**; with stochastic rounding it lands within 1.1% — unbiased rounding at work.
3. **A 4,096-long dot product** (typical hidden size): FP16 running sum is off by 0.38 (0.6%), FP32 accumulation by
   0.03 (the remaining error is from rounding the *inputs* to FP16). This is why FP32 accumulate is non-negotiable.
4. **FP16 RMSNorm with an outlier of 300 zeroes the row** without any NaN or warning. BF16 computes it correctly
   (29.25 vs 29.36: BF16 rounding of the output).
5. **Underflow**: 10⁻⁸ vanishes in FP16 and FP8 but survives in BF16.

### 5.2 Does the dtype change what the model says? [`code/precision_agreement.py`](code/precision_agreement.py)

```bash
python tools/gpu_lock_run.py python modules/04-numerical-precision/code/precision_agreement.py
```

Protocol: FP32 generates 48 greedy tokens for each of 5 prompts (English fact, Python code, explanation,
arithmetic word problem, French). Each dtype then scores *the same* prompt + FP32 continuation in one
teacher-forced pass (240 positions in total), and also generates freely.

**Output on the reference machine** (RTX 1000 Ada, Transformers 5.25.1, default attention, greedy):

```
model Qwen/Qwen2.5-0.5B-Instruct, device cuda, 5 prompts, 48 reference tokens each

fp32 max |hidden state| over all layers/prompts: 1632.1

dtype     top-1 agree    mean KL max |dlogit| max|hidden|  first greedy divergence (token index per prompt)
bfloat16        99.2%   5.98e-04        1.360      1624.0  ['none', 'none', 'none', 5, 'none']
float16        100.0%   1.64e-05        0.226      1635.0  ['none', 'none', 'none', 'none', 'none']

fp32 continuation of prompt 1: ' ______.\nA. Canberra\nB. Sydney\nC. Melbourne\nD. Brisbane\n\nTo determine'
```

Reading it:

* **FP16 is closer to FP32 than BF16 is** on this model: KL 1.6×10⁻⁵ vs 6.0×10⁻⁴ (36× smaller), max logit
  difference 0.23 vs 1.36, 100% vs 99.2% top-1 agreement. That is the 3 extra mantissa bits (8× finer rounding)
  at work, and it is safe *here* because activations peak at ~1,632, well inside FP16's range, and the
  dangerous reductions (RMSNorm, softmax) run in FP32 inside the model code.
* **BF16 flipped 2 of 240 next-token choices** (99.2%), at near-tie positions. In free generation, one prompt
  (the arithmetic word problem) diverged at token 5 — after that the text differs, but not necessarily for the
  worse. The other four produced identical 48-token continuations.
* **Both are "lossless" for practical purposes**: a KL of 6×10⁻⁴ nats is far below what quantization to 4 bits
  costs (Module 12). The reason to prefer BF16 is not accuracy on this model, it is **safety on models whose
  activations exceed 65,504** and the absence of any range tuning.
* The max |hidden| column barely changes across dtypes (1,624–1,635): the massive activation is a property of
  the model, not of the dtype.

## 6. Performance implications

* **FP32 accumulation is free in practice** on tensor cores (it is the standard path, 165 TFLOPS on a 4090, 18
  measured on the reference GPU); FP16 accumulation would be 2× faster on GeForce but numerically unacceptable for
  long dot products.
* **Upcasting norms/softmax to FP32 costs bandwidth**, not much compute — fused kernels (FlashAttention,
  fused RMSNorm in llama.cpp/vLLM) do it in registers without extra memory traffic.
* **Inference dtype choice**: BF16 ≈ FP16 in speed and memory; FP16 can be marginally more accurate, BF16 is
  range-safe. FP32 doubles memory and halves the decode bound for KL improvements of 10⁻⁴ — never worth it for
  serving; useful only as a reference.
* **Quantized models inherit all of this**: dequantized weights are multiplied in FP16/BF16 with FP32
  accumulation, so the accumulation story is the same; the extra error is the weight rounding of lesson 4.2.

## 7. Experiments

1. **Pairwise summation.** Implement recursive pairwise summation with an FP16 accumulator for the 100,000 values.
   Predict the error (≈ log₂(10⁵) ≈ 17 levels of rounding instead of 10⁵ sequential ones) and measure it.
2. **Where does the dot product break?** Repeat section 3 of the demo for lengths 256, 4,096, 65,536 and 10⁶
   with FP16 vs FP32 accumulation; plot error vs length.
3. **Find the near-ties.** In `precision_agreement.py`, record the FP32 top-2 logit gap at the positions where BF16
   disagreed. Confirm they are small (compare with the max |dlogit| of 1.36).
4. **Force an FP16 overflow in the model.** Monkey-patch `Qwen2RMSNorm.forward` to *not* upcast (compute in the
   input dtype) and rerun in FP16. Does anything break at 1,632-sized activations? (Prediction: yes — mean(x²)
   for that row exceeds 65,504 → the row is zeroed.) Measure the top-1 agreement afterwards.
5. **TF32.** Run the FP32 reference with `torch.set_float32_matmul_precision("high")` and compare it with the
   "highest" FP32 run, using the same metrics. Where does TF32 sit between FP16 and FP32?

## 8. Common mistakes

* **Accumulating in the input precision** in custom kernels or NumPy code (`np.sum(x_fp16, dtype=np.float16)`).
* **Judging a dtype by free-running generations** ("the BF16 output is different, so BF16 is broken"). Compare
  teacher-forced logits; one near-tie changes the whole continuation.
* **Ignoring silent failures:** the FP16 RMSNorm case produces no NaN, just zeros. Check activation statistics
  (`abs().max()`, `isfinite`) when changing dtypes.
* **Computing softmax without max subtraction** in custom code.
* **Using FP16 for a model trained in BF16** without checking activation ranges, or assuming the reverse (that
  BF16 is always more accurate).
* **Treating KL ≈ 0 on 5 prompts as proof** — use hundreds of diverse samples for real evaluations (Module 12).

## 9. Best practices

* Accumulate in FP32 (or wider) for every reduction; let GEMMs use FP32 accumulate (the default).
* Keep norms, softmax, and loss computations in FP32; use max-subtracted softmax; prefer fused kernels.
* Evaluate dtype/quantization changes with **teacher-forced KL and top-1 agreement against a higher-precision
  reference**, plus task metrics, on enough data (Module 12).
* Default to BF16 for inference; use FP16 only after checking the activation range, and FP32 only as a reference.
* Log the dtype, accumulation mode, and attention implementation with every accuracy number (`save_result` config).

## 10. Knowledge checks

1. At what running total does an FP16 accumulator stop growing when adding values ≤ 0.004? Show the calculation.
2. Why do GPUs accumulate FP16/BF16 products in FP32, even though FP16 accumulation is 2× faster on GeForce cards?
3. Explain why stochastic rounding gives a better sum than round-to-nearest-even even though each individual SR
   result has larger error.
4. Hugging Face's RMSNorm upcasts to FP32. What exactly would fail without it in FP16 for the lab model, given its
   max hidden-state magnitude of 1,632?
5. In the agreement experiment, FP16 was more faithful than BF16. Give the numerical reason, and explain why BF16
   is still the usual default.
6. A colleague reports "BF16 changed 30% of the generated text". What two measurements would you ask for?
7. *Implementation:* write `teacher_forced_kl(ref_logits, test_logits)` that returns mean KL(P_ref‖P_test) over
   positions, with both inputs as `[T, V]` float tensors, and verify it returns ~0 for identical inputs.

<details>
<summary>Answers</summary>

1. Stall when ½·ulp(T) > 0.004 → 2^(floor(log₂T) − 11) > 0.004 → floor(log₂T) − 11 > −7.97 → floor(log₂T) ≥ 4 →
   in the binade [16, 32): ulp(16) = 2⁻⁶ = 0.0156, half = 0.0078 > 0.004 → stalls at **16** (between 8 and 16 the
   half-ULP is 0.0039 < 0.004, so values close to 0.004 still round up; the sum crosses into [16, 32) and stops).
2. Because a dot product of length K accumulates K rounding errors; with FP16's unit roundoff 2⁻¹¹ and K in the
   thousands, swamping and accumulated error destroy the result (demo: 64 instead of 999; 0.38 vs 0.03 error on a
   4,096-long dot product). FP32 makes accumulation error negligible relative to input rounding.
3. RNE is deterministic: a small addend below ½ ULP is rounded away *every* time, a systematic bias. SR rounds up
   with probability proportional to the addend, so the expected value of every step is exact and errors average
   out over many steps (988 vs 8 out of 999).
4. For a row containing 1,632, mean(x²) includes 1,632² = 2.66×10⁶ / 896 + … — the *square* itself (2.66×10⁶)
   overflows FP16 (max 65,504) to inf before the mean; rsqrt(inf) = 0; the normalized row becomes all zeros
   (or NaN if 0 × inf appears), destroying that token's representation.
5. FP16 has 10 mantissa bits vs BF16's 7: 8× finer rounding of every layer output and of the residual stream. BF16
   is still the default because its 8-bit exponent makes overflow/underflow practically impossible for models
   trained in BF16, with no range checks or scaling, at the same speed and memory.
6. Teacher-forced metrics against an FP32 reference on the same inputs (top-1 agreement, KL), and the position of
   the first divergence in free generation (plus a task-quality metric if they care about "worse").
7. ```python
   import torch.nn.functional as F
   def teacher_forced_kl(ref_logits, test_logits):
       p = F.log_softmax(ref_logits.float(), -1)
       q = F.log_softmax(test_logits.float(), -1)
       return float(F.kl_div(q, p, log_target=True, reduction="batchmean"))
   x = torch.randn(10, 100); assert abs(teacher_forced_kl(x, x)) < 1e-7
   ```
</details>

## References

* N. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM 2002 (summation error bounds, Kahan):
  https://doi.org/10.1137/1.9780898718027
* W. Kahan, *Further remarks on reducing truncation errors*, CACM 1965: https://doi.org/10.1145/363707.363723
* S. Gupta et al., *Deep Learning with Limited Numerical Precision* (stochastic rounding), ICML 2015:
  https://arxiv.org/abs/1502.02551
* P. Micikevicius et al., *Mixed Precision Training*, ICLR 2018: https://arxiv.org/abs/1710.03740
* T. Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*, 2022:
  https://arxiv.org/abs/2208.07339
* M. Sun et al., *Massive Activations in Large Language Models*, 2024: https://arxiv.org/abs/2402.17762
* T. Dao et al., *FlashAttention* (online softmax with running max), 2022: https://arxiv.org/abs/2205.14135
* Hugging Face Transformers, `Qwen2RMSNorm` source: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/modeling_qwen2.py

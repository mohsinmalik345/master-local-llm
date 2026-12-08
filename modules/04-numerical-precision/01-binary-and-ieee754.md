# Lesson 4.1 — Binary & IEEE 754 floats

> **Track notes:** Everything in this lesson runs on the CPU (pure Python + PyTorch for cross-checks), on any OS,
> in under two seconds. No GPU needed. **Prerequisites:** M03 (you know that tensor cores multiply FP16/BF16 and
> that bytes per weight decide decode speed). **Effort:** 2–2.5 hours.

## 1. Learning objectives

1. Convert integers and fractions between decimal and binary, and explain two's complement.
2. Decode any IEEE 754 floating-point number by hand from its sign, exponent and mantissa bits — including
   subnormals, zero, infinity and NaN.
3. State and derive the range (max, min normal, min subnormal), machine epsilon and ULP of FP32, FP16, BF16
   and TF32.
4. Explain round-to-nearest-even and why `0.1` is not exactly representable.
5. Explain with numbers why BF16 is usually preferred over FP16 for LLMs.
6. Use the course's format emulator (`numerics.py`) to inspect bit patterns.

## 2. Conceptual explanation

### Bits and integers

A computer stores everything as bits. An unsigned n-bit integer with bits b_{n−1}…b_0 has value Σ b_i·2^i.
8 bits hold 0…255.

Signed integers use **two's complement**: the top bit has weight −2^{n−1}. In 8 bits, `10000000` = −128,
`11111111` = −1, `01111111` = +127. The range is −2^{n−1}…2^{n−1}−1: INT8 is −128…127, INT4 is −8…7. Integers
are *uniformly spaced*: the gap between neighbours is always 1, so their *relative* precision is terrible near
zero and great near the top. Quantization (Module 5) uses integers together with a **scale** to fix that.

### Binary fractions

Bits to the right of the binary point have weights 1/2, 1/4, 1/8, …: `0.101₂` = 0.5 + 0.125 = 0.625. A fraction
has a finite binary expansion only if its denominator is a power of two. **0.1 = 1/10 is not**: in binary it is
0.000110011001100…₂ repeating forever, so every binary format stores an approximation. In FP32, 0.1 is stored as
0.100000001490116…; in BF16 as 0.10009765625.

### Floating point: scientific notation in base 2

Fixed spacing cannot cover both 10⁻⁶ and 10⁶. Floating point stores a number like scientific notation:

```
value = (−1)^sign × 1.mantissa₂ × 2^(exponent − bias)
```

* **sign** (1 bit): 0 positive, 1 negative.
* **exponent** (E bits): stored as an unsigned integer with a **bias** of 2^{E−1}−1 subtracted, so it can be
  negative. It sets the *scale* (which power of two "binade" the number lives in).
* **mantissa / fraction / significand** (M bits): the digits after the implicit leading "1." It sets the
  *precision* within the binade.

The exponent bits buy **dynamic range** (how large and how small); the mantissa bits buy **precision** (how
finely spaced). Every format in this module is a choice of how to split the bits between them.

### The formats of this lesson

| Format | Bits | Sign | Exponent (bias) | Mantissa | Used for |
|---|---|---|---|---|---|
| FP32 (binary32) | 32 | 1 | 8 (127) | 23 | Reference precision; accumulators; optimizer state |
| FP16 (binary16, "half") | 16 | 1 | 5 (15) | 10 | Inference on GPUs without BF16; older mixed precision |
| BF16 (bfloat16, "brain float") | 16 | 1 | 8 (127) | 7 | Default LLM training/inference dtype on cc ≥ 8.0, TPUs |
| TF32 | 19 (stored in 32) | 1 | 8 (127) | 10 | Internal tensor-core mode for FP32 matmuls (lesson 3.3) |

BF16 is simply the top 16 bits of an FP32 number: same sign, same 8-bit exponent, mantissa cut from 23 to 7 bits.
FP16 keeps more mantissa (10 bits) but only a 5-bit exponent.

## 3. Internal mechanics

### Decoding: the four cases (IEEE 754)

Let `e` be the stored exponent field and `m` the stored mantissa field (as an integer):

| Exponent field | Mantissa field | Meaning | Value |
|---|---|---|---|
| 1 … 2^E−2 | any | **normal** | (−1)^s × (1 + m/2^M) × 2^(e − bias) |
| 0 | 0 | **zero** (+0 or −0) | 0 |
| 0 | ≠ 0 | **subnormal** (denormal) | (−1)^s × (m/2^M) × 2^(1 − bias) — no implicit 1 |
| 2^E−1 (all ones) | 0 | **infinity** | ±∞ |
| 2^E−1 | ≠ 0 | **NaN** (not a number) | result of 0/0, ∞−∞, √−1, … |

**Subnormals** fill the gap between zero and the smallest normal number with evenly spaced values, so that
`x − y = 0` only if `x = y` ("gradual underflow"). Without them, FP16 would jump from 6.1×10⁻⁵ straight to 0.
Some hardware modes flush subnormals to zero (FTZ) for speed.

**NaN propagates**: any arithmetic involving NaN gives NaN, and `NaN != NaN`. One NaN in a hidden state spreads
through the next matmul to every element, which is why a single overflow can turn a whole generation into
garbage (lesson 4.3).

### Worked decoding: 1.0, −2.0 and 0.0123 in FP16

`1.0` in FP16: sign 0, exponent field 01111 = 15 → 15 − 15 = 0, mantissa 0 → (1 + 0) × 2⁰ = 1.0.
Bits: `0 01111 0000000000`.

`0.0123` in FP16 (from the script below): `0 01000 1001001100`.
* exponent field 01000 = 8 → 8 − 15 = −7 → scale 2⁻⁷ = 0.0078125
* mantissa 1001001100₂ = 588 → 1 + 588/1024 = 1.57421875
* value = 1.57421875 × 0.0078125 = 0.012298583984375 (error 0.0115%)

### Rounding: round-to-nearest, ties-to-even (RNE)

When a real number falls between two representable values, IEEE 754's default rounds to the nearer one; on an
exact tie it picks the one whose last mantissa bit is 0 ("even"). Ties-to-even avoids the systematic upward bias
of "round half up" over many operations. All GPU casts (`x.to(torch.bfloat16)`) use RNE. Other modes exist
(toward zero, toward ±∞, and *stochastic rounding*, lesson 4.3).

### Overflow

A result larger than the format's maximum becomes **±∞** in IEEE formats (precisely: anything ≥ max + ½ULP
rounds to ∞). In FP16 the maximum is 65,504, so 65,519 rounds to 65,504 but 65,520 becomes ∞ (both verified by
the course's tests against PyTorch). In BF16 the maximum is ~3.39×10³⁸ — practically unreachable.

## 4. Mathematics

For a format with E exponent bits, M mantissa bits, bias = 2^{E−1} − 1:

* **Largest finite:** `max = (2 − 2^−M) × 2^(2^E − 2 − bias)`
* **Smallest normal:** `min_normal = 2^(1 − bias)`
* **Smallest subnormal:** `min_sub = 2^(1 − bias − M)`
* **Machine epsilon** (gap between 1 and the next number): `ε = 2^−M`
* **ULP** (unit in the last place) of x: `ulp(x) = 2^(floor(log2|x|) − M)` for normal x.
  The ULP doubles at every power of two: numbers get coarser as they grow.
* **Relative rounding error** of RNE is at most `ε/2` (the "unit roundoff" u).
* **Decimal digits of precision** ≈ (M+1) × log₁₀2.
* **Dynamic range** (in binades) ≈ max exponent − min exponent.

### Worked numbers

FP16 (E = 5, M = 10, bias 15):
* max = (2 − 2⁻¹⁰) × 2^(30 − 15) = 1.9990234375 × 32,768 = **65,504**
* min_normal = 2⁻¹⁴ = 6.10×10⁻⁵; min_sub = 2⁻²⁴ = 5.96×10⁻⁸; ε = 2⁻¹⁰ = 9.77×10⁻⁴ (≈ 3.3 digits)

BF16 (E = 8, M = 7, bias 127):
* max = (2 − 2⁻⁷) × 2^(254 − 127) ≈ **3.39×10³⁸**; min_normal = 2⁻¹²⁶ ≈ 1.18×10⁻³⁸; ε = 2⁻⁷ = 0.0078 (≈ 2.4 digits)

FP32: max ≈ 3.40×10³⁸, ε = 2⁻²³ ≈ 1.19×10⁻⁷ (≈ 7.2 digits).

**ULP example:** what is the spacing of FP16 numbers near 1,000? floor(log₂ 1000) = 9 → ulp = 2^(9−10) = 0.5.
So FP16 can store 1000.5 exactly but not 1000.25. In BF16: ulp = 2^(9−7) = 4 → 1000.5 becomes 1000.0
(the script shows exactly this).

### Why BF16 beats FP16 for LLMs, with numbers

| Property | FP16 | BF16 | Matters because |
|---|---|---|---|
| Max | 65,504 | 3.4×10³⁸ | LLM activations contain outliers of hundreds to thousands; squares/sums of them exceed 65,504 |
| Min normal | 6.1×10⁻⁵ | 1.2×10⁻³⁸ | Small gradients, probabilities, and attention weights underflow in FP16 |
| ε (relative precision) | 9.8×10⁻⁴ | 7.8×10⁻³ | BF16 is 8× coarser — acceptable because networks are noise-tolerant and accumulations happen in FP32 |
| Conversion from FP32 | needs range checks / loss scaling | truncate/round the mantissa | BF16 training needs no loss scaling |

The trade is **8× worse precision for a ~10³⁴× larger maximum** (and a ~10³³× smaller minimum normal). Neural networks tolerate relative noise of 10⁻³
well; they do not tolerate an `inf`. Concretely, Qwen2.5-0.5B's largest hidden-state magnitude on our test
prompts was **1,632** (lesson 4.3 measures it): fine in either format as a value, but its square (2.7×10⁶)
overflows FP16 — that is why Hugging Face's RMSNorm upcasts to FP32 before squaring. Models *trained* in BF16
can produce activations beyond 65,504 when run in FP16 — the classic example is T5, whose FP16 inference
overflowed to inf/NaN until Hugging Face added clamping workarounds, and LLM.int8() (Dettmers et al., 2022)
documents activation outliers that grow with model scale. When a model card says "use BF16", believe it.

FP16 still has a place: its 3 extra mantissa bits make it *more accurate* than BF16 when values stay in range.
Lesson 4.3 measures exactly that on the lab model: FP16 agreed with FP32 on 100% of next tokens, BF16 on 99.2%.

## 5. Practical implementation

The course's emulator [`code/numerics.py`](code/numerics.py) implements any ExMy float format with RNE in plain
Python (readable, slow), plus integer and microscaling quantizers used in lesson 4.2. Its tests in
`tests/test_numerics.py` check it bit-for-bit against PyTorch's casts on 2,000+ random values:

```bash
python -m pytest tests/test_numerics.py -q
# 13 passed in 2.99s     (reference machine)
```

[`code/dtype_tour.py`](code/dtype_tour.py) prints format limits and the same values in every format:

```bash
cd modules/04-numerical-precision/code
python dtype_tour.py
```

**Output on the reference machine (parts 1 and 2):**

```
== Part 1: format limits ==
format     bits          max   min normal  min subnormal    epsilon ~decimal digits
fp32         32    3.403e+38    1.175e-38      1.401e-45  1.192e-07             7.2
fp16         16     6.55e+04    6.104e-05       5.96e-08  0.0009766             3.3
bf16         16     3.39e+38    1.175e-38      9.184e-41   0.007812             2.4
tf32         19    3.401e+38    1.175e-38      1.148e-41  0.0009766             3.3
fp8_e4m3      8          448      0.01562       0.001953      0.125             1.2
fp8_e5m2      8    5.734e+04    6.104e-05      1.526e-05       0.25             0.9
fp6_e2m3      6          7.5            1          0.125      0.125             1.2
fp6_e3m2      6           28         0.25         0.0625       0.25             0.9
fp4_e2m1      4            6            1            0.5        0.5             0.6

cross-check with torch.finfo:
  fp16      torch max=65504      tiny=6.104e-05  eps=0.000976562 -> matches
  bf16      torch max=3.38953e+38 tiny=1.175e-38  eps=0.0078125 -> matches
  fp8_e4m3  torch max=448        tiny=0.01562    eps=0.125    -> matches
  fp8_e5m2  torch max=57344      tiny=6.104e-05  eps=0.25     -> matches

== Part 2: the same values in every float format (round-to-nearest-even) ==

x = 0.0123
  fp32      0 01111000 10010011000010111110000   ->     0.012299999594688416  rel err    0.0000%
  fp16      0 01000 1001001100                   ->        0.012298583984375  rel err    0.0115%
  bf16      0 01111000 1001010                   ->          0.0123291015625  rel err    0.2366%
  fp8_e4m3  0 0000 110                           ->               0.01171875  rel err    4.7256%
  fp8_e5m2  0 01000 10                           ->               0.01171875  rel err    4.7256%

x = -0.4375
  fp32      1 01111101 11000000000000000000000   ->                  -0.4375  rel err    0.0000%
  fp16      1 01101 1100000000                   ->                  -0.4375  rel err    0.0000%
  bf16      1 01111101 1100000                   ->                  -0.4375  rel err    0.0000%
  fp8_e4m3  1 0101 110                           ->                  -0.4375  rel err    0.0000%
  fp8_e5m2  1 01101 11                           ->                  -0.4375  rel err    0.0000%

x = 3.14159265
  fp32      0 10000000 10010010000111111011011   ->       3.1415927410125732  rel err    0.0000%
  fp16      0 10000 1001001000                   ->                 3.140625  rel err    0.0308%
  bf16      0 10000000 1001001                   ->                 3.140625  rel err    0.0308%
  fp8_e4m3  0 1000 101                           ->                     3.25  rel err    3.4507%
  fp8_e5m2  0 10000 10                           ->                      3.0  rel err    4.5070%

x = 1000.5
  fp32      0 10001000 11110100010000000000000   ->                   1000.5  rel err    0.0000%
  fp16      0 11000 1111010001                   ->                   1000.5  rel err    0.0000%
  bf16      0 10001000 1111010                   ->                   1000.0  rel err    0.0500%
  fp8_e4m3  0 1111 111                           ->                      nan  OVERFLOW
  fp8_e5m2  0 11001 00                           ->                   1024.0  rel err    2.3488%

x = 70000.0
  fp32      0 10001111 00010001011100000000000   ->                  70000.0  rel err    0.0000%
  fp16      0 11111 0000000000                   ->                      inf  OVERFLOW
  bf16      0 10001111 0001001                   ->                  70144.0  rel err    0.2057%
  fp8_e4m3  0 1111 111                           ->                      nan  OVERFLOW
  fp8_e5m2  0 11111 00                           ->                      inf  OVERFLOW

x = 1e-06
  fp32      0 01101011 00001100011011110111101   ->    9.999999974752427e-07  rel err    0.0000%
  fp16      0 00000 0000010001                   ->   1.0132789611816406e-06  rel err    1.3279%
  bf16      0 01101011 0000110                   ->     9.98377799987793e-07  rel err    0.1622%
  fp8_e4m3  0 0000 000                           ->                      0.0  rel err  100.0000%
  fp8_e5m2  0 00000 00                           ->                      0.0  rel err  100.0000%
```

Things to notice (FP8 rows are explained in lesson 4.2):

* **The BF16 bits are the first 16 bits of the FP32 bits**, rounded: compare `0 01111000 10010011…` with
  `0 01111000 1001010` (the 8th mantissa bit rounded up).
* **−0.4375 = −1.11₂ × 2⁻²** needs only 2 mantissa bits, so every format stores it exactly. Values with short
  binary expansions are exact; most real weights are not.
* **π costs 0.03% in both FP16 and BF16** here by coincidence: BF16 rounds `1.1001001000011…` up to
  `1.1001001`, which happens to equal FP16's nearest value. On average BF16's error is 8× FP16's.
* **70,000 → ∞ in FP16, 70,144 in BF16** (0.2% error but finite).
* **10⁻⁶ in FP16 is a subnormal** (exponent field 00000): only 5 significant bits remain (`10001`), so the
  relative error is 1.3% — subnormals lose precision gradually. BF16 stores it as a normal number with 0.16% error.

## 6. Performance implications

* **Memory and bandwidth:** FP32 = 4 bytes/parameter, FP16/BF16 = 2. Qwen2.5-0.5B: 1.98 GB vs 0.99 GB; an 8B
  model: 32 GB vs 16 GB. Halving bytes doubles the decode bandwidth bound (lesson 3.4).
* **Compute:** FP16/BF16 tensor cores deliver ~6–7× the FP32 throughput on the reference GPU (2.7 vs 18 TFLOPS,
  lesson 3.3).
* **Accuracy:** inference in BF16 or FP16 is effectively lossless for LLMs trained in BF16 (lesson 4.3 measures
  KL divergence 6×10⁻⁴ for BF16, 1.6×10⁻⁵ for FP16 against FP32 on the lab model).
* **Hardware support:** BF16 needs compute capability ≥ 8.0 (Ampere). On a Turing T4 or GTX 10xx, PyTorch may
  emulate BF16 slowly or refuse; use FP16 there and watch for overflow.

## 7. Experiments

1. **Hand-decode three numbers** from their bit patterns before running `dtype_tour.py`: FP16 `0 10101 0100000000`,
   BF16 `1 10000010 0100000`, FP16 `0 00000 0000000001`. Check with `numerics.decode_bits`.
2. **ULP walk.** Use `numerics.ulp(x, "fp16")` for x = 1, 10, 100, 1,000, 10,000, 60,000 and plot ulp/x (relative
   spacing). It saw-tooths between 2⁻¹¹ and 2⁻¹⁰: constant relative precision is the whole point of floating point.
3. **When does x + 1 == x?** Find the smallest power of two where `torch.tensor(x, dtype=d) + 1 == x` for FP16,
   BF16 and FP32. Predict from ε first (2¹¹, 2⁸, 2²⁴).
4. **Round-trip a real checkpoint.** Load one tensor from Qwen2.5-0.5B's `model.safetensors` (it is stored in
   BF16), convert to FP16 and back, and count how many values changed (hint: only values below FP16's normal
   range can change — why?).

## 8. Common mistakes

* **Saying BF16 is "more precise" than FP16.** It has less precision (7 vs 10 mantissa bits) and far more range.
* **Forgetting the implicit leading 1** when decoding normal numbers, or adding it for subnormals.
* **Comparing floats with `==`** (or expecting `0.1 + 0.2 == 0.3`). Use tolerances (`torch.allclose`).
* **Assuming NaN comparisons work:** `x == float('nan')` is always False; use `torch.isnan`.
* **Converting a BF16-trained checkpoint to FP16 without checking activation ranges.**
* **Mixing up GB of parameters:** "FP16 model of 7B parameters" is 14 GB, not 7 GB.

## 9. Best practices

* Default to **BF16** for inference and fine-tuning on cc ≥ 8.0 GPUs; use FP16 only when BF16 is unavailable or
  when you have verified the model's activation range.
* Keep reductions (norm statistics, softmax sums, loss) in FP32 — the frameworks do this; custom code should too.
* When debugging numerics, print `torch.finfo(dtype)` and the tensor's `abs().max()` side by side.
* Use `torch.isfinite(x).all()` checks at layer boundaries when a model produces garbage in a new dtype.

## 10. Knowledge checks

1. Write −6.5 in FP16 bits.
2. Why is 0.1 not exactly representable in any binary floating-point format?
3. Derive FP16's maximum value from its field widths.
4. What is the ULP of BF16 at 300? Can BF16 represent 301?
5. Give two numerical reasons to prefer BF16 for LLM inference, and one reason FP16 can be more accurate.
6. What happens to a single NaN in a hidden state after the next linear layer?
7. *Implementation:* write `bits_of(x, dtype)` that returns the bit string of a PyTorch scalar in FP16 or BF16 using
   `tensor.view(torch.int16)` (no emulator), and check it against `numerics.encode_bits`.

<details>
<summary>Answers</summary>

1. −6.5 = −1.101₂ × 2². Sign 1; exponent 2 + 15 = 17 = 10001; mantissa 1010000000 → `1 10001 1010000000`.
2. 1/10 has a factor 5 in its denominator; a finite binary fraction has a power-of-two denominator, so the
   expansion repeats (0.0001100110011…₂) and must be rounded.
3. Largest non-reserved exponent field 11110 = 30 → 30 − 15 = 15; largest mantissa 1.1111111111₂ = 2 − 2⁻¹⁰ →
   (2 − 2⁻¹⁰) × 2¹⁵ = 65,504.
4. floor(log₂300) = 8 → ulp = 2^(8−7) = 2. BF16 represents 300 and 302, not 301 (301 rounds to the even
   mantissa: 300 or 302 depending on the last bit; here it is a tie, so RNE picks the even one, 300).
5. (a) Range: activation outliers and their squares exceed 65,504 in FP16 but not BF16. (b) Underflow: small values
   below 6×10⁻⁵ lose precision or vanish in FP16. FP16's 10-bit mantissa gives 8× finer relative precision when
   values stay in range.
6. Every output element of the matmul that sums over it becomes NaN (NaN × w + … = NaN), and the next layers
   spread it to the whole hidden state.
7. ```python
   def bits_of(x, dtype):
       v = int(torch.tensor(x, dtype=dtype).view(torch.int16)) & 0xFFFF
       b = f"{v:016b}"
       e = 5 if dtype == torch.float16 else 8
       return f"{b[0]} {b[1:1 + e]} {b[1 + e:]}"
   assert bits_of(0.0123, torch.float16) == numerics.encode_bits(0.0123, "fp16")
   ```
</details>

## References

* IEEE, *IEEE Standard for Floating-Point Arithmetic (IEEE 754-2019)*: https://standards.ieee.org/ieee/754/6210/
* D. Goldberg, *What Every Computer Scientist Should Know About Floating-Point Arithmetic*, ACM Computing Surveys
  1991: https://doi.org/10.1145/103162.103163
* Google Cloud, *bfloat16: The secret to high performance on Cloud TPUs*:
  https://cloud.google.com/blog/products/ai-machine-learning/bfloat16-the-secret-to-high-performance-on-cloud-tpus
* D. Kalamkar et al., *A Study of BFLOAT16 for Deep Learning Training*, 2019: https://arxiv.org/abs/1905.12322
* P. Micikevicius et al., *Mixed Precision Training*, ICLR 2018 (FP16 + loss scaling): https://arxiv.org/abs/1710.03740
* PyTorch, `torch.finfo`: https://pytorch.org/docs/stable/type_info.html

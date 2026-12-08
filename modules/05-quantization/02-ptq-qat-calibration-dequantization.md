# Lesson 5.2 — PTQ, QAT, calibration & dequantization

> **Track notes:** Parts A–C of the code run on CUDA, Apple (`--device mps`) and CPU (slow: ~10 min). Part D
> (kernel timing) needs an NVIDIA GPU with bitsandbytes (Linux, Windows or WSL2). **Prerequisites:** Lesson 5.1.
> **Effort:** 3 hours.

## 1. Learning objectives

1. Distinguish **post-training quantization (PTQ)** from **quantization-aware training (QAT)**, and know when
   each is used for LLMs today.
2. Explain why **activations** are much harder to quantize than weights, and measure the outlier features that
   cause it in a real model.
3. Distinguish **dynamic** from **static** quantization and explain what a **calibration dataset** is, how big it
   needs to be, and how it can mislead you.
4. Explain the **LLM.int8()** mixed-precision decomposition and show, numerically, that it removes the outlier
   problem.
5. Explain **where dequantization happens** in a weight-only kernel, and why weight-only quantization speeds up
   decode (one token) but can slow down prefill (many tokens). Measure it.

## 2. Conceptual explanation

### 2.1 PTQ vs QAT

**Post-training quantization (PTQ)** takes a finished model and quantizes it, with no further gradient-based
training of the weights. Everything in lesson 5.1 was PTQ with round-to-nearest. PTQ methods range from
data-free (RTN, bitsandbytes, HQQ — no calibration data at all) to calibration-based (GPTQ, AWQ, llama.cpp
imatrix, static activation quantization — a few hundred sample sequences, no labels, minutes to hours on one GPU).
**Almost every quantized LLM you download is PTQ.** It is cheap, needs no training data or training setup, and is
good enough at ≥ 4 bits for models ≥ 7B.

**Quantization-aware training (QAT)** keeps training (or fine-tuning) the model while simulating quantization in
the forward pass, so the weights *learn* to sit where the quantization grid can represent them. The backward pass
needs a trick because `round()` has zero gradient almost everywhere: the **straight-through estimator (STE)**
pretends rounding is the identity when computing gradients (section 4.4). QAT recovers more accuracy than PTQ at
low bit widths, but costs a training run with the original data mix. Model vendors increasingly ship QAT
checkpoints: for example Google's Gemma 3 "QAT" releases (2025) and Meta's quantized Llama 3.2 1B/3B
(QAT + LoRA, 2024) were trained so their 4-bit versions lose less quality than PTQ of the same model. As an
engineer running models locally you *consume* QAT models; you rarely run QAT yourself (it is a fine-tuning job —
Module 11 has the machinery). **QLoRA is not QAT**: it freezes an NF4-quantized base and trains 16-bit adapters
on top (lesson 11.3).

| | PTQ | QAT |
|---|---|---|
| Needs training data | no (calibration text at most) | yes (representative training mix) |
| Compute | seconds (RTN) to hours (GPTQ 70B) | a fine-tuning run (GPU-days for large models) |
| Quality at 8-bit | ≈ lossless | ≈ lossless |
| Quality at 4-bit, ≥7B | small loss with GPTQ/AWQ/K-quants | smaller |
| Quality at ≤3-bit or small models | large loss | much better, still lossy |
| Who does it | you, with llama.cpp / GPTQModel / llm-compressor | the model vendor, usually |

### 2.2 Weights vs activations

Weights are fixed: you can study them offline, use any amount of compute, and the distribution is roughly
bell-shaped (lesson 5.1, part B). **Activations** — the vectors flowing into each linear layer — are created fresh
for every token. They have two properties that make them hostile to quantization:

1. **Systematic outlier features.** Dettmers et al. (2022) found that in transformer LLMs a small number of
   hidden dimensions (feature channels) take values 10–100× larger than the rest, in almost every token, and that
   in their OPT experiments this became systematic from ~6.7B parameters. They matter: zeroing them destroys the
   model. Our 0.5B model already shows it: in part A below, the input to layer 12's `q_proj` has a median
   per-channel maximum of 3.1 but channel 62 reaches 39 (13× larger).
2. **Dynamic range varies by token and by layer.** One token's activation vector may be 10× larger than the next.

With one scale per tensor, an outlier channel of magnitude 39 sets the step size at 39/127 ≈ 0.31 for INT8, so
every ordinary value below ±0.15 rounds to zero. That is why **W8A8 per-tensor quantization of our model raised
perplexity by 390–490 %** while weight-only INT8 was lossless (part C).

### 2.3 Dynamic vs static quantization

* **Dynamic quantization:** activation scales are computed *at run time* from the actual tensor (e.g. the absmax
  of each token's vector), just before the matmul. No calibration needed; adapts to every input; costs a
  reduction (max over the row) per token per layer.
* **Static quantization:** activation scales are *fixed in advance* from a calibration run and stored in the
  checkpoint. No run-time reduction, kernels can be fully fused — but any input whose range differs from the
  calibration data gets clipped (too large) or coarsely rounded (too small).

Weights are always "static" (quantized once). For LLM inference engines: W8A8-INT8 recipes in vLLM/llm-compressor
commonly use **per-channel static weights + per-token dynamic activations**; FP8 checkpoints come in both
static-per-tensor and dynamic-per-token activation flavours (lesson 5.6); llama.cpp quantizes activations
dynamically (below).

### 2.4 Calibration datasets

A **calibration dataset** is a small set of unlabeled text sequences fed through the model so a quantization
method can observe real activations. It is used to:

* set static activation ranges (min/max or percentile per tensor);
* build each layer's Hessian `XᵀX` for GPTQ (lesson 5.3);
* measure per-channel activation magnitudes for AWQ (5.3) and the llama.cpp importance matrix (5.5);
* run the EXL2/EXL3 "measurement" pass that decides per-layer bit widths (5.6).

Typical sizes from the papers/tools: GPTQ used 128 random 2,048-token segments of C4; AWQ ~128 samples of the
Pile validation set (512 tokens each); llama.cpp imatrix files are commonly computed on ~100 k–500 k tokens of
mixed text. Practical facts:

* **More is not much better past a few hundred sequences**, but too few (≪ 10k tokens) gives noisy statistics,
  and a rank-deficient Hessian for wide layers (GPTQ's dampening term exists partly for this).
* **Domain matters.** Calibrating a code model on Wikipedia, or a multilingual model on English only, protects the
  wrong channels. Calibrate on text that looks like your workload.
* **Never evaluate on your calibration text.** It overstates quality. In this module calibration uses WikiText-2
  tokens 150,000+ and evaluation the first 4,096–8,192 tokens.
* **Chat models** should see chat-formatted text during calibration if they will be used in chat.

### 2.5 Dequantization during inference — where it actually happens

Weight-only quantized models do **not** store a 16-bit copy of the weights anywhere. The packed 4-bit codes stay
in VRAM; each matmul kernel loads them and converts them to 16-bit *in registers*, a tile at a time, right before
the multiply-accumulate:

```
                VRAM (global memory)                       one thread block of the kernel
  ┌───────────────────────────────────────┐      ┌──────────────────────────────────────────────┐
  │ packed int4 codes   (0.5 byte/weight) │─────►│ 1. load a tile of codes + its scales/zeros    │
  │ fp16 scales/zeros   (≈0.03 byte/w)    │─────►│ 2. unpack nibbles  q = (byte >> 4k) & 0xF     │
  │                                       │      │ 3. dequantize      w = (q − z) · s   (fp16)   │
  │ fp16 activations x  (tiny at decode)  │─────►│ 4. multiply-accumulate  acc += x · w  (fp32)  │
  └───────────────────────────────────────┘      │    on CUDA cores (GEMV) or tensor cores (GEMM)│
                                                  │ 5. write y (fp16)                             │
                                                  └──────────────────────────────────────────────┘
  Bytes moved from VRAM per weight: 0.53 instead of 2  →  ~3.8× less traffic  →  faster when bandwidth-bound
  Extra work per weight: shift, mask, subtract, multiply  →  slower when compute-bound
```

Concrete implementations:

* **bitsandbytes 4-bit**: at batch size 1 it uses a dedicated GEMV kernel that dequantizes NF4/FP4 on the fly;
  for larger inputs it dequantizes the weight to a temporary 16-bit matrix and calls cuBLAS (part D shows the cost).
* **GPTQ/AWQ in vLLM, TGI, ExLlama**: fused kernels such as **Marlin** / Machete (vLLM) or ExLlama's kernels
  dequantize inside the GEMM tile loop and feed tensor cores.
* **llama.cpp (ggml)** goes one step further: for most quantized types the CUDA and CPU backends *also quantize
  the activation vector on the fly* (to `Q8_1` on CUDA, to the type's `vec_dot_type` such as `Q8_0`/`Q8_K` on CPU)
  and then compute **integer dot products** between the 4-bit weight codes and 8-bit activation codes (e.g. the
  `dp4a` instruction), applying both scales at the end. So a "Q4_K_M" model actually runs most matmuls as roughly
  W4A8 with dynamic per-block activation quantization. That is part of why ggml's quality is measured end to end
  (perplexity/KL) rather than inferred from the weight format.

## 3. Internal mechanics

### 3.1 The full picture of a quantized linear layer

```
                    ┌─────────────── weight-only (W4A16): GGUF*, GPTQ, AWQ, NF4, HQQ, EXL2/3 ───────────────┐
 x (fp16) ─────────►│ y = x · dequant(Wq)ᵀ            weights 4-bit in memory, math in fp16/fp32           │
                    └──────────────────────────────────────────────────────────────────────────────────────┘
                    ┌─────────────── weight+activation (W8A8): SmoothQuant, FP8, LLM.int8() ────────────────┐
 x (fp16) ─► quant ►│ y = (s_x · s_w) ⊙ (x_q · W_qᵀ)  int8×int8→int32 (or fp8×fp8→fp32) on tensor cores    │
     ↑ dynamic: s_x = max|x_row|/127 computed now   static: s_x read from the checkpoint                   │
                    └──────────────────────────────────────────────────────────────────────────────────────┘
 *ggml additionally quantizes x per block of 32 to 8-bit internally (section 2.5)
```

### 3.2 LLM.int8(): split the matmul by columns

Because outliers live in a few *feature columns* of `X` (the same channels for nearly all tokens), Dettmers et al.
split the inner dimension of the matmul:

```
 X (tokens × in)          Wᵀ (in × out)
 ┌───────┬─┬───────┐      ┌─────────────┐
 │       │█│       │      │             │  regular rows of Wᵀ  ──► int8 × int8 (vector-wise scales)
 │ int8  │█│ int8  │  ×   ├─────────────┤
 │       │█│       │      │█████████████│  rows for outlier columns ──► fp16 × fp16
 └───────┴─┴───────┘      └─────────────┘
     █ = columns with any |x| > 6 (threshold)          y = y_int8 + y_fp16
```

Typically < 1 % of columns are outliers, so > 99 % of the arithmetic is int8. The cost is the bookkeeping: finding
outlier columns at run time and running two matmuls — bitsandbytes' `load_in_8bit` is therefore *slower* than
FP16 for prefill-sized inputs on many GPUs, and is mainly a memory saver.

## 4. Mathematics

### 4.1 Quantized matmul with per-token and per-channel scales

Let `X ∈ ℝ^{T×K}` (T tokens, K input features), `W ∈ ℝ^{N×K}` (N outputs). Per-token activation scales
`a_t = max_k |X_tk| / 127`, per-output-channel weight scales `b_n = max_k |W_nk| / 127`, codes
`X̃_tk = round(X_tk / a_t)`, `W̃_nk = round(W_nk / b_n)`. Then

```
Y_tn = Σ_k X_tk W_nk ≈ Σ_k (a_t X̃_tk)(b_n W̃_nk) = a_t · b_n · Σ_k X̃_tk W̃_nk
```

Both scales factor out of the sum, so the inner product is pure int8 × int8 → int32 (tensor-core friendly), and
one fp32 multiply per output rescales it. This is why "per-token activations × per-channel weights" is the
standard W8A8 granularity: **any finer granularity along K would break the factorisation.**

### 4.2 Static calibration: min-max vs percentile

Given calibration activations `{x}` for a tensor, the static symmetric scale is

```
s_minmax = max|x| / 127            s_pct = Q_p(|x|) / 127   (Q_p = p-th percentile, e.g. p = 99.99)
```

Min-max never clips but wastes resolution on rare extremes; the percentile clips the top `(100 − p) %` of values
(they saturate at ±127·s) in exchange for a finer step for everything else. The optimal choice minimises total
error = rounding error (∝ s²/12 for in-range values) + clipping error (Σ (|x| − 127s)² over clipped values).
Other calibrators (MSE-optimal search, KL/entropy calibration as in TensorRT) search `s` to minimise that sum.

### 4.3 Worked example: why one outlier kills per-tensor INT8

Token activations for 4 channels, two tokens: `x₁ = [0.12, −0.30, 0.05, 39.0]`, `x₂ = [0.40, 0.08, −0.22, 35.0]`.

*Per-tensor* (static or dynamic): `s = 39.0/127 = 0.3071`.
`x₁ / s = [0.39, −0.98, 0.16, 127]` → codes `[0, −1, 0, 127]` → `x̂₁ = [0, −0.307, 0, 39.0]`.
The three ordinary values have errors 0.12, 0.007, 0.05 — 100 %, 2 %, 100 % relative error.

*Per-token* (dynamic): token 2 gets `s₂ = 35/127 = 0.2756`; nothing improves, because the outlier is in every
token. *Per-token without the outlier column* (LLM.int8() decomposition): channels 1–3 of token 1 use
`s = 0.30/127 = 0.00236`, codes `[51, −127, 21]`, reconstruction `[0.1205, −0.300, 0.0496]` — errors < 0.5 %;
channel 4 (39.0) goes through the fp16 path exactly.

### 4.4 QAT and the straight-through estimator

QAT trains with `ŵ = s · clamp(round(w/s), q_min, q_max)` in the forward pass. The true derivative
`∂ŵ/∂w` is 0 almost everywhere (round is a staircase), which would stop learning. The STE uses

```
∂L/∂w ≈ ∂L/∂ŵ · 1[q_min ≤ w/s ≤ q_max]
```

i.e. pass the gradient straight through inside the representable range, zero it where the value is clipped.
Learned-step-size variants (LSQ) also learn `s` by gradient descent. The full-precision "latent" weights are kept
during training and discarded afterwards — only the quantized model is shipped.

### 4.5 Bytes and speed of a weight-only matmul

For one linear layer `N × K` at decode (T = 1 token): bytes read ≈ `N·K·bits_eff/8` (weights) + `2K` (input) +
`2N` (output); FLOPs = `2NK`. Arithmetic intensity (lesson 3.4) = `2NK / (N K bits_eff / 8) = 16 / bits_eff`
FLOP/byte: 1 for FP16, ~3.8 for 4-bit. The RTX 1000 Ada balances ~15 TFLOP/s (FP16 tensor-core matmul, measured
in Module 3) against ~134 GB/s ≈ 110 FLOP/byte, so **decode is bandwidth-bound by a factor of ~25–100**: cutting bytes 3.8× should
cut time up to 3.8×. At T = 512 the intensity becomes `512 × 16/bits_eff` → compute-bound; now the dequantization
instructions are pure overhead, and the 4-bit path can be slower than FP16 on tensor cores.

## 5. Practical implementation

[`code/activation_quant.py`](code/activation_quant.py) uses the primitives from [`code/quantlib.py`](code/quantlib.py):
`fake_quant_act` (per-token / per-tensor / static), `calibrate_scale` (min-max / percentile),
`int8_vectorwise_matmul` (section 4.1), `llm_int8_matmul` (section 3.2). Part C attaches *forward pre-hooks* to
every `nn.Linear` so each layer's input is fake-quantized before the (fake-quantized) weight multiplies it — a
faithful simulation of W8A8 accuracy without writing kernels.

```bash
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/05-quantization/code/activation_quant.py
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/05-quantization/code/activation_quant.py --kernels-only
```

**Output on the reference machine** (parts A–C; calibration = 8,192 tokens, evaluation = first 4,096 tokens):

```
model=Qwen/Qwen2.5-0.5B-Instruct device=cuda calibration tokens=8192

== A. Activation outliers (inputs of layer-12 linears, calibration tokens) ==
input of                         tokens median ch. absmax top channel absmax  ratio    top-3 channels  tokens with |x|>6 in top ch.
L12.self_attn.q_proj               8192             3.125              39.25     13    [62, 208, 173]                          0.4%
L12.self_attn.o_proj               8192             1.047               5.28      5       [2, 26, 21]                          0.0%
L12.mlp.down_proj                  8192             1.047               8.69      8  [2673, 551, 2335]                          0.0%

== B. One layer, W8A8 output error on held-out tokens (rel. error of y = x W^T) ==
scheme                                    q_proj      o_proj   down_proj
W8A16                                     0.0076      0.0124      0.0115
W8A8 dyn per-token                        0.0247      0.0212      0.0366
W8A8 dyn per-tensor                       0.0668      0.0559      0.1217
W8A8 static minmax                        0.0668      0.0531      0.1624
W8A8 static p99.99                        0.0554      0.0368      0.0795
LLM.int8() t=6                            0.0077      0.0212      0.0362
int8 vector-wise (no outlier split)       0.0247      0.0212      0.0366
LLM.int8() outlier columns (of in)       45/896       0/896       2/4864

== C. Whole-model perplexity, WikiText-2 first 4096 tokens (simulated quantization) ==
BF16 (W16A16)              ppl=    16.347  (+0.0%)
W8A16 per-channel          ppl=    16.294  (-0.3%)
W8A8 dyn per-token         ppl=    16.694  (+2.1%)
W8A8 dyn per-tensor        ppl=    79.719  (+387.7%)
W8A8 static minmax         ppl=    95.688  (+485.4%)
W8A8 static p99.99         ppl=    83.571  (+411.2%)
W8A8 LLM.int8()-style      ppl=    16.301  (-0.3%)
W4A16 g128 asym            ppl=    19.727  (+20.7%)
W8A4 dyn per-token         ppl=  9554.577  (+58349.6%)
```

### How to read it

* **A:** the `q_proj` input (the RMS-normalised residual stream) has a handful of channels (62, 208, 173) that are
  13× larger than typical. The inputs of `o_proj` (attention output) and `down_proj` (SwiGLU product) are tamer —
  outliers concentrate in the residual stream, which feeds q/k/v and gate/up.
* **B:** on `q_proj`, weight-only INT8 adds 0.8 % output error; per-token INT8 activations triple it; per-tensor
  activations make it 9× worse. **LLM.int8() splits 45 of 896 columns into fp16 and gets back to 0.77 %** — the
  same as weight-only. Static percentile calibration beats static min-max on every layer (it clips the rare
  extremes), but neither approaches dynamic per-token.
* **C:** the whole-model numbers make the point brutally. Per-token dynamic W8A8: +2.1 %. Any per-tensor scheme,
  static or dynamic: +390–490 %. Outlier decomposition: lossless (the −0.3 % differences are noise at this sample
  size; 8-bit weights are effectively exact). 4-bit activations, even per token: destroyed. This is why
  production W8A8 needs either per-token scales plus outlier handling, or **SmoothQuant**, which migrates the
  activation outliers into the weights with a per-channel scale `x/s`, `W·s` (the same algebra AWQ uses, 5.3).

**Part D output on the reference machine** (8192 × 8192 FP16 layer; `--kernels-only`):

```
== D. Weight-only kernels: 8192 x 8192 linear layer (128 MiB in FP16) ==
kernel                             tokens       ms  eff. GB/s (weights)  TFLOP/s
FP16 cuBLAS                             1    0.958                140.0     0.14
bnb NF4 (Linear4bit)                    1    1.082                 31.0     0.12
bnb LLM.int8() (Linear8bitLt)           1    0.810                 82.8     0.17
naive dequant NF4 -> FP16 matmul        1    3.126                 10.7     0.04
FP16 cuBLAS                           512    5.069                 26.5    13.56
bnb NF4 (Linear4bit)                  512    7.090                  4.7     9.69
bnb LLM.int8() (Linear8bitLt)         512    2.962                 22.7    23.20
naive dequant NF4 -> FP16 matmul      512    7.010                  4.8     9.80
```

How to read part D (bitsandbytes 0.50.2 on an Ada laptop GPU; "eff. GB/s" = weight bytes / time):

* **Decode shape (1 token).** FP16 cuBLAS streams its 128 MiB at 140 GB/s — the full measured bandwidth of this
  GPU. In theory NF4 (32 MiB) should take ~0.25 ms; bitsandbytes' 4-bit GEMV takes 1.08 ms (31 GB/s), i.e. **no
  faster than FP16** here. LLM.int8() is 15 % faster than FP16. The *format* allows a 3.8× speed-up; the *kernel*
  decides how much you get. This is the main reason bitsandbytes is considered a memory-saving format, while
  llama.cpp, ExLlama and Marlin-based engines are the speed-oriented 4-bit runtimes (lesson 5.7 measures whole
  models).
* **Naive dequantize-then-matmul** costs 3.1 ms at one token: writing and re-reading a temporary 128 MiB FP16
  matrix on every call triples the traffic. Never do this per token; fused kernels exist to avoid it.
* **Prefill shape (512 tokens).** Now FP16 is compute-bound at 13.6 TFLOP/s. NF4 is 1.4× *slower* (7.1 ms):
  for large inputs bitsandbytes dequantizes the whole matrix and then calls cuBLAS — the same cost as the naive
  path. LLM.int8() is 1.7× *faster* (23 TFLOP/s) because its int8 × int8 matmul runs on INT8 tensor cores and these
  random test inputs contain no outlier columns (> 6); real activations with outliers add the fp16 side-path.
* Lesson learned: **always measure prefill and decode separately**, and do not assume a lower-bit format is faster.

## 6. Performance implications

| Scheme | Weight memory vs FP16 | Decode speed (bandwidth-bound) | Prefill speed (compute-bound) | Accuracy (0.5B, measured) |
|---|---|---|---|---|
| W16A16 | 1× | 1× | 1× (tensor cores) | baseline |
| W8A16 (weight-only INT8) | ~0.5× | up to ~2× | ≈1× or slower (dequant) | ≈ lossless |
| W4A16 (weight-only 4-bit) | ~0.27–0.3× | up to ~3.5× | often slower (dequant) | +14–21 % ppl RTN; less with GPTQ/AWQ/K-quants |
| W8A8 INT8, per-token + outlier handling | ~0.5× | up to ~2× | up to ~2× on INT8 tensor cores | +2 % (per-token), ≈0 % (decomposition) |
| W8A8 per-tensor static, no smoothing | ~0.5× | up to ~2× | up to ~2× | **broken** (+400 %) |
| W8A4 | ~0.5× | — | — | **broken** |

* **RAM/VRAM:** weight-only quantization reduces *weight* memory only. KV cache and activations keep their dtype
  (quantize the KV cache separately, Module 7). Dynamic activation quantization adds tiny temporary buffers.
* **Latency:** the dequantization cost is per weight *per forward pass*, so it is amortised over the tokens in the
  batch only when the kernel is fused and compute-bound tiles reuse dequantized weights; naive "dequantize the
  whole matrix, then cuBLAS" pays full price every call (part D).
* **Throughput servers** (batch 32–256) are compute-bound even in decode, so they prefer W8A8/FP8 (fast tensor-core
  math) or W4A16 with Marlin-class fused kernels. **Single-user local inference** is bandwidth-bound, so it
  prefers the fewest bytes: W4A16-style GGUF/EXL2/EXL3/AWQ.

## 7. Experiments

1. **Threshold sweep.** In part B change the LLM.int8() threshold to 3, 4, 8, 12, 20. Record the number of outlier
   columns and the output error. Expect: lower threshold → more fp16 columns → lower error, slower kernel.
2. **Percentile sweep.** Calibrate static scales with p = 99, 99.9, 99.99, 99.999 and min-max. Plot layer error
   for `down_proj`. You should see a U-shape: too much clipping hurts, too little wastes resolution.
3. **Calibration size.** Re-run part C's static modes with `--calib-tokens 512` and `--calib-tokens 32768`.
   How stable is perplexity? (Min-max gets *worse* with more data — it sees larger extremes.)
4. **Calibration domain.** Replace the calibration slice with Python source code (e.g. concatenate the `.py` files
   of this course). Does static W8A8 perplexity on WikiText change?
5. **SmoothQuant by hand.** For `q_proj` in part B compute `s_k = max|X_k|^α / max|W_k|^(1−α)` with α = 0.5, use
   `X/s` and `W·s`, and redo per-tensor static W8A8. How much of the gap to per-token closes?
6. **Kernel crossover.** In part D try token counts 1, 4, 16, 64, 256. At which batch size does FP16 overtake NF4
   on your GPU?

## 8. Common mistakes

* **Assuming "INT8" means W8A8.** bitsandbytes `load_in_8bit`, GGUF Q8_0 and GPTQ-int8 are *weight* formats; the
  matmul inputs stay 16-bit (or, in ggml, are dynamically re-quantized per block). Only W8A8 recipes use int8
  tensor-core math.
* **Per-tensor static activation scales on LLMs without smoothing.** Measured: +400 % perplexity.
* **Calibrating and evaluating on the same text.** Inflates quality, especially for GPTQ at 3 bits.
* **Too little calibration data for wide layers.** `down_proj` here has 4,864 inputs; a Hessian from 1,000 tokens
  has rank ≤ 1,000 and GPTQ leans entirely on dampening.
* **Benchmarking a weight-only quantized model only at batch 1.** It can be 1.5–2× slower than FP16 for long
  prompts (prefill). Report TTFT and decode separately (Module 13).
* **Believing QLoRA = QAT.** QLoRA trains adapters on a frozen NF4 base; the base weights never adapt to the grid.
* **Forgetting that the first call is slow.** cuBLAS heuristics, bitsandbytes kernel loading and GPU clock ramp-up
  can make the first iterations several times slower: our first, poorly warmed-up run of part D measured the
  FP16 GEMV at 8.4 ms instead of 0.96 ms. The script now warms up every kernel 20× before timing.

## 9. Best practices

* For local single-user inference: weight-only 4–8-bit (GGUF / EXL2 / AWQ / GPTQ); leave activations in 16-bit.
* For W8A8: per-channel weights + **dynamic per-token** activations; add SmoothQuant-style smoothing or outlier
  handling; validate with perplexity/KL *and* a task metric.
* Calibration: 128–512 sequences × 512–2,048 tokens from your target domain, chat-formatted for chat models,
  disjoint from evaluation data; record which data and how many tokens in the model card.
* Prefer vendor QAT checkpoints when they exist for your target format (e.g. a vendor-provided Q4_0 QAT GGUF).
* Always measure prefill and decode separately when comparing quantized kernels.

## 10. Knowledge checks

1. Why can per-token activation scales and per-output-channel weight scales both be applied after an integer
   matmul, while per-input-channel activation scales cannot?
2. A layer's input has 4,096 channels; one channel reaches 60, the others stay below 2. Estimate the INT8
   per-tensor step size and the fraction of ordinary values (|x| < 0.2) that round to zero.
3. What does the straight-through estimator approximate, and what would happen to QAT without it?
4. Name three methods in this module that need calibration data and three that do not.
5. Why does llama.cpp quantize activations to 8 bits inside its matmuls, and why doesn't that hurt the way per-tensor
   W8A8 did in part C?
6. *Implementation:* add a `"static_mse"` mode to `calibrate_scale` that searches `s ∈ {max·r/127 : r = 1.0, 0.95,
   …, 0.3}` to minimise the squared reconstruction error on the calibration activations, and compare it with
   min-max and p99.99 in part B.

<details>
<summary>Answers</summary>

1. `Y_tn = Σ_k (a_t X̃_tk)(b_n W̃_nk)`: `a_t` depends only on the row t and `b_n` only on n — neither depends on the
   summation index k, so both factor out. A per-input-channel scale `c_k` varies with k and stays inside the sum
   (unless it is folded into W first, which is exactly what SmoothQuant/AWQ do).
2. `s = 60/127 ≈ 0.47`. Values with |x| < s/2 ≈ 0.24 round to zero, so *all* ordinary values below 0.2 become 0
   (100 %), and values up to ±2 get only ~9 distinct levels.
3. It approximates `∂round(v)/∂v ≈ 1` inside the clamp range. Without it the gradient through every quantized
   weight is zero (or undefined at steps), so the latent weights never change and QAT degenerates to PTQ.
4. Need calibration: GPTQ, AWQ, llama.cpp imatrix (and IQ-quants that require it), static activation
   quantization, EXL2/EXL3 measurement, SmoothQuant. Data-free: RTN, bitsandbytes (int8/NF4/FP4), HQQ, plain GGUF
   K-quants without imatrix, dynamic activation quantization.
5. To use integer dot-product instructions (dp4a / int8 tensor cores / AVX-VNNI), which are faster than
   dequantizing to fp16. It quantizes **per block of 32 values with its own scale** (Q8_1 / Q8_0 / Q8_K), so an
   outlier only affects its own 32-value block, and 8 bits per block is plenty — the same reason per-group weight
   quantization works.
6. Expected: the MSE search picks a ratio below 1 for heavy-tailed inputs and lands between p99.99 and min-max,
   usually closest to p99.99; report the chosen ratio per layer.
</details>

## References

* Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*, 2022.
  https://arxiv.org/abs/2208.07339
* Xiao et al., *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*, 2022.
  https://arxiv.org/abs/2211.10438
* Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*,
  2017. https://arxiv.org/abs/1712.05877
* Bengio, Léonard & Courville, *Estimating or Propagating Gradients Through Stochastic Neurons* (the STE), 2013.
  https://arxiv.org/abs/1308.3432
* Esser et al., *Learned Step Size Quantization*, 2019. https://arxiv.org/abs/1902.08153
* Liu et al., *LLM-QAT: Data-Free Quantization Aware Training for Large Language Models*, 2023.
  https://arxiv.org/abs/2305.17888
* Nagel et al., *A White Paper on Neural Network Quantization*, 2021. https://arxiv.org/abs/2106.08295
* bitsandbytes documentation. https://huggingface.co/docs/bitsandbytes/main/en/index
* llama.cpp CUDA backend source (`ggml/src/ggml-cuda/mmvq.cu`, `mmq.cuh`). https://github.com/ggml-org/llama.cpp

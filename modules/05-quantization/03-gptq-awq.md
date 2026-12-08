# Lesson 5.3 — GPTQ & AWQ

> **Track notes:** The from-scratch GPTQ/AWQ code runs on CUDA, Apple (`--device mps`; GPTQ's Cholesky falls back
> to CPU on some PyTorch versions) and CPU (part A in ~2 min; part B ~20–40 min). Production tools:
> GPTQModel and llm-compressor need Linux (or Windows with Visual Studio Build Tools for GPTQModel) — see
> section 5.3. **Prerequisites:** Lessons 5.1–5.2; comfort with matrix inverses. **Effort:** 4 hours.

## 1. Learning objectives

1. State the **layer-wise reconstruction objective** that both GPTQ and AWQ optimise, and explain why it is
   better than minimising weight error.
2. Derive the **Optimal Brain Surgeon (OBS)** update that compensates a quantized weight's error with the
   remaining weights, and follow how **GPTQ** turns it into an algorithm that quantizes a 70B model in hours.
3. Explain **AWQ**'s activation-aware per-channel scaling, why it is mathematically lossless before
   quantization, and how the scales are folded into the previous layer.
4. Implement minimal GPTQ and AWQ for a real linear layer of Qwen2.5-0.5B, and show they beat round-to-nearest on
   held-out data — and by how much on whole-model perplexity.
5. Describe what a GPTQ or AWQ checkpoint stores, how inference kernels use it, and the current (December 2026)
   state of the tooling: AutoGPTQ → GPTQModel, AutoAWQ → llm-compressor.

## 2. Conceptual explanation

### 2.1 The objective: reproduce the layer's *outputs*, not its weights

Round-to-nearest (RTN) treats every weight as equally important and every error as independent. Both
assumptions are wrong:

* **Not all weights matter equally.** A weight that multiplies an input channel which is usually ~0 can be wrong
  without consequence; one that multiplies a large, frequent input channel cannot.
* **Errors can cancel.** If input channels 3 and 7 are strongly correlated, rounding weight 3 up and weight 7
  down can leave the *output* almost unchanged.

So both methods minimise, for each linear layer with weights `W` and calibration inputs `X`,

```
        min_Ŵ  ‖ X Wᵀ − X Ŵᵀ ‖²_F     subject to Ŵ being representable in the quantized format
```

— the error that actually reaches the next layer. This needs **calibration data** (lesson 5.2) to supply `X`.

### 2.2 GPTQ in one paragraph

**GPTQ** (Frantar, Ashkboos, Hoefler, Alistarh, 2022) quantizes a layer's weight matrix **one column (input
channel) at a time**, and after each column it **adjusts all not-yet-quantized columns** to compensate for the
rounding error just introduced, using second-order information (the Hessian `H = 2XᵀX` of the objective above).
The idea comes from 1990s pruning work, *Optimal Brain Surgeon*, via *Optimal Brain Quantization* (OBQ, Frantar &
Alistarh 2022), which did this greedily one weight at a time — exact but O(d³) per row and far too slow for LLMs.
GPTQ's contributions are engineering-level insights that make it fast: use the **same column order for every row**
(so one inverse Hessian serves all rows), get all the needed inverse-Hessian rows from **one Cholesky
factorisation**, and process columns in **lazy batches** of 128 for memory-bandwidth efficiency. Result: OPT-175B
in ~4 GPU-hours in the original paper.

### 2.3 AWQ in one paragraph

**AWQ** (Lin et al., 2023, *Activation-aware Weight Quantization*) observes that ~0.1–1 % of weight channels are
**salient** — those whose *input activations* are large — and that keeping just those in FP16 recovers most of
the 4-bit loss. Mixed precision is awkward for kernels, so instead AWQ **scales salient input channels up**
before quantization (`W·diag(s)`) and scales the corresponding activations down (`diag(s)⁻¹ x`). The product is
unchanged in exact arithmetic, but the salient weights now occupy more of the quantization grid, so their
*relative* rounding error shrinks. The per-channel scales are `s = mean|x|^α`, with `α ∈ [0, 1]` grid-searched per
layer to minimise output error. No weight updates, no Hessian inversion — cheaper and less prone to overfitting
the calibration set than GPTQ. The `diag(s)⁻¹` is folded into the preceding RMSNorm weights or linear layer, so
inference costs nothing extra.

### 2.4 How they compare

| | RTN | GPTQ | AWQ |
|---|---|---|---|
| Uses calibration data | no | yes (Hessian `XᵀX`) | yes (mean \|x\| per channel) |
| What it changes | nothing | rounding decisions + error feedback into later columns | per-channel scale before rounding (+ clipping search) |
| Weight error vs RTN | — | **higher** | about the same |
| Output error vs RTN | — | much lower | lower |
| Quantization time, 7B, one GPU | seconds | ~10–30 min | ~10–20 min |
| Overfitting risk | none | moderate (tune damping, use enough data) | low |
| Typical format | any | 4-bit (also 2/3/8), g128, sym or asym | 4-bit g128 asym |
| Inference kernels | — | Marlin, ExLlama, Machete, Triton, … | same kernels (same storage class) |

GPTQ and AWQ are *algorithms for choosing integers*; the stored format (4-bit codes + FP16 scales + zeros per
group of 128) is essentially the same, and GGUF/EXL2 quantizers use related ideas (imatrix ≈ activation-aware
weighting; EXL2 itself is built on GPTQ-style error compensation).

## 3. Internal mechanics

### 3.1 GPTQ step by step

```
 Inputs: W (rows × cols), H = 2XᵀX (cols × cols) from calibration data
 1. dead inputs (H_ii = 0): set H_ii = 1, W[:, i] = 0
 2. (optional "act-order" / desc_act) permute columns by decreasing H_ii (largest activations first)
 3. dampen: H += λ·mean(diag H)·I       (λ = 0.01: numerical stability, rank-deficient H)
 4. U = upper Cholesky factor of H⁻¹    (row i of U holds what step 5 needs for column i)
 5. for i = 0 … cols−1:
        if i starts a new group: compute scale/zero of W[:, i:i+g] (from the CURRENT, already-updated weights)
        q_i   = quantize(W[:, i])                       (round-to-nearest on the group grid)
        err_i = (W[:, i] − q_i) / U[i, i]
        W[:, i+1:] −= err_i ⊗ U[i, i+1:]                (push the error onto the remaining columns)
 6. undo the permutation
```

The *lazy batch* version runs step 5 inside a block of 128 columns, accumulating the updates for columns beyond
the block in a buffer and applying them in one matrix multiply when the block finishes. Same arithmetic, ~10×
fewer memory round-trips. Our [`quantlib.gptq_quantize`](code/quantlib.py) is the unblocked version (30 lines).

**Act-order and groups.** With `desc_act=True`, columns are quantized in importance order, so group membership
follows the permuted order; checkpoints then store a `g_idx` array mapping each input channel to its group, and
kernels must gather scales accordingly (slower on some kernels). "Static groups" variants fix groups in original
order while still quantizing in act-order.

### 3.2 AWQ step by step

```
 For each group of linear layers sharing one input (q,k,v share the attn-norm output; gate,up share the
 ffn-norm output; o_proj takes v's output; down_proj takes the SwiGLU product):
 1. collect calibration inputs X, compute a_k = mean_t |X_tk| per input channel k
 2. for α in {0, 0.05, …, 1}:
        s = a^α, normalised;  Ŵ = Q(W · diag(s)) · diag(s)⁻¹;  loss(α) = ‖XWᵀ − XŴᵀ‖²
 3. keep the best α; fold diag(s)⁻¹ into the previous op:
        RMSNorm:  γ_k ← γ_k / s_k     previous linear (v→o, up→down):  rows of W_prev ← / s_k
 4. weight clipping search: for each output channel, try shrinking the [min,max] range (e.g. ×1.0 … ×0.5)
    and keep the clip that minimises output error
 5. RTN-quantize the scaled (and clipped) weights to 4-bit g128 asymmetric
```

Our [`quantlib.awq_search`](code/quantlib.py) implements steps 1–2 and 5 on one layer and simply divides by `s`
instead of folding (numerically equivalent for evaluation). It omits the clipping search (step 4) and the
multi-layer grouping — so it is a lower bound on what real AWQ achieves.

### 3.3 What a GPTQ/AWQ checkpoint stores

A Hugging Face GPTQ/AWQ checkpoint replaces each quantized `nn.Linear` weight with these tensors (shapes for
`in = 896`, `out = 4864`, 4-bit, g128):

| Tensor | Shape | Dtype | Meaning |
|---|---|---|---|
| `qweight` | (in/8, out) = (112, 4864) | int32 | eight 4-bit codes packed per int32 (AWQ's GEMM layout packs along `out` with an interleaved nibble order instead) |
| `scales` | (in/128, out) = (7, 4864) | fp16 | one scale per group per output channel |
| `qzeros` | (in/128, out/8) = (7, 608) | int32 | packed 4-bit zero points (symmetric GPTQ still stores them, as constant 8) |
| `g_idx` | (in,) | int32 | GPTQ with act-order: group of each input channel |
| `bias` | (out,) | fp16 | unchanged |

`config.json` carries a `quantization_config` such as
`{"quant_method": "gptq", "bits": 4, "group_size": 128, "desc_act": false, "sym": true}` or
`{"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": true, "version": "gemm"}`; llm-compressor
writes `"quant_method": "compressed-tensors"` with a scheme such as `W4A16`. Embeddings, LM head and norms stay
FP16/BF16 — which is why a "4-bit" Qwen2.5-7B GPTQ checkpoint is ~5.2 GiB, not 3.5 (lesson 5.1, section 6).

**At inference** the kernel (Marlin/Machete in vLLM, ExLlama kernels, Triton kernels in Transformers/GPTQModel)
loads `qweight`, `scales`, `qzeros` tiles, computes `w = (q − z)·s` in registers and feeds tensor cores
(lesson 5.2, section 2.5). Marlin achieves near-ideal 4× speedups over FP16 at batch sizes up to ~16–32 on
Ampere+ GPUs by keeping the dequantization hidden behind memory loads.

## 4. Mathematics

### 4.1 The layer-wise objective decomposes by rows

With `X ∈ ℝ^{n×d}` (n calibration tokens, d = in_features) and one weight row `w ∈ ℝ^{d}` producing output
`y = Xw`, the error from replacing `w` by `ŵ` is

```
E(ŵ) = ‖X w − X ŵ‖² = (w − ŵ)ᵀ (XᵀX) (w − ŵ) = ½ δᵀ H δ,   δ = ŵ − w,   H = 2 XᵀX  (d × d)
```

`E` is an exact quadratic (not an approximation — the layer is linear), and every row has the *same* `H`
because they all see the same inputs. Rows are independent problems; GPTQ solves them in parallel.

### 4.2 The OBS update

Suppose we force coordinate `q` to a fixed value (its quantized value), i.e. impose `δ_q = quant(w_q) − w_q`, and
let all other coordinates move freely to minimise `½ δᵀ H δ`. Lagrangian with constraint `e_qᵀ δ = δ_q`:

```
L = ½ δᵀ H δ − μ (e_qᵀ δ − δ_q)      ∂L/∂δ = H δ − μ e_q = 0   ⇒   δ = μ H⁻¹ e_q
constraint: e_qᵀ μ H⁻¹ e_q = δ_q    ⇒   μ = δ_q / [H⁻¹]_qq
```

So the **optimal update of all weights** and the **resulting error** are

```
δ* = (δ_q / [H⁻¹]_qq) · H⁻¹_{:,q}          E* = ½ δ_q² / [H⁻¹]_qq
```

The quantized coordinate moves by exactly `δ_q` (check: `δ*_q = δ_q`), and every other weight shifts by an
amount proportional to its "coupling" `H⁻¹_{jq}`. After fixing `q`, remove it from the problem; the inverse
Hessian of the remaining coordinates is given by one Gaussian-elimination step:

```
H⁻¹_{−q} = H⁻¹ − H⁻¹_{:,q} H⁻¹_{q,:} / [H⁻¹]_qq
```

### 4.3 Why the Cholesky factor gives everything at once

GPTQ quantizes columns in a fixed order 0, 1, …, d−1. At step i it needs row i of the *successively eliminated*
inverse Hessian (the update above applied i times). Those rows are exactly the rows of the upper-triangular
Cholesky factor `U` of `H⁻¹` (`H⁻¹ = Uᵀ U`), up to scaling by `U_ii`: row i of the eliminated matrix equals
`U_ii · U[i, :]`. Substituting into the OBS update gives the loop in section 3.1:

```
err_i = (w_i − q_i) / U_ii            w_{j>i} ← w_j − err_i · U_ij
```

Cost per layer: one d×d Cholesky (O(d³), done once) plus `rows × d²/2` multiply-adds for the updates — versus
OBQ's O(rows × d³). For `down_proj` here (896 × 4,864) that is ~10¹⁰ operations: seconds on a GPU.

### 4.4 Worked example (two weights)

Take a row `w = [0.60, 0.36]`, quantization grid = multiples of 0.25, and correlated inputs with
`H = [[2, 1], [1, 2]]` (so `H⁻¹ = ⅓[[2, −1], [−1, 2]]`). For readability we drop the ½ and use the loss
`δᵀHδ = 2δ₁² + 2δ₁δ₂ + 2δ₂²`.

**RTN:** `ŵ = [0.50, 0.25]`, `δ = [−0.10, −0.11]`, loss `= 2(0.01) + 2(0.011) + 2(0.0121) = 0.0662`.

**GPTQ:** quantize `w₁ → 0.50` (`δ₁ = −0.10`). Update `w₂ ← w₂ + δ₁ · H⁻¹₁₂ / H⁻¹₁₁ = 0.36 + (−0.10)(−⅓)/(⅔)
= 0.36 + 0.05 = 0.41`, which now rounds to `0.50`. Result `ŵ = [0.50, 0.50]`, `δ = [−0.10, +0.14]`, loss
`= 0.02 − 0.028 + 0.0392 = 0.0312`.

GPTQ's **output error is 53 % lower** although its **weight error is larger** (‖δ‖² = 0.0296 vs 0.0221): it
rounded `w₂` the "wrong" way on purpose, because a positive error on `w₂` cancels the negative error on `w₁`
through the positive input correlation. (Enumerating the four nearby grid points confirms 0.0312 is optimal here.)
Exactly this pattern — higher weight error, lower output error — appears on every real layer below.

### 4.5 AWQ: why scaling helps

Quantize `w·s` for one salient channel with `s > 1`, then compute `Q(w·s)·(x/s)`. The rounding error of the
product for that channel is `Δ'·e·x/s`, where `Δ'` is the group's step size *after* scaling and `|e| ≤ ½`. If only
a few channels in the group are scaled, the group max (and so `Δ'`) barely changes (`Δ' ≈ Δ`), so that channel's
output error shrinks by ~`1/s`. Scaling too much raises the group max and every other weight's error — hence the
search over `α` in `s = a^α` (`α = 0`: plain RTN; `α = 1`: scale fully by activation magnitude). The AWQ paper
reports optimal `α` around 0.5 for its models; our layers chose 0.25–0.30 (section 5).

## 5. Practical implementation

### 5.1 The code

* [`quantlib.hessian`](code/quantlib.py) — `H = 2XᵀX/n`.
* [`quantlib.gptq_quantize(w, h, bits, group_size, symmetric, damp, act_order)`](code/quantlib.py) — section 3.1.
* [`quantlib.awq_search(w, x, bits, group_size, grid)`](code/quantlib.py) — section 3.2, steps 1–2, 5.
* [`code/gptq_awq_demo.py`](code/gptq_awq_demo.py) — part A: four real layers, calibrated on 8,192 WikiText-2
  tokens (tokens 150,000+), evaluated on 2,048 *held-out* tokens; part B (`--full-model`): all 168 linear layers
  quantized **sequentially block by block** (block i is calibrated on the outputs of the already-quantized
  blocks 0…i−1, as real GPTQ does), then WikiText-2 perplexity.

```bash
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/05-quantization/code/gptq_awq_demo.py --full-model
```

### 5.2 Output on the reference machine

Part A (relative layer-output error on held-out tokens; the `alpha` in the AWQ label is the first layer's choice,
each layer searches its own):

```
-- int4, asymmetric, group 128 --
method                     L2.self_attn.q_proj    L12.self_attn.v_proj       L12.mlp.gate_proj       L12.mlp.down_proj
RTN                                     0.0873                  0.1140                  0.0704                  0.1067
GPTQ                                    0.0624                  0.0719                  0.0485                  0.0912
GPTQ act-order                          0.0594                  0.0669                  0.0452                  0.0933
AWQ (alpha=0.30)                        0.0766                  0.0888                  0.0630                  0.1057
AWQ + GPTQ                              0.0609                  0.0692                  0.0489                  0.0926
weight err RTN/GPTQ             0.112/0.155          0.111/0.151          0.109/0.136          0.110/0.159
seconds (all methods)                      2.0                     1.3                     3.5                    23.1

-- int3, asymmetric, group 128 --
method                     L2.self_attn.q_proj    L12.self_attn.v_proj       L12.mlp.gate_proj       L12.mlp.down_proj
RTN                                     0.1852                  0.2229                  0.1521                  0.2290
GPTQ                                    0.1346                  0.1551                  0.1045                  0.1992
GPTQ act-order                          0.1256                  0.1418                  0.0975                  0.2024
AWQ (alpha=0.25)                        0.1624                  0.1927                  0.1343                  0.2260
AWQ + GPTQ                              0.1299                  0.1470                  0.1053                  0.2010
weight err RTN/GPTQ             0.241/0.334          0.238/0.323          0.232/0.292          0.236/0.346
```

Part B (whole model):

```
== B. Whole model, sequential block-wise quantization, ppl on WikiText-2 first 4096 tokens ==
BF16             ppl=  16.347
int4 g128 RTN    ppl=  19.727  (+20.7%)   quantization time 0s
int4 g128 AWQ    ppl=  18.881  (+15.5%)   quantization time 79s
int4 g128 GPTQ   ppl=  18.474  (+13.0%)   quantization time 344s
int3 g128 RTN    ppl=  61.897  (+278.6%)   quantization time 0s
int3 g128 AWQ    ppl=  36.273  (+121.9%)   quantization time 77s
int3 g128 GPTQ   ppl=  31.717  (+94.0%)   quantization time 326s
```

### How to read it

* **GPTQ beats RTN on every layer**, by 28–37 % at 4-bit on the attention and gate projections and 15 % on
  `down_proj`, measured on tokens it never saw. At 3-bit the gains are similar in relative terms.
* **GPTQ's weight error is 25–45 % *higher* than RTN's** (0.155 vs 0.112 on `q_proj`) — section 4.4 in action. If
  you only measured weight MSE you would conclude GPTQ is worse.
* **Act-order** helps the attention and gate layers by a further 5–7 %, but not `down_proj`.
* **Our minimal AWQ** improves on RTN by 1–22 % — less than GPTQ, as expected for a version without clipping
  search, folding into norms, or multi-layer grouping. **AWQ + GPTQ** (scale first, then error-compensate) is
  close to the best GPTQ variant: the two ideas compose, which is what llm-compressor and GPTQModel recipes do.
* **`down_proj` is the hardest layer** (smallest gains): its 4,864 inputs are the SwiGLU product, whose
  distribution is heavy-tailed and less correlated, so there is less redundancy to exploit. This is the layer
  GGUF's Q4_K_M promotes to Q6_K (lesson 5.5).
* **Cost:** GPTQ on `down_proj` (4,864 columns) takes ~7 s per run with our unblocked loop; real implementations
  use lazy batches and fp16 and take < 1 s.

* **Whole model (part B):** at 4-bit g128, GPTQ cuts RTN's perplexity penalty from +20.7 % to +13.0 % (37 % of
  the damage removed) and our minimal AWQ to +15.5 %. At 3-bit the effect is dramatic: RTN's +279 % becomes +94 %
  with GPTQ — still a badly damaged model, but no longer a broken one. Calibration used only 4,096 tokens (16 ×
  256); the papers use 128 × 2,048 = 262 k tokens, and real AWQ adds clipping and folding, so treat these as
  lower bounds on what the production tools achieve. Even so, **4-bit on a 0.5B model costs double-digit
  perplexity** with any of these methods — the small-model effect lesson 5.6 discusses. (Quantization time: our
  unblocked fp64 GPTQ loop took ~5.5 min for 168 layers on the laptop GPU; the fp32 sweep now in `quantlib` is
  several times faster.)

### 5.3 Production tools (status verified December 2026)

| Tool | Status | Notes |
|---|---|---|
| **AutoGPTQ** | **Archived 11 April 2025**; README: "AutoGPTQ is unmaintained — we suggest using GPTQModel". Last release 0.7.1 | Do not use for new work |
| **GPTQModel** (ModelCloud) | Active, v7.14.0. Supports GPTQ, AWQ and many newer methods (QQQ, GPTAQ, FP8, EXL3 export, …); lists Windows 11 as a platform | Successor to AutoGPTQ; integrated with Transformers/Optimum, vLLM, SGLang |
| **AutoAWQ** | **Archived 11 May 2025**; README: "officially deprecated… adopted by the vLLM Project" (llm-compressor). Last release 0.2.9 | Old AWQ checkpoints still load in Transformers/vLLM |
| **llm-compressor** (vLLM project) | Active, v0.15.0. GPTQ, AWQ, SmoothQuant, AutoRound, SpinQuant/QuIP rotations; W4A16, W8A16, W8A8 INT8/FP8, NVFP4/MXFP4 | Saves `compressed-tensors` format for vLLM |

**What happened on the reference machine** (Windows 11, venv with torch 2.8.0 / transformers 5.25.1):

* `pip install gptqmodel` (7.14.0) → **fails**: no Windows wheel; building the `pypcre` dependency needs Visual
  Studio Build Tools (`RuntimeError: vswhere cannot find a valid VS installation`).
* `pip install --dry-run llmcompressor` (0.15.0) → would **replace torch 2.8.0 with 2.14.1 and transformers
  5.25.1 with 5.21.0**, breaking the course venv. Not installed.

So the full-model runs here use our from-scratch implementation. To run the production tools, use a separate
environment:

🔒 **Requires:** Linux or WSL2 with CUDA (or Windows + Visual Studio 2022 Build Tools for GPTQModel), a dedicated
venv, ~2× the model size in RAM. Commands from each project's README as of December 2026 (**unverified here**):

```bash
python -m venv ~/venv-quant && source ~/venv-quant/bin/activate
pip install gptqmodel                 # GPTQModel 7.x
pip install llmcompressor             # llm-compressor 0.15 (pulls its own torch/transformers pins)
```

```python
# GPTQModel 7.14 README pattern (it now takes GPTQConfig + CalibrationConfig)
from gptqmodel import CalibrationConfig, GPTQConfig, GPTQModel
calibration = [line for line in open("calib_wikitext.txt", encoding="utf-8").read().split("\n\n") if line][:256]
model = GPTQModel.load("Qwen/Qwen2.5-0.5B-Instruct", GPTQConfig(bits=4, group_size=128))
model.quantize(CalibrationConfig(dataset=calibration, batch_size=1))
model.save("Qwen2.5-0.5B-Instruct-GPTQ-4bit")
```

```python
# llm-compressor: AWQ (or GPTQModifier) to W4A16, output in compressed-tensors format for vLLM
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier
model_id = "Qwen/Qwen2.5-0.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto")
tok = AutoTokenizer.from_pretrained(model_id)
recipe = [AWQModifier(ignore=["lm_head"], scheme="W4A16_ASYM", targets=["Linear"])]
oneshot(model=model, dataset="open_platypus", recipe=recipe, max_seq_length=512, num_calibration_samples=128)
model.save_pretrained("Qwen2.5-0.5B-Instruct-AWQ-W4A16", save_compressed=True)
tok.save_pretrained("Qwen2.5-0.5B-Instruct-AWQ-W4A16")
```

Check the class names and arguments against the version you install (`help(AWQModifier)`); both libraries change
their APIs between minor versions. Loading the results: Transformers loads GPTQ (via GPTQModel/Optimum) and
compressed-tensors checkpoints with `AutoModelForCausalLM.from_pretrained(path)`; vLLM serves both with
`vllm serve path`.

## 6. Performance implications

* **Memory:** identical to RTN at the same bits/group (4.156 bits/weight for 4-bit g128 asym + 16-bit
  embeddings). GPTQ/AWQ are free at inference — the improvement is in *which* integers are stored.
* **Speed:** identical kernels to any other W4A16 g128 format. `desc_act=True` with `g_idx` can be slower on
  kernels that must gather scales per input channel; "static groups" avoid that.
* **Accuracy (our 0.5B):** see part B — GPTQ recovers a large share of RTN's 4-bit perplexity loss and makes 3-bit
  usable-ish; published results on 7B–70B models show 4-bit GPTQ/AWQ within ~1–3 % perplexity of FP16 and within
  noise on many tasks (the larger the model, the smaller the gap; lesson 5.6).
* **Quantization cost:** GPTQ on a 7B model ≈ 10–30 min on a 24 GB GPU (layer-by-layer, so VRAM ≈ one block +
  calibration activations); 70B ≈ a few hours. AWQ is similar or faster.

## 7. Experiments

1. **Damping.** Run `gptq_quantize` on `down_proj` with `damp ∈ {0.0001, 0.001, 0.01, 0.1, 1.0}`. Too little
   → numerical blow-ups when `H` is ill-conditioned; too much → GPTQ degenerates towards RTN (H ≈ λI means "no
   correlations"). Plot held-out error vs damping.
2. **Calibration size and overfitting.** Calibrate on 256, 1,024, 8,192 and 32,768 tokens; compare the error on
   the *calibration* tokens with the held-out error. With 256 tokens for 4,864 inputs, GPTQ fits calibration
   noise.
3. **Calibration domain.** Calibrate on Python code instead of WikiText; evaluate on WikiText and on code.
4. **AWQ α landscape.** Print `errs` returned by `awq_search` for each layer and plot error vs α. Is the optimum
   sharp or flat?
5. **Group size.** Repeat part A with group size 32 and 64 (and per-channel: `group_size=None` in `gptq_quantize`).
   GPTQ's advantage over RTN is largest for per-channel quantization — why? (Hint: coarser grids leave more room
   for error compensation to matter.)
6. **Symmetric vs asymmetric GPTQ.** `symmetric=True` stores no real zero points; measure the cost.

## 8. Common mistakes

* **Evaluating GPTQ on the calibration set.** Always use held-out text (we report held-out error in part A).
* **Calibrating layers in parallel from the FP16 model.** Real GPTQ quantizes block by block so later blocks
  adapt to the errors of earlier ones (our part B does this). Parallel calibration is faster but slightly worse.
* **Using AutoGPTQ/AutoAWQ in new projects.** Both are archived and pinned to old Torch/Transformers versions.
* **Assuming a GPTQ "4-bit" model of an 8B LLM is 4 GiB.** Embeddings + LM head stay 16-bit: ~5.3 GiB.
* **Mismatched `desc_act`/`g_idx` and kernels.** Some fast kernels require `desc_act=False` (or static groups);
  loading an act-order checkpoint may silently fall back to a slower kernel.
* **Installing a quantization toolkit into your main environment.** llm-compressor 0.15 would have replaced torch
  and transformers in the course venv. Use a separate venv/container.

## 9. Best practices

* Calibrate with 128–512 sequences of 512–2,048 tokens from your target domain (chat-formatted for chat models);
  record dataset, sample count and seed.
* Prefer 4-bit **g128** (or g32/g64 for small models) asymmetric; turn on act-order when your kernel supports it.
* Use maintained tools: **GPTQModel** for GPTQ checkpoints, **llm-compressor** for vLLM deployment
  (compressed-tensors, AWQ/GPTQ/W8A8/FP8). Pin versions in the model card.
* Validate with KL divergence vs the FP16 model and a task benchmark, not only perplexity (lesson 5.7, Module 12).
* For llama.cpp, the analogue of AWQ/GPTQ calibration is the **importance matrix** (lesson 5.5).

## 10. Knowledge checks

1. Write the GPTQ objective for one weight row and show why all rows share the same Hessian.
2. In the OBS update `δ* = δ_q H⁻¹_{:,q} / [H⁻¹]_qq`, what happens to the other weights if input channel q is
   uncorrelated with all others (H diagonal)? What does GPTQ reduce to?
3. Why does GPTQ have *higher* weight MSE than RTN but lower output error?
4. Why is AWQ's scaling lossless before quantization, and where does the inverse scale go at inference?
5. A GPTQ checkpoint has `desc_act: true`. What extra tensor does it carry and why can it be slower?
6. *Implementation:* add the lazy-batch blocking (block size 128) to `gptq_quantize` and verify it gives the same
   result as the unblocked version to within 1e-5 while running faster on `down_proj`.

<details>
<summary>Answers</summary>

1. `E(ŵ) = (w − ŵ)ᵀ XᵀX (w − ŵ)` for row output `y = Xw`. The matrix `XᵀX` depends only on the inputs `X`, which
   are the same for every output row of the layer, so `H = 2XᵀX` is shared.
2. If `H` is diagonal, `H⁻¹` is diagonal and `H⁻¹_{j,q} = 0` for j ≠ q: no other weight moves. GPTQ reduces to RTN
   (error compensation needs correlated inputs). This is also why heavy damping pushes GPTQ towards RTN.
3. It deliberately rounds later weights away from their nearest grid point so their errors cancel earlier errors
   through correlated inputs (worked example 4.4). Weight error goes up; the error in `Xŵ` goes down.
4. `(W·diag(s)) (diag(s)⁻¹ x) = W x` exactly. The `diag(s)⁻¹` is multiplied into the preceding RMSNorm's weight
   vector (for q/k/v and gate/up) or the previous linear layer's output rows (for o_proj ← v_proj and down_proj ←
   up_proj), so no extra operation runs at inference.
5. `g_idx` (input channel → group index), because columns were quantized in a permuted order. Kernels must gather
   the right scale/zero for each input channel instead of reading contiguous groups, which breaks coalesced
   memory access in some kernels.
6. Keep `W1 = W[:, i1:i2]`, `Err1` per block; inside the block do the same loop on `W1` with `Hinv[i1:i2, i1:i2]`;
   after the block do `W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]`. Note group parameters must then be computed from the
   partially updated block (`W1`) — computing them from the stale `W`, as some reference code does, gives slightly
   different results.
</details>

## References

* Frantar, Ashkboos, Hoefler, Alistarh, *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained
  Transformers*, 2022. https://arxiv.org/abs/2210.17323
* Frantar & Alistarh, *Optimal Brain Compression* (OBQ), 2022. https://arxiv.org/abs/2208.11580
* Hassibi & Stork, *Second order derivatives for network pruning: Optimal Brain Surgeon*, NeurIPS 1992.
* Lin et al., *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*, 2023.
  https://arxiv.org/abs/2306.00978
* Xiao et al., *SmoothQuant*, 2022 (the per-channel scaling algebra). https://arxiv.org/abs/2211.10438
* Frantar et al., *Marlin: Mixed-precision auto-regressive parallel inference on LLMs*, 2024.
  https://arxiv.org/abs/2408.11743
* GPTQModel: https://github.com/ModelCloud/GPTQModel · AutoGPTQ (archived): https://github.com/AutoGPTQ/AutoGPTQ
* llm-compressor: https://github.com/vllm-project/llm-compressor · AutoAWQ (archived):
  https://github.com/casper-hansen/AutoAWQ
* Hugging Face Transformers docs: GPTQ https://huggingface.co/docs/transformers/main/en/quantization/gptq ,
  AWQ https://huggingface.co/docs/transformers/main/en/quantization/awq

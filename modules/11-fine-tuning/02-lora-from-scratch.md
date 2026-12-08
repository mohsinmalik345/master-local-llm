# Lesson 11.2 — LoRA from scratch

> **Track notes:** Everything in this lesson runs on CPU in a few seconds on every track (NVIDIA Linux / Windows /
> WSL2 / Apple / CPU): the verification uses a *randomly initialised tiny Qwen2* model, so nothing is downloaded.
> **Prerequisites:** 11.1, M02 (the transformer block and its linear projections). **Effort:** 3 h.

## 1. Learning objectives

1. State the LoRA update `W' = W + (α/r)·B·A` and define every symbol, including the shapes of `A` and `B`.
2. Explain *why* a low-rank update is enough for fine-tuning, and what "rank" means for a matrix.
3. Explain the initialisation (A random, B zero) and why it makes step 0 identical to the base model.
4. Explain the `α/r` scaling and the rsLoRA variant `α/√r`, and what happens to the effective learning rate when
   you change `r`.
5. Choose target modules (q/k/v/o/gate/up/down) and count the trainable parameters exactly.
6. Implement `LoRALinear` in PyTorch, apply it to a Qwen2-architecture model, and verify forward pass, gradients and
   merge against the `peft` library to the last bit.
7. Place LoRA among the other parameter-efficient methods: adapters, prefix/prompt tuning, IA³, DoRA.

## 2. Conceptual explanation

### 2.1 The idea in one paragraph

Fine-tuning changes a weight matrix `W` (shape `out × in`) into `W + ΔW`. Full fine-tuning learns every entry of
`ΔW`. **LoRA** (Low-Rank Adaptation, Hu et al., 2021) bets that the *change* needed to adapt a pretrained model to a
task has low "intrinsic dimension", and parameterises it as the product of two thin matrices:
`ΔW = B·A` with `B` of shape `out × r` and `A` of shape `r × in`, where the **rank** `r` is tiny (4–64) compared
with `in` and `out` (896–18,944 here). The pretrained `W` is **frozen**; only `A` and `B` are trained.

### 2.2 What "rank" means

The *rank* of a matrix is the number of linearly independent directions it can produce. Any product `B·A` with an
inner dimension of `r` has rank ≤ `r`: whatever input `x` you feed it, `B·(A·x)` first squeezes `x` into an
`r`-dimensional space (`A·x`) and then expands it back (`B·…`). A rank-16 update to a 896 × 896 matrix can only change
the layer's behaviour along 16 input directions and 16 output directions — but it can choose *which* 16.

Why is that enough? Aghajanyan et al. (2020) showed that fine-tuning objectives of pretrained models can be
optimised well inside random low-dimensional subspaces (a few hundred to a few thousand dimensions for whole models),
and the LoRA paper found that the learned `ΔW` of GPT-3 had a very low effective rank. Pretraining already built the
features; fine-tuning mostly re-weights and routes them. This is an empirical finding, not a theorem: for tasks that
need genuinely new knowledge or skills (new languages, heavy code/maths), low rank can be limiting (Biderman et al.,
2024).

### 2.3 Why it saves so much

Parameters per adapted layer go from `in·out` to `r·(in + out)`. For Qwen2.5-0.5B's `gate_proj` (896 → 4864) at
`r = 16`: full = 4,358,144, LoRA = 16 × 5,760 = 92,160 — **47× fewer**. Since gradients and optimizer states exist
only for trainable parameters, all of the 16-bytes-per-parameter training overhead from Lesson 11.1 applies only to
this small set. The frozen base can even be quantized (QLoRA, Lesson 11.3), because frozen weights never need
gradients or updates.

### 2.4 The family of parameter-efficient methods

| Method | What it adds | Inference cost after training | Notes |
|---|---|---|---|
| **Adapters** (Houlsby et al., 2019) | small bottleneck MLPs inserted after attention/MLP | extra layers: small latency cost, cannot be merged | the original PEFT method |
| **Prefix tuning** (Li & Liang, 2021) | trainable key/value vectors prepended in every layer | uses KV-cache slots | weaker than LoRA for most LLM SFT |
| **Prompt tuning** (Lester et al., 2021) | trainable "soft prompt" embeddings at the input | a few extra tokens | works best on very large models |
| **IA³** (Liu et al., 2022) | learned per-channel scaling vectors on K, V and FFN | mergeable; tiny (~0.01 % params) | |
| **LoRA** (Hu et al., 2021) | low-rank `B·A` beside chosen linear layers | **zero after merging** | the default |
| **rsLoRA** (Kalajdzievski, 2023) | LoRA with `α/√r` scaling | same as LoRA | stabilises high ranks |
| **DoRA** (Liu et al., 2024) | splits W into magnitude and direction; LoRA on direction | mergeable | often a little better than LoRA, slower training |
| **QLoRA** (Dettmers et al., 2023) | LoRA on a frozen 4-bit (NF4) base | see Lesson 11.3 | memory saver for training |

LoRA's decisive advantage is the last column: after training, `B·A` can be **added into `W`**, giving a model with
exactly the original architecture and *no extra inference latency*. Unmerged, it can also be hot-swapped: one base in
memory, many small adapters (one per customer or task) selected per request — llama.cpp's `--lora` and vLLM's
multi-LoRA serving do this.

## 3. Internal mechanics

### 3.1 The forward pass

```
             x  (…, in)
             │
     ┌───────┴────────────────────┐
     │                            │
  W (frozen, out×in)          dropout(x)
     │                            │
     │                        A (r×in)      ← trainable, Kaiming-uniform init
     │                            │  (…, r)
     │                        B (out×r)     ← trainable, ZERO init
     │                            │  (…, out)
     │                         × α/r
     └──────────── + ─────────────┘
                   │
                 y (…, out)  =  W x  +  (α/r)·B·A·x
```

Two implementation details matter:

1. **Never materialise `B·A`** during training. Computing `x·Aᵀ` (cost `in·r` per token) then `·Bᵀ` (cost `r·out`)
   is far cheaper than forming the `out × in` product. The LoRA branch adds `r·(in+out)/(in·out)` of the layer's
   FLOPs: ~3.6 % for `q_proj` at `r = 16`.
2. **The base path is unchanged.** It can be bf16, int8 or NF4; the LoRA branch runs in its own dtype (peft keeps
   adapters in fp32 by default when the base is 16-bit, and casts inputs accordingly).

### 3.2 Initialisation

- `A` ← Kaiming-uniform (the same init `nn.Linear` uses, `a = √5`): small random values, so different rank
  components start pointing in different directions.
- `B` ← 0.

Hence `B·A = 0` at step 0, and **the adapted model is exactly the base model** before training — the run starts
from the pretrained behaviour rather than from a random perturbation of it. Gradients still flow: `∂L/∂B` depends on
`A·x` (non-zero), so `B` moves on the first step; `∂L/∂A` depends on `B` and is zero at step 0, then grows.
(Initialising both to zero would leave both gradients zero forever.)

### 3.3 Scaling: α/r and rsLoRA

The update is multiplied by `scaling = α/r`. The point is to make the *learning-rate tuning* roughly independent of
`r`: if you double `r` and keep `α` fixed, the scaling halves, which counteracts the larger number of summed rank
components. In practice people set `α = 2r` (scaling 2) or `α = r` (scaling 1) and tune the learning rate.

Kalajdzievski (2023) argued that `α/r` over-shrinks updates at large `r`, so high-rank adapters learn no better than
low-rank ones, and proposed **rsLoRA**: `scaling = α/√r` (`LoraConfig(use_rslora=True)` in peft; our class has
`rslora=True`).

### 3.4 Which modules to target

In a Qwen2/Llama-style block there are seven linear layers (Module 2):

| Module | Shape (in → out), Qwen2.5-0.5B | Role |
|---|---|---|
| `q_proj` | 896 → 896 (14 heads × 64) | queries |
| `k_proj` | 896 → 128 (2 KV heads × 64, GQA) | keys |
| `v_proj` | 896 → 128 | values |
| `o_proj` | 896 → 896 | attention output |
| `gate_proj` | 896 → 4864 | SwiGLU gate |
| `up_proj` | 896 → 4864 | SwiGLU up |
| `down_proj` | 4864 → 896 | SwiGLU down |

The original LoRA paper adapted only `q` and `v`. The QLoRA paper found that adapting **all linear layers** was
needed to match full fine-tuning quality, and that has become the default (peft accepts
`target_modules="all-linear"`). The embedding matrix and LM head are usually left alone; adding new tokens is the
exception (then the embedding rows must be trained, via `modules_to_save` or `trainable_token_indices` in peft).

## 4. Mathematics

### 4.1 Definitions

| Symbol | Meaning |
|---|---|
| `W ∈ ℝ^{out×in}` | frozen pretrained weight |
| `A ∈ ℝ^{r×in}`, `B ∈ ℝ^{out×r}` | trainable low-rank factors |
| `r` | rank (inner dimension) |
| `α` | scaling hyperparameter (`lora_alpha`) |
| `s = α/r` | scaling factor (`α/√r` for rsLoRA) |
| `x ∈ ℝ^{in}` | input activation for one token |

Forward: `y = W x + s · B (A x)`. Merged weight: `W' = W + s · B A`, so `W' x = y` exactly (up to floating-point
rounding of the addition).

Gradients (for one token, with upstream gradient `g = ∂L/∂y ∈ ℝ^{out}`):

```
∂L/∂B = s · g (A x)ᵀ            (out × r)
∂L/∂A = s · (Bᵀ g) xᵀ           (r × in)       — zero while B = 0
∂L/∂x = Wᵀ g + s · Aᵀ Bᵀ g      (the input still gets a gradient through the frozen W)
```

### 4.2 Parameter count

Per adapted linear layer: `r·(in + out)`. For Qwen2.5-0.5B (`h = 896`, `I = 4864`, 14 query heads and 2 KV heads of
dimension 64, 24 layers) at `r = 16`:

```
q: 16·(896+896)  = 28,672        k: 16·(896+128) = 16,384        v: 16,384      o: 28,672
gate: 16·(896+4864) = 92,160     up: 92,160                      down: 92,160
per layer = 366,592      × 24 layers = 8,798,208 trainable parameters
```

That is **1.78 %** of the 494,032,768 base parameters, and the adapter file at bf16 is `8.8e6 × 2 B = 16.8 MiB`
(33.6 MiB when saved in fp32, as peft does by default when the adapter was trained in fp32 — measured in Lesson 11.4).

### 4.3 Worked example: compute and memory overhead

For one token through `gate_proj` (896 → 4864), base matmul FLOPs = `2 × 896 × 4864 = 8.72 MFLOP`. LoRA branch at
`r = 16`: `2 × 896 × 16 + 2 × 16 × 4864 = 0.18 MFLOP` (2.1 %). Across all seven projections the branch adds ~2–4 %
FLOPs, but it adds **~28 extra small kernel launches per layer** (two matmuls, a scale and an add per adapted
projection, × 7 projections), which is why unmerged LoRA is measurably slower at batch 1 than the merged model, especially on small
models where launch overhead dominates (Module 8).

## 5. Practical implementation

[`code/lora_from_scratch.py`](code/lora_from_scratch.py) implements the module and verifies it. The core class:

```python
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.0, rslora=False):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)                       # W (and bias) frozen
        self.scaling = alpha / math.sqrt(r) if rslora else alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))   # zero => starts as the base model
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))          # same init as peft
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False

    def forward(self, x):
        y = self.base(x)
        if self.merged:
            return y
        return y + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling

    @torch.no_grad()
    def merge(self):
        self.base.weight += (self.lora_B @ self.lora_A * self.scaling).to(self.base.weight.dtype)
        self.merged = True
```

`apply_lora(model, targets, r, alpha)` freezes every parameter and swaps each `nn.Linear` whose attribute name is in
`targets` for a `LoRALinear`. The verification builds a 2-layer, 64-wide `Qwen2ForCausalLM` from a config (random
weights, the real architecture: GQA, SwiGLU, RMSNorm, RoPE), wraps one copy with our code and another with
`peft.get_peft_model`, sets peft's `B` to random values (to simulate a trained adapter), copies peft's `A`/`B` into
ours, and compares.

Command (CPU, a few seconds, no lock needed):

```bash
python modules/11-fine-tuning/code/lora_from_scratch.py
```

Output on the reference machine (peft 0.22.0, transformers 5.25.1, torch 2.8.0):

```
step-0 max|ours - base|            = 0.000e+00
trained max|ours - peft| logits     = 0.000e+00
loss ours=6.937356 peft=6.937356
max |grad_B ours - grad_B peft|     = 0.000e+00
frozen params with a gradient       = 0 (should be 0)
merge: max|after - before|          = 2.980e-07
merge: max|ours merged - peft merged| = 0.000e+00
tiny model: trainable=18,688 formula=18,688 total=175,424

Qwen2.5-0.5B-Instruct (analytic, total params 494,032,768):
targets                  r   LoRA params  % of model  bf16 adapter MiB
q,v                      8       540,672      0.109%              1.03
q,v                     16     1,081,344      0.219%              2.06
q,v                     64     4,325,376      0.876%              8.25
q,k,v,o                  8     1,081,344      0.219%              2.06
q,k,v,o                 16     2,162,688      0.438%              4.12
q,k,v,o                 64     8,650,752      1.751%             16.50
all-linear (7)           8     4,399,104      0.890%              8.39
all-linear (7)          16     8,798,208      1.781%             16.78
all-linear (7)          64    35,192,832      7.124%             67.12
```

How to read it:

- **Step 0 difference is exactly 0**: zero-initialised `B` makes the wrapped model identical to the base.
- **Logits, loss and gradients match peft bit-for-bit (0.000e+00)**: our maths and peft's are the same operations in
  the same order (`x @ Aᵀ @ Bᵀ × scaling`), so even the rounding agrees.
- **Merge changes outputs by 3 × 10⁻⁷** (fp32): `W x + s·B A x` and `(W + s·B A) x` are mathematically equal but
  round differently. In bf16 the same merge produces differences around 10⁻²–10⁻³ in logits — usually harmless, but it
  is why "merged" and "unmerged" models are not bit-identical (measured in Lesson 11.4).
- **Our parameter formula matches the real count** (18,688 on the tiny model), and the table for the real 0.5B model
  matches what `sft.py` reports when it loads the real model: `trainable=8,798,208`.

## 6. Performance implications

| Quantity | Full FT (0.5B) | LoRA r=16 all-linear | Ratio |
|---|---|---|---|
| Trainable parameters | 494 M | 8.8 M | 56× fewer |
| Grad + AdamW state (fp32) | 494M × 12 B = 5.5 GiB | 8.8M × 12 B = 0.10 GiB | 56× |
| Checkpoint size on disk | 0.99 GB (bf16) | 33.6 MiB (fp32 adapter) | ~30× |
| Extra inference latency | none | unmerged: extra small kernels; merged: none | — |
| Quality on narrow SFT | reference | typically within noise | task-dependent |

Effects of `r`:

- Memory and adapter size grow **linearly** in `r`; at `r = 64` all-linear the adapter is 7 % of a 0.5B model's
  parameter count, much less of a 7B model's (≈ 2 %).
- Quality usually **saturates** quickly for narrow tasks (`r = 8–16` is plenty for format/style); higher ranks help
  for broader domain adaptation and benefit from rsLoRA scaling.
- With `α/r` scaling, raising `r` without raising `α` lowers the effective step size: compare runs at equal `α/r`.

## 7. Experiments

1. **rsLoRA.** Change `scaling` with `rslora=True` and check, using the formula, that at `r = 64, α = 16` the scaling
   is `2.0` instead of `0.25`. Predict what that does to the effective learning rate (8× larger).
2. **Why B = 0?** Initialise `B` with `normal_(0, 0.02)` instead and re-run the step-0 check. The model no longer
   starts at the base model; measure `max|ours - base|`.
3. **Both zero.** Initialise `A` to zero as well, do one `backward()`, and print `A.grad` and `B.grad` norms. Explain
   the result with the gradient formulas in §4.1.
4. **bf16 merge error.** Convert the tiny model to `bfloat16` (`base.to(torch.bfloat16)`) before wrapping and repeat
   the merge check. Record the new `max|after - before|`.
5. **Target sweep.** Use `apply_lora(..., targets=["q_proj","v_proj"])` and confirm the trainable count matches the
   `q,v` row of the formula.

## 8. Common mistakes

- **Forgetting to freeze the base.** If `requires_grad` stays on for `W`, you are doing full fine-tuning with extra
  steps (and full fine-tuning memory). Always print the trainable-parameter count.
- **Materialising `B @ A` in the forward pass** — correct but slow and memory-hungry for large layers.
- **Comparing runs with different `r` at the same `α`** and concluding "higher rank is worse" — the scaling changed.
- **Targeting by fragile names.** `target_modules=["proj"]` matches by suffix in peft and may catch unexpected
  layers; print `model.print_trainable_parameters()` and the wrapped module names.
- **Training an adapter with dropout and evaluating in train mode.** Call `model.eval()` before evaluation.
- **Saving the whole model when you meant to save the adapter** (`PeftModel.save_pretrained` saves only the adapter;
  `merge_and_unload().save_pretrained` saves the full merged model).

## 9. Best practices

- Default: all-linear targets, `r = 16`, `α = 32` (scaling 2), dropout 0.05, LR 1e-4 – 2e-4 with warmup.
- Keep adapters in fp32 (peft's default with a 16-bit base) and compute in bf16 via autocast.
- Verify any custom PEFT code against peft on a tiny random model before using it on a real one — exactly as this
  lesson does. It takes seconds and catches transposition and scaling bugs.
- Record `r`, `α`, targets, dropout and rsLoRA/DoRA flags with every result; they change the effective learning rate.

## 10. Knowledge checks

1. Shapes: for `down_proj` (4864 → 896) with `r = 8`, what are the shapes of `A` and `B`, and how many parameters?
2. Why is `B` initialised to zero and not `A`?
3. At `r = 32, α = 64`, what is the scaling? With rsLoRA?
4. Why can a merged LoRA model have zero inference overhead, while classic adapters cannot?
5. A colleague reports their LoRA run "trains 494M parameters". What did they forget?
6. **Implementation:** add a `unmerge()` method to `LoRALinear` that subtracts the delta again, and test that
   `merge(); unmerge()` returns the original weights within 1e-6 (fp32).

<details>
<summary>Answers</summary>

1. `A`: 8 × 4864, `B`: 896 × 8; parameters = 8 × (4864 + 896) = 46,080.
2. With `B = 0` the product is zero (model starts identical to the base) *and* `B` still receives a gradient because
   `A x ≠ 0`. If `A = 0` and `B` random, `B A = 0` too, but then `∂L/∂B = s·g(Ax)ᵀ = 0` at step 0 while `A` gets a
   gradient — it works, but the convention (and peft) is `B = 0`. If both are zero, both gradients are zero forever.
3. `α/r = 2`; rsLoRA `α/√r = 64/5.657 ≈ 11.3`.
4. Because `W + s·B A` has the same shape as `W`: the merged model *is* a normal model. Classic adapters add new
   non-linear layers (bottleneck MLPs with an activation) that cannot be folded into existing weights.
5. To freeze the base weights (or they passed the base model, not the peft model, to the optimizer).
6. `def unmerge(self): self.base.weight -= self.delta_weight().to(self.base.weight.dtype); self.merged = False`.
   In fp32 the round trip error is ~1e-7–1e-8; in bf16 it can be ~1e-3 relative, which is why peft warns that
   unmerging is not exact in low precision.

</details>

## References

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021 — https://arxiv.org/abs/2106.09685
- Aghajanyan et al., *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning*, 2020 — https://arxiv.org/abs/2012.13255
- Kalajdzievski, *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA* (rsLoRA), 2023 — https://arxiv.org/abs/2312.03732
- Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation*, 2024 — https://arxiv.org/abs/2402.09353
- Houlsby et al., *Parameter-Efficient Transfer Learning for NLP* (adapters), 2019 — https://arxiv.org/abs/1902.00751
- Li & Liang, *Prefix-Tuning*, 2021 — https://arxiv.org/abs/2101.00190
- Lester et al., *The Power of Scale for Parameter-Efficient Prompt Tuning*, 2021 — https://arxiv.org/abs/2104.08691
- Liu et al., *Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning* (IA³), 2022 — https://arxiv.org/abs/2205.05638
- Biderman et al., *LoRA Learns Less and Forgets Less*, 2024 — https://arxiv.org/abs/2405.09673
- Hugging Face PEFT documentation (LoRA) — https://huggingface.co/docs/peft/developer_guides/lora
- PEFT source, `peft/tuners/lora/layer.py` (initialisation and scaling, verified in peft 0.22.0) — https://github.com/huggingface/peft

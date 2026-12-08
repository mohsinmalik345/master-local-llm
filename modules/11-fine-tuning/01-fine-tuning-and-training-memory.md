# Lesson 11.1 — Fine-tuning & training memory

> **Track notes:** The calculator in this lesson (`code/training_memory.py`) is pure arithmetic and runs on every
> track (NVIDIA Linux / NVIDIA Windows / WSL2 / Apple / CPU). The measurements it is compared against come from the
> Lesson 11.4 lab, which needs an NVIDIA GPU (bitsandbytes NF4 and bf16 autocast); Apple-silicon users can read the
> recorded numbers or use MLX-LM's LoRA trainer (not covered here). **Prerequisites:** M04 (number formats),
> M05 (quantization), M06 (VRAM model), M10 (loading models). **Effort:** 3 h.

## 1. Learning objectives

After this lesson you can:

1. Explain what *fine-tuning* changes in a model, and distinguish **full fine-tuning**, **instruction tuning**,
   **supervised fine-tuning (SFT)**, and **parameter-efficient fine-tuning (PEFT)**.
2. Write down the training-time memory equation —
   *weights + gradients + optimizer states + activations + logits + overhead* — and say which terms are exact
   arithmetic and which are heuristics.
3. Explain **mixed-precision training** (bf16 compute, fp32 *master weights*) and why pure-bf16 training can silently
   lose small updates.
4. Explain the Adam/AdamW optimizer's **two state tensors**, and how **8-bit Adam** shrinks them.
5. Explain **gradient checkpointing** (activation recomputation) and estimate what it saves and costs.
6. Produce, from first principles, the training VRAM for 0.5B, 7B and 70B models under full fine-tuning, LoRA
   and QLoRA, and explain why a 70B *inference* setup that fits in 48 GiB does not mean 70B *training* does.
7. Prepare a chat dataset correctly: apply the model's **chat template** and **mask prompt tokens out of the loss**.

## 2. Conceptual explanation

### 2.1 What "fine-tuning" means

A pretrained LLM is a function `f(tokens; θ)` with parameters `θ` (the weights) that outputs a probability
distribution over the next token. *Pretraining* chose `θ` by minimising next-token prediction loss on trillions of
tokens of web text, code and books. **Fine-tuning** continues that optimisation from the pretrained `θ` on a much
smaller, targeted dataset so the model's behaviour changes in a specific direction: answer in a format, adopt a
style, follow instructions, specialise to a domain, or call tools.

Several names are used, and they overlap:

| Term | What is trained | Typical data | Example |
|---|---|---|---|
| **Continued pretraining** | all weights | raw domain text (no prompts) | medical papers to make a "bio" base model |
| **Instruction tuning** | usually all weights | (instruction, response) pairs across many tasks | FLAN, the "-Instruct" models |
| **Supervised fine-tuning (SFT)** | all weights *or* an adapter | (prompt, ideal response) demonstrations | the first stage of InstructGPT/ChatGPT training |
| **Preference tuning** (RLHF, DPO, ...) | all weights or adapter | (prompt, better response, worse response) | aligning tone, refusals, helpfulness |
| **Full fine-tuning** | *every* parameter | any of the above | the default in research papers |
| **PEFT** (LoRA, adapters, prefix/prompt tuning, IA³) | a small number of *new or selected* parameters; base frozen | any of the above | a 17 MiB LoRA on top of a 1 GiB model |

*Instruction tuning* is SFT on a broad, multi-task instruction dataset; the word "SFT" is used for any
demonstration-based fine-tune, including narrow ones like the triage task in Lesson 11.4. This module focuses on SFT,
with full fine-tuning, LoRA and QLoRA as the three ways to update the model. Preference tuning (DPO etc.) uses the same
memory machinery plus a reference model, and is out of scope.

### 2.2 When to fine-tune at all

Fine-tuning is the *third* tool to reach for, not the first:

1. **Prompting** (clear instructions, few-shot examples). Zero cost, instant iteration.
2. **Retrieval** (put the facts in the prompt). The right fix when the model lacks *knowledge* that changes over time.
3. **Fine-tuning.** The right fix when you need a *behaviour* the model does not reliably produce from prompts:
   a strict output format, a house style, a classification convention, consistent tool-call syntax, shorter answers,
   or a smaller model doing a narrow task as well as a bigger one does from prompts.

Fine-tuning is a poor way to *add facts*: a model fine-tuned on a few hundred examples of "fact X" tends to learn
the surface form, and hallucinates neighbouring facts. It is also a way to *lose* abilities (*catastrophic
forgetting*): training hard on a narrow task can degrade general instruction following. LoRA forgets less than full
fine-tuning but also learns less on hard tasks (Biderman et al., 2024, "LoRA Learns Less and Forgets Less").

### 2.3 Why training needs so much more memory than inference

Inference needs the weights, the KV cache and a few transient activations (Module 6). Training needs, *in
addition*, for every trainable parameter:

- a **gradient** — the derivative of the loss with respect to that parameter, the same shape as the parameter;
- **optimizer state** — AdamW keeps two running averages per parameter;
- often a **master copy** of the weight in fp32;

and, for every token in the batch, the **activations** of every layer, saved during the forward pass because the
backward pass needs them to compute gradients. Inference throws activations away layer by layer; training must keep
them (or recompute them).

The result is the famous rule of thumb: **classic mixed-precision full fine-tuning with AdamW costs about
16 bytes per parameter before activations** (Rajbhandari et al., ZeRO, 2019). A 7B model is 14 GiB to *serve* in
bf16, but ~114 GiB to *fully fine-tune*. That single fact is why LoRA and QLoRA exist.

```
            inference (bf16)                    full fine-tuning (mixed precision AdamW)
  ┌──────────────────────────────┐   ┌──────────────────────────────────────────────────────────┐
  │ weights 2 B/param            │   │ bf16 weights 2 │ fp32 master 4 │ grads 2 │ Adam m 4 │ v 4 │ = 16 B/param
  │ KV cache (per token)         │   │ activations (per token, per layer, kept for backward)    │
  │ transient activations        │   │ logits + loss (per token x vocab)                        │
  └──────────────────────────────┘   └──────────────────────────────────────────────────────────┘
```

## 3. Internal mechanics

### 3.1 One training step

```mermaid
flowchart LR
  B[batch of token ids + labels] --> F[forward pass<br/>save activations]
  F --> L[logits -> cross-entropy loss<br/>on unmasked labels]
  L --> BW[backward pass<br/>reads saved activations<br/>writes gradients]
  BW --> C[clip grad norm]
  C --> O[optimizer step<br/>reads grads + m, v<br/>updates master weights]
  O --> Z[zero grads]
  Z --> B
```

1. **Forward:** each layer computes its output and *stores* the tensors the backward pass will need (inputs of
   every matmul, normalisation statistics, the attention output, the SwiGLU gate...).
2. **Loss:** the final hidden states are projected to vocabulary logits `(batch, seq, vocab)`, and the cross-entropy
   loss is averaged over the positions whose label is not `-100`.
3. **Backward:** autograd walks the graph in reverse. For each matmul `y = x Wᵀ` it computes
   `∂L/∂W = (∂L/∂y)ᵀ x` (needs the saved input `x`) and `∂L/∂x = (∂L/∂y) W` (needs `W`).
4. **Optimizer step:** AdamW updates each trainable parameter using its gradient and its state.
5. **Zero grads** (`set_to_none=True` frees them instead of writing zeros).

### 3.2 Mixed precision and master weights

A *number format* (Module 4) trades range and precision for bytes. bf16 has 8 exponent bits (same range as fp32)
and only 7 mantissa bits, i.e. a relative resolution of 2⁻⁸ ≈ 0.4 %. A weight of magnitude 0.02 has neighbouring
bf16 values 2⁻¹³ ≈ 1.2 × 10⁻⁴ apart (0.02 lies in [2⁻⁶, 2⁻⁵), where the spacing is 2⁻⁶ × 2⁻⁷); a typical fine-tuning update `lr × step ≈ 1e-5 × 1 = 1e-5` is
*smaller than half that gap*, so `w + Δw` rounds back to `w`: **the update is lost**.

**Mixed-precision training** (Micikevicius et al., 2017) fixes this:

- keep an **fp32 master copy** of every trainable weight (resolution 2⁻²³ ≈ 1.2 × 10⁻⁷ relative);
- run the forward and backward matmuls in bf16 (or fp16), which is 2–16× faster on tensor cores;
- apply the optimizer update to the fp32 master copy, then re-cast to bf16 for the next forward.

In PyTorch this is usually done with `torch.autocast`: parameters *are* fp32, and autocast casts them to bf16 on the
fly inside matmuls. In frameworks like DeepSpeed/Megatron the bf16 working copy is persistent. Either way you pay
~6 bytes of weight storage per trainable parameter (2 + 4), or 4 bytes plus transient casts.

fp16 (5 exponent bits) additionally needs *loss scaling* because small gradients underflow to zero; bf16 does not,
which is why every modern recipe uses bf16 on GPUs that support it (Ampere and newer, including the reference
machine's Ada GPU).

**Pure bf16 training** (weights, grads and optimizer states all bf16, no master copy) halves weight memory and is
common for very large runs with special tricks (stochastic rounding, Kahan summation). Done naively, it loses small
updates exactly as computed above. Our lab's `--method full` uses pure bf16 weights to fit a 0.5B model in 6 GiB, and
the lesson flags that as a compromise.

### 3.3 Adam / AdamW optimizer state

**Adam** (Kingma & Ba, 2014) keeps, per parameter, an exponential moving average of the gradient `m` (first moment)
and of the squared gradient `v` (second moment). **AdamW** (Loshchilov & Hutter, 2017) is Adam with weight decay
applied directly to the weights rather than through the gradient. Both need **two tensors the size of the
parameters**; in fp32 that is 8 bytes per trainable parameter, which for full fine-tuning is *larger than the bf16
weights themselves* (2 bytes).

**8-bit optimizers** (Dettmers et al., 2021, bitsandbytes `AdamW8bit`) store `m` and `v` as 8-bit integers with
*block-wise* scales (blocks of 2048 values each get their own scale, so an outlier only hurts its own block), and
dequantize them to fp32 for the update inside a fused kernel. State memory drops from 8 to ~2 bytes per parameter,
with training curves that match 32-bit Adam on the paper's benchmarks. **Paged optimizers** (introduced in QLoRA)
allocate the optimizer state in CUDA *unified memory*, so when a long sequence causes a memory spike the driver can
evict state pages to CPU RAM instead of the job crashing with out-of-memory. Paging is about surviving spikes, not
steady-state savings.

### 3.4 Activations and gradient checkpointing

The backward pass needs the inputs of every matmul and non-linearity. For one transformer layer with sequence
length `s`, batch `b` and hidden size `h`, Korthikanti et al. (2022) count about **`34·s·b·h` bytes** of saved
16-bit activations when the attention score matrix is *not* stored (FlashAttention / PyTorch SDPA recompute it);
naive attention adds `5·a·s²·b` bytes (`a` = number of heads) on top. Multiply by the number of layers `L`.

**Gradient checkpointing** (Chen et al., 2016) stores only each layer's *input* (`2·s·b·h` bytes in bf16) during the
forward pass, and recomputes a layer's internals during backward when they are needed. Memory goes from
`L × 34·s·b·h` to `L × 2·s·b·h + 34·s·b·h` (the second term: one layer being recomputed). Cost: one extra forward
pass, i.e. roughly **+33 % compute** (a training step is ~1 forward + ~2 forwards' worth of backward; checkpointing adds
a third forward).

### 3.5 The logits: a hidden memory hog for large vocabularies

The LM head produces `s·b·V` logits. Qwen2.5 has `V = 151,936`. For `s·b = 2,048` tokens that is 311 million
numbers: 0.58 GiB in bf16, and Transformers upcasts logits to fp32 inside the loss (another 1.16 GiB), and the
backward pass needs a gradient of the same size. That is why our estimator adds ~8 bytes per (token × vocab)
element, and why for a 0.5B model **the logits can cost more than the whole model**. Fused "linear + cross-entropy"
kernels (e.g. Liger Kernel, Apple's Cut Cross-Entropy) compute the loss in chunks and never materialise the full
logits; they need Triton, which is not officially available on Windows.

### 3.6 Data preparation: chat templates and loss masking

An *instruct* model was trained on conversations rendered by a specific **chat template**: a text format with
special tokens marking roles. Qwen2.5 uses ChatML:

```
<|im_start|>system
You are a support-ticket triage assistant. ...<|im_end|>
<|im_start|>user
My Brisk coffee grinder still hasn't arrived.<|im_end|>
<|im_start|>assistant
{"category": "shipping", "urgency": "low", "product": "Brisk coffee grinder"}<|im_end|>
```

Fine-tuning data **must** be rendered with the same template (`tokenizer.apply_chat_template`) — a different format
teaches the model a dialect it will never see at inference time.

**Loss masking.** Cross-entropy is computed for every position whose label is not `-100` (PyTorch's
`ignore_index`). For SFT we set the labels of every *prompt* token (system + user + the `<|im_start|>assistant\n`
header) to `-100`, so the loss only rewards predicting the *answer* (and the closing `<|im_end|>` token, which teaches
the model to stop). Without masking, most of the gradient goes into memorising the system prompt, which in our triage
dataset is 75 % of all tokens (30,964 tokens, of which only 7,855 are answer tokens; measured in Lesson 11.4). TRL's `SFTTrainer` does this with
`SFTConfig(completion_only_loss=True)` for prompt/completion datasets or `assistant_only_loss=True` for conversational
ones (names verified in TRL 1.19); our lab does it by hand so you can see it.

## 4. Mathematics

### 4.1 Notation

| Symbol | Meaning |
|---|---|
| `P` | total parameters of the model |
| `P_t` | trainable parameters (`= P` for full fine-tuning; adapter size for LoRA) |
| `b_w, b_g, b_o` | bytes per trainable parameter for weights, gradients, optimizer state |
| `L, h, I, V` | layers, hidden size, MLP intermediate size, vocabulary size |
| `s, b` | sequence length (tokens), batch size (sequences) |
| `M` | total training memory |

### 4.2 The memory equation

```
M ≈ W_frozen + P_t·(b_w + b_g + b_o) + A(s, b) + 8·s·b·V + overhead
```

- `W_frozen` — frozen base weights (0 for full FT; `2P` bytes for a bf16 LoRA base; ~`0.52·P_linear + 2·P_emb` for
  an NF4 QLoRA base). **Exact.**
- `P_t·(b_w + b_g + b_o)` — **exact** given the recipe:

| Recipe | `b_w` | `b_g` | `b_o` | bytes/param |
|---|---|---|---|---|
| mixed precision AdamW (ZeRO accounting) | 2 (bf16) + 4 (fp32 master) | 2 | 8 | **16** |
| autocast, fp32 params, fp32 grads | 4 | 4 | 8 | 16 (+ transient bf16 casts) |
| pure bf16, AdamW states in bf16 | 2 | 2 | 4 | 8 |
| pure bf16, 8-bit AdamW | 2 | 2 | ~2 | **6** |
| LoRA adapter params (fp32, AdamW) | 4 | 4 | 8 | 16 (but `P_t` is ~1–2 % of `P`) |

- `A(s, b)` — activations, **heuristic**: `L·34·s·b·h` without checkpointing, `L·2·s·b·h + 34·s·b·h` with. Our
  code scales the MLP share by `1.5·I / 4h` because SwiGLU MLPs have three matrices of width `I` instead of GPT-2's two
  of width `4h`.
- `8·s·b·V` — logits, **heuristic** (2 bytes bf16 + 4 bytes fp32 copy + gradient, partly overlapping).
- overhead — CUDA context, cuBLAS workspace, allocator fragmentation: ~0.3–1 GiB, **calibrate**.

### 4.3 Worked example: Qwen2.5-7B, by hand

`P = 7.62 × 10⁹`. Full mixed-precision AdamW: `16 × 7.62e9 = 121.9 × 10⁹ bytes = 113.5 GiB` before activations.
Even an 80 GiB H100 cannot hold it on one GPU; you need ZeRO/FSDP sharding across ≥ 2 GPUs (Module 14).

LoRA, rank `r = 16` on all seven linear projections. Qwen2.5-7B has `h = 3584`, `I = 18944`, 28 heads × 128 =
3584 query width, 4 KV heads × 128 = 512 KV width, `L = 28`. A LoRA on `Linear(in, out)` adds `r·(in + out)`
parameters (Lesson 11.2):

```
q: 16·(3584+3584)=114,688   k: 16·(3584+512)=65,536   v: 65,536   o: 114,688
gate: 16·(3584+18944)=360,448   up: 360,448   down: 360,448
per layer = 1,441,792   × 28 layers = 40,370,176 trainable parameters (0.53 % of P)
```

Memory: frozen bf16 base `2 × 7.62e9 = 14.19 GiB`; adapters `40.37e6 × 16 B = 0.60 GiB` (weights 0.15 + grads 0.15 +
Adam 0.30). With `s·b = 2048` tokens and checkpointing, activations ≈ 0.74 GiB and logits ≈ 2.32 GiB; plus 0.5 GiB
overhead: **≈ 18.4 GiB** — a 24 GiB card.

QLoRA: the base drops to NF4 (4.127 bits incl. double-quantized scales) for the linear layers and stays bf16 for
embeddings: **5.32 GiB**, total **≈ 9.3 GiB** — a 12 GiB card. That 2× (18.4 → 9.3) is the entire point of QLoRA.

### 4.4 The full table (calculator output)

```
python modules/11-fine-tuning/code/training_memory.py
```

Output on the reference machine (pure arithmetic, identical on any machine):

```
seq=512 batch=4 LoRA r=16 all-linear  grad_ckpt=True  (GiB; activations/logits/overhead are heuristics)

Qwen2.5-0.5B  (0.49 B params)
method                     trainable     weights       grads   optimizer activations      logits       total
full-amp-adamw           494,032,768        2.76        0.92        3.68        0.17        2.32       10.35
full-bf16-adamw          494,032,768        0.92        0.92        1.84        0.17        2.32        6.67
full-bf16-adamw8bit      494,032,768        0.92        0.92        0.92        0.17        2.32        5.75
lora                       8,798,208        0.95        0.03        0.07        0.17        2.32        4.04
qlora                      8,798,208        0.46        0.03        0.07        0.17        2.32        3.55

Qwen2.5-7B  (7.62 B params)
method                     trainable     weights       grads   optimizer activations      logits       total
full-amp-adamw         7,620,000,000       42.58       14.19       56.77        0.74        2.32      117.10
full-bf16-adamw        7,620,000,000       14.19       14.19       28.39        0.74        2.32       60.33
full-bf16-adamw8bit    7,620,000,000       14.19       14.19       14.19        0.74        2.32       46.14
lora                      40,370,176       14.34        0.15        0.30        0.74        2.32       18.35
qlora                     40,370,176        5.32        0.15        0.30        0.74        2.32        9.33

Llama-3.1-70B  (70.55 B params)
method                     trainable     weights       grads   optimizer activations      logits       total
full-amp-adamw        70,550,000,000      394.23      131.41      525.64        3.12        1.96     1056.85
full-bf16-adamw       70,550,000,000      131.41      131.41      262.82        3.12        1.96      531.21
full-bf16-adamw8bit   70,550,000,000      131.41      131.41      131.41        3.12        1.96      399.81
lora                     207,093,760      132.18        0.77        1.54        3.12        1.96      140.07
qlora                    207,093,760       37.57        0.77        1.54        3.12        1.96       45.46
```

Read it like an engineer:

- **0.5B:** everything except classic mixed-precision full FT fits a 6 GiB card *on paper*, and the biggest single
  term for LoRA/QLoRA is the **logits** (2.32 GiB), not the model. Shrinking `s·b` or using a fused cross-entropy
  helps more than QLoRA does at this size.
- **7B:** LoRA needs a 24 GiB GPU; QLoRA fits a 12 GiB GPU. Full FT needs a multi-GPU node.
- **70B:** QLoRA (~45 GiB) fits one 48 GiB card (that is the headline result of the QLoRA paper: 65B on one 48 GB
  GPU). LoRA on a bf16 base needs ~140 GiB (two 80 GiB GPUs). Full FT needs ~1 TiB: 16 × 80 GiB GPUs with sharding.

The inference comparison is instructive: Llama-3.1-70B at Q4_K_M *inference* is ~40 GiB of weights (Module 6), so
"it runs on my 48 GiB card" is true for both QLoRA training and Q4 inference — but QLoRA training at long sequence
lengths quickly exceeds the budget because activations and logits scale with `s·b`.

### 4.5 Gradient checkpointing, worked

Qwen2.5-0.5B, `s = 256, b = 8` (2048 tokens), `h = 896`, `L = 24`. Per-layer activations (our SwiGLU-scaled
heuristic): `s·b·h·(16 + 18·1.5·4864/(4·896)) = 1,835,008 × 52.6 ≈ 96.6 MB`. All 24 layers: **2.16 GiB** (this is the
`--no-grad-ckpt` row of the calculator). With checkpointing: `24 × 2 × 1,835,008 + 96.6 MB ≈ 0.17 GiB`. A 12×
reduction for +33 % compute. In Lesson 11.4 you will measure what it really does on this GPU.

## 5. Practical implementation

The calculator is [`code/training_memory.py`](code/training_memory.py). It reuses `llmlab.vram` (the inference
estimator from Module 6) for model specs and the NF4 weight format, and Lesson 11.2's `lora_param_formula` for
adapter sizes. Key function:

```python
def training_memory(spec, method, seq=512, batch=4, grad_ckpt=True, r=16, targets=ALL_LINEAR, overhead_gib=0.5):
    P = spec.params
    if method in RECIPES:                      # full fine-tuning variants
        w, g, o = (b * P for b in RECIPES[method])
    elif method in ("lora", "qlora"):
        trainable = lora_param_formula(spec_cfg(spec), r, targets)
        base = weight_bytes(spec, "bf16" if method == "lora" else "nf4")
        w, g, o = base + 4 * trainable, 4 * trainable, 8 * trainable
    act = activation_bytes(spec, seq, batch, grad_ckpt)
    logits = 8 * seq * batch * spec.vocab
    ...
```

Commands (CPU-only, no lock needed — no model is loaded):

```bash
python modules/11-fine-tuning/code/training_memory.py                                   # table above
python modules/11-fine-tuning/code/training_memory.py --models Qwen2.5-0.5B --seq 256 --batch 8 --no-grad-ckpt
```

Output on the reference machine for the second command:

```
seq=256 batch=8 LoRA r=16 all-linear  grad_ckpt=False  (GiB; activations/logits/overhead are heuristics)

Qwen2.5-0.5B  (0.49 B params)
method                     trainable     weights       grads   optimizer activations      logits       total
full-amp-adamw           494,032,768        2.76        0.92        3.68        2.16        2.32       12.34
full-bf16-adamw          494,032,768        0.92        0.92        1.84        2.16        2.32        8.66
full-bf16-adamw8bit      494,032,768        0.92        0.92        0.92        2.16        2.32        7.74
lora                       8,798,208        0.95        0.03        0.07        2.16        2.32        6.03
qlora                      8,798,208        0.46        0.03        0.07        2.16        2.32        5.53
```

The lab in Lesson 11.4 uses much shorter sequences than the worst case (`--max-len 256`, but the triage examples are
only ~95 tokens), so its real activation and logit terms are ~3× smaller than this table. Compare the
"measured vs estimated" table in Lesson 11.4 §6.

## 6. Performance implications

| Lever | Memory effect | Speed effect | Quality effect |
|---|---|---|---|
| LoRA instead of full FT | removes grads + optimizer for ~98 % of params (7B: 117 → 18 GiB) | similar or faster per step (no optimizer work for frozen weights) | close to full FT on narrow SFT; can lag on hard domains (code/math) |
| QLoRA (NF4 base) | base weights ÷ ~2.7 at 7B (14.2 → 5.3 GiB), ÷ ~3.6 at 70B | **slower**: every forward/backward dequantizes NF4 → bf16 (measured in 11.4) | small loss vs LoRA in the QLoRA paper; adapter is trained against a *quantized* base |
| 8-bit AdamW | optimizer 8 → 2 B/param | ~same | matches 32-bit Adam in published benchmarks |
| Gradient checkpointing | activations ÷ ~10–15 | +20–35 % step time | none (exact same maths) |
| Shorter sequences / smaller batch | activations and logits scale linearly in `s·b` | fewer tokens/s at tiny batch | noisier gradients; use gradient accumulation |
| Pure bf16 weights (no fp32 master) | weights 6 → 2 B/param | ~same | risk: updates below bf16 resolution are lost |
| Fused linear-cross-entropy | logits term → near zero | often faster | none |

**Gradient accumulation** runs `k` micro-batches, adding their gradients, before one optimizer step: it gives the
statistical effect of batch `k·b` with the activation memory of batch `b`. It does *not* reduce weights, gradients or
optimizer memory.

## 7. Experiments

1. **Sequence-length sweep.** Run the calculator for Qwen2.5-0.5B LoRA at `--seq 256, 1024, 4096` with `--batch 1`.
   Which term grows fastest? (Logits and activations both grow linearly; logits dominate for this vocabulary.)
2. **Rank sweep.** `--r 8, 64, 256` for Qwen2.5-7B LoRA. At what rank do adapter bytes exceed 1 GiB? (Adapter memory
   is linear in `r`: 16 bytes × 2.52M params per unit of rank ≈ 38 MiB per rank unit, so r ≈ 27 crosses 1 GiB.)
3. **Hand-check one row.** Recompute the Llama-3.1-70B QLoRA weights term with `llmlab.vram.weight_bytes` and
   explain why it is 37.57 GiB and not `70.55e9 × 4.127 / 8 / 2³⁰ = 33.9 GiB`. (Embeddings and the LM head stay
   bf16: `2 × 128,256 × 8,192 × 2 B = 3.9 GiB`.)
4. **Calibrate.** After Lesson 11.4, put your measured peak allocations next to the estimates and adjust the
   activation constant and overhead until the estimate is within 10 %.

## 8. Common mistakes

- **Quoting inference VRAM for training.** "7B fits in 16 GiB" is an inference statement; full fine-tuning needs ~8×
  more.
- **Forgetting the logits.** For 150k-token vocabularies the logits can exceed the model weights in memory.
- **No loss masking.** Training on the prompt wastes most of the gradient on memorising boilerplate and can make the
  model echo system prompts.
- **Wrong chat template** (or adding special tokens twice: a template that already includes `<|im_start|>` tokenised
  again with `add_special_tokens=True` can insert extra BOS tokens for some models).
- **fp16 without loss scaling** → gradients underflow, loss stalls. Use bf16 on Ampere or newer.
- **Pure-bf16 weights with a tiny learning rate** → nothing changes. Use fp32 master weights (or adapters, which peft
  keeps in fp32) when the LR is ≤ 1e-5.
- **Confusing gradient accumulation with memory savings for weights/optimizer.** It only reduces activations.
- **Paged optimizer as a "memory saver".** It avoids crashes on spikes; it does not shrink the steady state.

## 9. Best practices

- Start with prompting and retrieval; fine-tune for behaviour, not facts.
- Estimate memory *before* launching, then measure peak allocated / reserved on the first steps and calibrate.
- Use bf16 autocast, keep trainable parameters in fp32, clip gradients (norm 1.0), warm up the learning rate.
- Use LoRA/QLoRA unless you have a measured reason for full fine-tuning.
- Enable gradient checkpointing only when you need the memory; it costs ~30 % time.
- Hold out an evaluation set *before* you look at the data, and evaluate the base model on it first.
- Log the dataset version, chat template, seed, library versions and hardware with every run (`save_result`).

## 10. Knowledge checks

1. Why does classic mixed-precision AdamW cost 16 bytes per parameter? List each term.
2. A 3B model, LoRA r=16 on all linear layers adds 30M parameters. Estimate weights + grads + optimizer memory for a
   bf16 base.
3. Why can't you just train in pure bf16 with lr = 1e-6 and expect it to work?
4. What does gradient checkpointing trade, and roughly how much?
5. Your Qwen2.5 SFT run OOMs at `s=2048, b=4` with LoRA. The model is 0.5B. What is the most likely biggest term, and
   two ways to cut it?
6. **Implementation:** add an `--grad-accum` option to `training_memory.py` that reports the effective batch and
   shows that memory does not change with it.

<details>
<summary>Answers</summary>

1. bf16 working weights (2) + fp32 master weights (4) + bf16 gradients (2) + Adam first moment m in fp32 (4) +
   second moment v in fp32 (4) = 16 bytes.
2. Base: 3e9 × 2 B = 5.59 GiB. Adapters: 30e6 × 16 B = 0.45 GiB. Total ≈ 6.0 GiB before activations/logits.
3. A weight of magnitude ~0.02 has bf16 neighbours ~1.2e-4 apart; an update of 1e-6 × (Adam-normalised step ≈ 1)
   is far below half that gap, so it rounds away. You need fp32 master weights (or stochastic rounding).
4. It keeps only each layer's input during forward and recomputes the rest during backward: activations drop by
   ~10–15× for ~+33 % compute (one extra forward).
5. Logits: 8 B × 8192 tokens × 151,936 ≈ 9.3 GiB. Cut it by reducing tokens per micro-batch (b=1 + gradient
   accumulation) or a fused linear-cross-entropy kernel; also make sure prompt-heavy padding is not inflating `s`.
6. The effective batch is `batch × grad_accum`; every memory term uses `batch` (the micro-batch), so totals are
   unchanged. A correct implementation prints identical totals for `--grad-accum 1` and `--grad-accum 8`.

</details>

## References

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021 — https://arxiv.org/abs/2106.09685
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, 2023 — https://arxiv.org/abs/2305.14314
- Micikevicius et al., *Mixed Precision Training*, 2017 — https://arxiv.org/abs/1710.03740
- Rajbhandari et al., *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*, 2019 — https://arxiv.org/abs/1910.02054
- Kingma & Ba, *Adam*, 2014 — https://arxiv.org/abs/1412.6980 ; Loshchilov & Hutter, *Decoupled Weight Decay Regularization (AdamW)*, 2017 — https://arxiv.org/abs/1711.05101
- Dettmers et al., *8-bit Optimizers via Block-wise Quantization*, 2021 — https://arxiv.org/abs/2110.02861
- Chen et al., *Training Deep Nets with Sublinear Memory Cost*, 2016 — https://arxiv.org/abs/1604.06174
- Korthikanti et al., *Reducing Activation Recomputation in Large Transformer Models*, 2022 — https://arxiv.org/abs/2205.05198
- Ouyang et al., *Training language models to follow instructions with human feedback* (InstructGPT), 2022 — https://arxiv.org/abs/2203.02155
- Wei et al., *Finetuned Language Models Are Zero-Shot Learners* (FLAN), 2021 — https://arxiv.org/abs/2109.01652
- Biderman et al., *LoRA Learns Less and Forgets Less*, 2024 — https://arxiv.org/abs/2405.09673
- Hugging Face TRL documentation (SFTTrainer) — https://huggingface.co/docs/trl
- Hugging Face Transformers chat templates — https://huggingface.co/docs/transformers/chat_templating

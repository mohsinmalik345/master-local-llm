# Lesson 11.3 — QLoRA & memory savers

> **Track notes:** `code/nf4_from_scratch.py` runs on CPU on every track (it reads one weight tensor from the cached
> safetensors file). The bitsandbytes comparison row and all QLoRA training need an NVIDIA GPU: bitsandbytes'
> NF4 kernels are CUDA-only in the installed 0.50.2 build (the CPU build raises "not available in CPU-only version").
> Apple users: MLX-LM implements QLoRA-style training on its own 4-bit format (not covered here).
> **Prerequisites:** 11.1, 11.2, M05 (quantization, NF4 in lesson 5.4). **Effort:** 3 h.

## 1. Learning objectives

1. Explain QLoRA's three ingredients — **NF4** storage of the frozen base, **double quantization** of the scales,
   **paged optimizers** — and the bf16 *compute dtype* that makes it work.
2. Build the NF4 codebook from normal-distribution quantiles and reproduce bitsandbytes' table.
3. Compute QLoRA's bits per weight exactly (4.127) and the resulting base-model memory for 0.5B / 7B / 70B.
4. Explain why QLoRA is *slower* per step than LoRA, and when its memory saving matters.
5. Explain the difference between **quantizing a model for inference** and **using a quantized base for
   fine-tuning**, and the consequences for merging and deployment.
6. Combine memory savers (gradient checkpointing, 8-bit/paged optimizers, shorter sequences, gradient accumulation)
   and predict what each one buys.

## 2. Conceptual explanation

### 2.1 The QLoRA idea

LoRA (Lesson 11.2) removed gradients and optimizer states for the frozen base, but the base itself still sits in
VRAM at 2 bytes per parameter: 14.2 GiB for a 7B model. **QLoRA** (Dettmers et al., 2023) observes that a *frozen*
weight never needs to be updated, so it can be stored in a lossy 4-bit format, as long as the forward and backward
passes can still use it:

```
                    QLoRA linear layer (one projection)
  x (bf16) ──────────────┬───────────────────────────────────────────────┐
                         │                                               │
            ┌────────────▼─────────────┐                     ┌───────────▼──────────┐
            │ W stored as NF4 (4.127 b)│                     │ LoRA A (fp32) r×in   │  trainable
            │ dequantize -> bf16 W     │  frozen             │ LoRA B (fp32) out×r  │
            │ y1 = x Wᵀ   (bf16 GEMM)  │  (no grad for W)    │ y2 = s·(x Aᵀ) Bᵀ     │
            └────────────┬─────────────┘                     └───────────┬──────────┘
                         └──────────────────── + ────────────────────────┘
                                               y
  backward: dL/dx flows through the dequantized W (needed by earlier layers); dL/dA, dL/dB are computed;
            no dL/dW is ever formed.
```

Key points:

- **Storage dtype ≠ compute dtype.** W is *stored* in NF4 but every matmul runs in the *compute dtype*
  (`bnb_4bit_compute_dtype=torch.bfloat16`): the kernel dequantizes blocks of W to bf16 on the fly. The 4-bit format
  saves memory, not FLOPs.
- **Gradients still flow *through* W** to reach the LoRA adapters of earlier layers (`∂L/∂x = Wᵀ·∂L/∂y` uses the
  dequantized W), but no gradient *for* W is computed or stored.
- **The adapters learn to work with the quantized base.** Whatever error NF4 introduced, the adapter is trained to
  compensate for it as part of its task — which matters when you later merge (Lesson 11.4).

### 2.2 The three ingredients

1. **4-bit NormalFloat (NF4).** Pretrained weights are roughly normally distributed around zero. A codebook whose 16
   levels are the *quantiles* of a normal distribution puts more levels where weights are dense (near zero) and fewer
   in the tails; each level is used about equally often, which is information-theoretically optimal for normal data.
   NF4 is asymmetric (8 positive levels, 7 negative, and an exact zero, so that zero-valued weights and padding stay
   exactly zero). Each block of 64 weights is divided by its absolute maximum (`absmax`) before lookup, so the
   codebook's [-1, 1] range always fits the block.
2. **Double quantization (DQ).** Each 64-weight block needs one fp32 absmax: 32/64 = **0.5 extra bits per weight**.
   QLoRA quantizes those absmax values *again*, to 8-bit floats in blocks of 256, with one fp32 second-level constant
   per 256 scales: `8/64 + 32/(64·256) = 0.127` bits per weight. Total **4.127 bits per weight** instead of 4.5 —
   saving ~0.37 bits/param, i.e. **~3 GiB on a 65B model**.
3. **Paged optimizers.** Optimizer states are allocated with CUDA unified memory; when GPU memory runs out
   (typically during a long-sequence batch whose activations spike), pages are evicted to CPU RAM automatically
   instead of raising out-of-memory. With LoRA the optimizer state is small, so this is a crash-avoidance mechanism
   for spikes, not a large steady-state saving.

### 2.3 Quantizing for inference vs. a quantized base for fine-tuning

These two are often confused because both say "4-bit":

| | Quantize for **inference** (GGUF Q4_K_M, GPTQ, AWQ, bnb NF4 for serving) | Quantized base for **fine-tuning** (QLoRA) |
|---|---|---|
| Goal | smaller/faster model to *serve* | fit *training* in less memory |
| What is quantized | the final weights you deploy | the frozen base during training only |
| Who adapts to the error | nobody — you measure the degradation (Module 12) | the trainable adapter learns *with* the error present |
| Calibration | GPTQ/AWQ/imatrix use calibration data to minimise error | NF4 is data-free round-to-nearest in a fixed codebook |
| Kernels | optimised for decode speed (e.g. llama.cpp's Q4_K, Marlin for GPTQ) | bitsandbytes dequantize-then-bf16-GEMM; correctness over speed |
| Output artifact | a quantized model file | a small 16/32-bit adapter + a reference to the base |
| After training | — | merge into a 16-bit base, then (optionally) quantize **again for inference** |

The practical consequence: a QLoRA run does **not** give you a 4-bit deployable model. You get an adapter. To deploy,
you merge it into 16-bit weights (ideally the *dequantized* NF4 weights the adapter was trained against — Lesson 11.4
measures the difference), then quantize that merged model with an inference format (GGUF, GPTQ, AWQ...). The final
model has been quantized twice in its history, by two different methods, for two different purposes.

## 3. Internal mechanics

### 3.1 What bitsandbytes stores

For each `nn.Linear` replaced by `bnb.nn.Linear4bit`:

- `weight`: a `Params4bit` tensor of `uint8`, two 4-bit codes packed per byte (`in·out/2` bytes);
- `quant_state`: per-block absmax (8-bit with DQ), the second-level fp32 constants, the codebook, the original
  shape and dtype.

Embeddings, the LM head and all norms stay in 16-bit (`llmlab.vram.WEIGHT_FORMATS["nf4"]` encodes this with
`quantizes_embeddings=False`). For Qwen2.5-0.5B, whose tied embedding matrix is 151,936 × 896 = 136M of its 494M
parameters (28 %), that is a large unquantized share; for Qwen2.5-7B (untied embedding + LM head, 1.09B) it is ~14 %.

### 3.2 What `prepare_model_for_kbit_training` does

peft's helper (read from the installed peft 0.22.0 source):

1. freezes every parameter;
2. **casts every non-4-bit floating-point parameter to fp32** — norms, biases, *and the embedding matrix*;
3. if gradient checkpointing is requested, enables it, and makes the input embeddings' output require grad (needed
   because checkpointing re-runs layers whose inputs must carry gradients even though the embedding is frozen).

Step 2 improves numerical stability (fp32 norms) but for a small model with a huge vocabulary it *adds* memory:
Qwen2.5-0.5B's embedding grows from 0.25 GiB (bf16) to 0.51 GiB (fp32). This is one reason QLoRA saves much less
than "4×" on tiny models — measured in Lesson 11.4.

### 3.3 Why QLoRA is slower

Every forward and every backward matmul through a 4-bit weight first dequantizes it to bf16 (a memory-bound kernel)
and then runs a normal bf16 GEMM. With gradient checkpointing the forward runs twice. The QLoRA paper reports slower
training than 16-bit LoRA; on the reference machine Lesson 11.4 measures the slowdown directly. For a 0.5B model that
fits comfortably in 16-bit, QLoRA is pure overhead; it pays off when the 16-bit base would not fit at all.

## 4. Mathematics

### 4.1 Bits per weight

| Format | Payload | Scale overhead | Total bits/weight |
|---|---|---|---|
| bf16 | 16 | 0 | 16 |
| NF4, block 64, fp32 absmax | 4 | 32/64 = 0.5 | 4.5 |
| NF4 + double quant (QLoRA) | 4 | 8/64 + 32/(64·256) = 0.127 | **4.127** |

### 4.2 Worked example: QLoRA base memory

`W_base = (P - P_emb)·4.127/8 + P_emb·2` bytes (norms are negligible).

- **Qwen2.5-0.5B:** `P = 494.0M`, `P_emb = 136.1M` (tied). `(357.9M × 0.5159) + 136.1M × 2 = 184.6 MB + 272.3 MB =
  456.9 MB = 0.43 GiB` vs 0.92 GiB in bf16 (2.2× smaller, not 3.9×, because of the embedding). After
  `prepare_model_for_kbit_training` upcasts the embedding to fp32: `184.6 + 544.6 = 729 MB = 0.68 GiB`.
- **Qwen2.5-7B:** `P_emb = 2 × 152,064 × 3,584 = 1.09B` (untied). `(6.53B × 0.5159) + 1.09B × 2 = 3.37 + 2.18 GB =
  5.55 GB = 5.17 GiB` (the calculator's 5.32 GiB includes the 4 B/param fp32 adapter weights).
- **Llama-3.1-70B:** `P_emb = 2 × 128,256 × 8,192 = 2.10B`; `(68.45B × 0.5159) + 4.20 GB = 35.3 + 4.2 GB = 36.8 GiB`.

### 4.3 Reconstruction error

For a block with absmax `m`, NF4's levels are spaced between ~0.08·m (near zero) and ~0.28·m (in the tails);
plain INT4 levels are evenly spaced at m/7 ≈ 0.14·m. Since most weights are near zero, NF4's denser central levels
give lower RMS error on normally distributed data — confirmed below on a real weight matrix (relative RMSE 0.095 vs
0.119). INT4 has the smaller *maximum* error, because its tail spacing is finer than NF4's.

## 5. Practical implementation

[`code/nf4_from_scratch.py`](code/nf4_from_scratch.py) builds the codebook, quantizes layer 12's `down_proj`
(896 × 4864) of Qwen2.5-0.5B-Instruct read directly from the cached safetensors file, applies double quantization, and
compares with symmetric INT4 and (on a GPU) with bitsandbytes itself.

```python
def nf4_codebook():
    normal = torch.distributions.Normal(0.0, 1.0)
    offset = 0.9677083
    pos = normal.icdf(torch.linspace(offset, 0.5, 9, dtype=torch.float64)[:-1])   # 8 positive quantiles
    neg = -normal.icdf(torch.linspace(offset, 0.5, 8, dtype=torch.float64)[:-1])  # 7 negative quantiles
    v = torch.cat([pos, torch.zeros(1, dtype=torch.float64), neg]).sort().values  # + exact zero
    return (v / v.abs().max()).float()
```

Command (CPU, ~3 s):

```bash
python modules/11-fine-tuning/code/nf4_from_scratch.py
```

Output on the reference machine (CPU-only run; bitsandbytes 0.50.2):

```
NF4 codebook (ours): -1.0000 -0.6962 -0.5251 -0.3949 -0.2844 -0.1848 -0.0910 +0.0000 +0.0796 +0.1609 +0.2461 +0.3379 +0.4407 +0.5626 +0.7230 +1.0000
max |ours - bitsandbytes| = 1.19e-07

tensor model.layers.12.mlp.down_proj.weight shape=(896, 4864) (4,358,144 weights), std=0.0182
(bitsandbytes quantize_4bit skipped: Method 'cquantize_blockwise_bf16_nf4' not available in CPU-only version of bitsandbytes.
Reinstall with GPU support or use CUDA-enabled hardware.)
method                         bits/weight  rel. RMSE  max |err|
NF4, fp32 absmax / 64                4.500     0.0950     0.0352
NF4 + double quant                   4.127     0.0951     0.0351
INT4 symmetric, absmax / 64          4.500     0.1186     0.0284
```

What it shows:

- Our 16-level codebook equals bitsandbytes' to 1.2 × 10⁻⁷ (float rounding): NF4 *is* this construction.
- **Double quantization costs nothing measurable** (relative RMSE 0.0950 → 0.0951) while cutting the overhead from
  0.5 to 0.127 bits per weight.
- NF4's error is 20 % lower than INT4's at the same block size on this real, approximately-normal weight matrix.
- A relative RMSE of ~9.5 % per weight sounds large; it is tolerable because errors are unbiased and average out over
  the 896–4864-term dot products, and in QLoRA the adapter partially compensates. Module 12 measures what this does
  to model outputs (KL divergence, flips).

When run with the GPU visible (through the lock), a fourth row `bitsandbytes NF4 + DQ (GPU)` appears; its error
matches the from-scratch rows (see the Lesson 11.4 lab log for the run on the reference machine).

The QLoRA *training* configuration used in the lab (`code/sft.py --method qlora`):

```python
BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.grad_ckpt)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=[...all 7...]))
```

Paged 8-bit AdamW is selected with `--optim paged_adamw8bit` (`bitsandbytes.optim.PagedAdamW8bit`, verified
present in 0.50.2). TRL users pass `optim="paged_adamw_8bit"` in the `SFTConfig`/`TrainingArguments`.

## 6. Performance implications

Measured on the reference machine in Lesson 11.4 (same data, same hyperparameters, 80 optimizer steps):
see the LoRA / QLoRA / full-FT table there. The qualitative pattern, and the reasons:

| Saver | Saves | Costs | Use when |
|---|---|---|---|
| QLoRA (NF4 base) | base weights ÷ 2.2 (0.5B) to ÷ 3.6 (70B) | slower steps (dequantization), slight quality loss vs 16-bit LoRA | the 16-bit base does not fit |
| Double quant | 0.37 bits/param (~3 GiB at 65B) | ~nothing | always with QLoRA |
| Gradient checkpointing | activations ÷ ~10 | ~+30 % time | long sequences / big batches |
| 8-bit AdamW | optimizer 8 → 2 B/param | ~nothing | full FT; irrelevant for LoRA (tiny state) |
| Paged optimizer | survives memory spikes | slow when it actually pages | rare long sequences |
| Smaller micro-batch + grad accumulation | activations and logits ÷ k | lower GPU utilisation | logits dominate (big vocab) |

## 7. Experiments

1. **Block size.** Change `block` in `quantize_blocks` to 32, 128, 256 and record bits/weight and RMSE. Smaller
   blocks: more scale overhead, lower error. Where is the knee?
2. **Codebook on non-normal data.** Quantize `torch.rand(4096, 4096) - 0.5` (uniform) with NF4 and INT4. Which wins
   now, and why?
3. **The embedding upcast.** In `sft.py --method qlora`, print `torch.cuda.memory_allocated()` before and after
   `prepare_model_for_kbit_training`. Explain the difference with §3.2's arithmetic (~0.25 GiB).
4. **QLoRA vs LoRA speed.** Compare `train_tok_s` in `~/llm-lab/results/finetune_lab.jsonl` for the two methods.
   Then compute what fraction of step time could be dequantization using the layer sizes and the measured bandwidth
   from Module 3 (each 4-bit weight is read and a bf16 copy is written per forward and backward).

## 8. Common mistakes

- **Expecting QLoRA to produce a 4-bit model.** It produces an adapter. Deployment needs a merge and (if desired) a
  separate inference quantization.
- **Leaving `bnb_4bit_compute_dtype` at its default.** In transformers' `BitsAndBytesConfig` the default compute dtype
  is `None` (falls back to fp32 compute, slow) — always set bf16 (fp16 on pre-Ampere GPUs).
- **Using QLoRA on a model that fits in 16-bit.** It only makes training slower.
- **Merging into a 4-bit model** with `merge_and_unload()` on the quantized model: peft dequantizes, adds the delta and
  *re-quantizes*, warning "Merge lora module to 4-bit linear may get different generations due to rounding errors".
  The small LoRA delta is mostly smaller than the NF4 step size and gets rounded away.
- **Comparing QLoRA and LoRA quality on one run with one seed** — differences of a point or two are noise (Module 12).
- **Forgetting that bitsandbytes NF4 is CUDA-only** in this build: CPU/Apple users need another path.

## 9. Best practices

- Use QLoRA when (and only when) the bf16 base plus activations does not fit; otherwise use LoRA.
- Always enable double quantization and set the compute dtype to bf16.
- Target all linear layers (the QLoRA paper's finding) and use the same LoRA hyperparameters as for LoRA.
- Keep the adapter and the *exact* base (model id + revision + quantization config) together; record both.
- For deployment, merge into dequantized-NF4 bf16 weights or verify the merged model on held-out data
  (Lesson 11.4 shows both).

## 10. Knowledge checks

1. What are the three QLoRA ingredients, and which one saves the most memory?
2. Show that double quantization costs 0.127 bits per weight.
3. Why do gradients still flow through a frozen NF4 weight?
4. A 13B dense model (P_emb ≈ 0.33B, untied) — estimate its QLoRA base memory.
5. Why does QLoRA on Qwen2.5-0.5B save much less than 4× on base-weight memory?
6. **Implementation:** extend `nf4_from_scratch.py` to also compute the NF4 error when the block absmax is replaced
   by the block's 99.9th percentile (clipping outliers). Does RMSE improve? Does the max error?

<details>
<summary>Answers</summary>

1. NF4 storage of the frozen base (largest saving: 16 → ~4 bits), double quantization of the block scales, and paged
   optimizers (spike protection). The bf16 compute dtype makes NF4 usable.
2. One 8-bit absmax per 64 weights = 8/64 = 0.125 bits; one fp32 constant per 256 absmax values = 32/(64·256) =
   0.00195 bits; total 0.127.
3. Earlier layers' adapters need `∂L/∂x` for this layer's input, which is `Wᵀ·∂L/∂y` computed with the dequantized
   W. Only `∂L/∂W` is skipped.
4. `(13B − 0.33B) × 4.127/8 + 0.33B × 2 = 6.54 GB + 0.66 GB = 7.2 GB ≈ 6.7 GiB`.
5. 28 % of its parameters are the (tied) embedding, which stays 16-bit (and is upcast to fp32 by
   `prepare_model_for_kbit_training`); only the remaining 72 % shrink by ~3.9×.
6. Clipping usually lowers RMSE slightly (finer steps for the bulk) but raises max error sharply on the clipped
   outliers — and outliers matter disproportionately in LLMs (LLM.int8() keeps them in fp16 for this reason).

</details>

## References

- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, 2023 — https://arxiv.org/abs/2305.14314
- Dettmers et al., *8-bit Optimizers via Block-wise Quantization*, 2021 — https://arxiv.org/abs/2110.02861
- Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*, 2022 — https://arxiv.org/abs/2208.07339
- bitsandbytes documentation — https://huggingface.co/docs/bitsandbytes
- Transformers bitsandbytes quantization guide — https://huggingface.co/docs/transformers/quantization/bitsandbytes
- PEFT quantization guide (QLoRA, `prepare_model_for_kbit_training`) — https://huggingface.co/docs/peft/developer_guides/quantization
- Hu et al., *LoRA*, 2021 — https://arxiv.org/abs/2106.09685

# Lesson 11.4 — Lab: LoRA/QLoRA → merge → deploy

> **Track notes:** Needs an NVIDIA GPU with ≥ 4 GiB free (bf16 autocast and bitsandbytes NF4 are CUDA-only here).
> Reference: RTX 1000 Ada Laptop, 6 GiB, Windows 11. Linux/WSL2: identical commands. Apple/CPU: read the recorded
> outputs; the GGUF deployment half (llama.cpp) runs on any track once you have a merged model.
> On Windows, transformers 5.x must be told `use_kernels=False` (done in every script) — see the module README.
> **Prerequisites:** 11.1–11.3, M09 (llama.cpp / llama-server). **Effort:** 3–4 h.

## 1. Learning objectives

1. Build an SFT dataset in the model's chat format with prompt tokens masked out of the loss, and verify the masking.
2. Evaluate the base model on held-out examples *before* training, with a scorer defined in advance.
3. Run LoRA, QLoRA and full fine-tuning of Qwen2.5-0.5B-Instruct on the 6 GiB GPU, and measure trainable parameters,
   peak memory, time and throughput for each; compare with the Lesson 11.1 estimates.
4. Merge a LoRA adapter (`merge_and_unload`), save safetensors, reload as a plain Transformers model, and quantify
   what merging changes.
5. For a QLoRA adapter, compare merging into the original bf16 weights, into dequantized NF4 weights, and back into
   NF4, and explain the differences.
6. Deploy with llama.cpp in two ways — merged GGUF (f16 → Q8_0 / Q4_K_M) and base GGUF + runtime `--lora` adapter —
   and evaluate both on the same held-out set.

## 2. Conceptual explanation

### 2.1 The task

The lab teaches a 0.5B instruct model a **house convention**: support-ticket triage as one line of strict JSON

```json
{"category": "shipping", "urgency": "high", "product": "Brisk coffee grinder"}
```

with fixed keys and value sets, no code fences, no extra text, and an urgency rule ("high" when the customer says
urgent / today / ASAP / third time). The base model knows JSON and support tickets but not *this* convention, so the
before/after difference is large and exactly measurable. This is the kind of job fine-tuning is good at (Lesson 11.1
§2.2): a behaviour, not new knowledge.

`code/make_dataset.py` generates 320 training and 80 test conversations deterministically (seed 11) from templates.
**Test products never appear in training** (`Solace headphones`, `Atlas treadmill`, `Brisk coffee grinder`,
`Quill e-reader`), so copying the product name correctly measures generalisation, not memorisation.

*Caveat (be honest about your eval):* the test set comes from the same templates as the training set, so it measures
in-distribution performance. Real tickets are messier; a production eval needs real held-out tickets.

### 2.2 The pipeline

```mermaid
flowchart LR
  D[make_dataset.py<br/>train 320 / test 80] --> S[sft.py<br/>chat template + loss mask<br/>eval BEFORE / train / eval AFTER]
  S -->|adapter 34 MiB| M[merge_adapter.py<br/>merge_and_unload<br/>save safetensors, reload, compare]
  M -->|merged HF dir| G[export_gguf.py<br/>convert_hf_to_gguf.py f16<br/>llama-quantize Q8_0/Q4_K_M]
  S -->|adapter| L[convert_lora_to_gguf.py<br/>llama-server --lora]
  G --> E[llama-server eval<br/>same 80 test items]
  L --> E
```

### 2.3 Scorer, defined before training

`sft.score()` reports:

- **strict_em:** the output parses as JSON *and* equals the reference object (key order irrelevant, values exact);
- **json_valid:** a `{...}` object can be extracted and parsed at all (lenient);
- **acc_category / acc_urgency / acc_product:** per-field accuracy after lenient extraction.

Generation is greedy, max 40 new tokens, batched with left padding.

## 3. Internal mechanics

### 3.1 Loss masking, verified

`encode()` renders the conversation twice with the tokenizer's chat template: once without the answer
(`add_generation_prompt=True`, ending in `<|im_start|>assistant\n`) and once complete. It checks that the first is a
prefix of the second (true for ChatML; false for templates that rewrite earlier turns, such as those that strip
reasoning blocks), tokenizes both, and sets `labels = -100` for the prefix. Result on this dataset (printed by
`sft.py`):

```
train examples=320 tokens=30964 supervised(answer) tokens=7855 (25%)
```

Three quarters of all tokens are system prompt and user message. Without masking, three quarters of the gradient
would teach the model to reproduce the system prompt.

### 3.2 The training loop

A plain PyTorch loop (no Trainer) so every step is visible: right-padded dynamic batches of 8, `torch.autocast` to
bf16, gradient clipping at 1.0, AdamW (or bitsandbytes 8-bit AdamW for full FT), linear warm-up for 10 % of steps then
linear decay, 2 epochs = 80 optimizer steps. LoRA: r = 16, α = 32, dropout 0.05, all seven linear projections
(8,798,208 trainable parameters — the number derived in Lesson 11.2). Learning rate 2e-4 for LoRA/QLoRA, 1e-5 for full
fine-tuning (full FT moves every weight; LoRA's zero-initialised update needs a larger LR to move at all).

The TRL equivalent is `SFTTrainer` with `SFTConfig(assistant_only_loss=True, ...)` for conversational data (or
`completion_only_loss=True` for prompt/completion data) and a `peft_config`; both flags exist in the installed
TRL 1.19.0. The plain loop is used here so that the masking, autocast and memory measurements are explicit.

## 4. Mathematics

### 4.1 Predicted vs measured memory

Lesson 11.1's estimator for this run: frozen bf16 base 0.92 GiB + embeddings counted once (tied) — `sft.py` measured
**0.953 GiB** of weights on the GPU after loading (the 0.03 GiB difference is the LoRA weights in fp32: 8.8M × 4 B =
0.033 GiB). The step-time peak adds adapter grads + AdamW (0.10 GiB), activations and logits for a batch of 8
sequences of ~97 tokens (≈ 776 tokens): logits `776 × 151,936 × 8 B ≈ 0.88 GiB`, activations without checkpointing
`24 × 776 × 896 × 52.6 B ≈ 0.82 GiB` — total estimate ≈ 2.8 GiB plus allocator overhead.

Measured peak allocated during training: **3.96 GiB** (LoRA, no checkpointing) and **2.53 GiB** with gradient checkpointing — the estimate is in the right range; the gap is temporary backward buffers and the fp32 loss copies of the logits.

### 4.2 Throughput

Tokens per second in training count every *input* token processed (prompt + answer), forward and backward. A rough
FLOP model: `6 × P × tokens` for full FT (2 forward + 4 backward) — for LoRA the backward skips weight gradients of
frozen matrices, so ≈ `4 × P × tokens`. At 0.5B parameters and ~2,000 tok/s that is ~4 TFLOP/s — far below the GPU's
bf16 peak, because batches of ~800 tokens of a 0.5B model are too small to saturate it and many kernels are short
(Module 13).

## 5. Practical implementation

### 5.1 Generate the data

```bash
python modules/11-fine-tuning/code/make_dataset.py
```

```
wrote 320 rows -> ...\modules\11-fine-tuning\code\data\triage_train.jsonl
wrote 80 rows -> ...\modules\11-fine-tuning\code\data\triage_test.jsonl
example: [{"role": "user", "content": "Can you change the delivery address for my Brisk coffee grinder? Please help ASAP."}, {"role": "assistant", "content": "{\"category\": \"shipping\", \"urgency\": \"high\", \"product\": \"Brisk coffee grinder\"}"}]
```

### 5.2 Train: LoRA, QLoRA, full

```bash
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/sft.py --method lora
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/sft.py --method qlora
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/sft.py --method full --skip-base-eval
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/sft.py --method lora --grad-ckpt --skip-base-eval --out ~/llm-lab/finetune/lora-ckpt
```

Output on the reference machine, LoRA (progress bars and library warnings removed):

```
train examples=320 tokens=30964 supervised(answer) tokens=7855 (25%)
loaded in 2.8s, weights on GPU=0.953 GiB, trainable=8,798,208 / 502,830,976 (1.75%)  [4-bit params count as packed elements]
BEFORE: {"strict_em": 0.1, "json_valid": 1.0, "acc_category": 0.3, "acc_urgency": 0.438, "acc_product": 0.775}
  sample: '{\n  "category": "technical",\n  "urgency": "high",\n  "product": "Brisk coffee grinder"\n}'
step   1/80 loss 0.3204 lr 5.00e-05
step  10/80 loss 0.0165 lr 1.94e-04
step  20/80 loss 0.0011 lr 1.67e-04
step  30/80 loss 0.0004 lr 1.39e-04
step  40/80 loss 0.0001 lr 1.11e-04
step  50/80 loss 0.0001 lr 8.33e-05
step  60/80 loss 0.0001 lr 5.56e-05
step  70/80 loss 0.0001 lr 2.78e-05
step  80/80 loss 0.0001 lr 0.00e+00
train time 32.1s, 1,929 tok/s, peak allocated 3.96 GiB, peak reserved 7.13 GiB
AFTER:  {"strict_em": 1.0, "json_valid": 1.0, "acc_category": 1.0, "acc_urgency": 1.0, "acc_product": 1.0}
  sample: '{"category": "shipping", "urgency": "high", "product": "Brisk coffee grinder"}'
saved -> C:\Users\<you>\llm-lab\finetune\lora (33.6 MiB of safetensors)
```

(This first run predates the `torch.cuda.empty_cache()` call before training that `sft.py` now makes; its
"peak reserved" therefore includes blocks cached during the before-evaluation. Peak *allocated* is unaffected.)

QLoRA, full fine-tuning (8-bit AdamW, pure bf16 weights) and LoRA + gradient checkpointing (step lines omitted;
all three converge to loss ≈ 1e-4 by step 40–80):

```
QLoRA:  loaded in 2.3s, weights on GPU=0.713 GiB, trainable=8,798,208 / 323,917,696 (2.72%)  [4-bit params count as packed elements]
        BEFORE: {"strict_em": 0.15, "json_valid": 1.0, "acc_category": 0.537, "acc_urgency": 0.438, "acc_product": 0.637}
        train time 39.4s, 1,571 tok/s, peak allocated 4.53 GiB, peak reserved 7.69 GiB
        AFTER:  {"strict_em": 1.0, "json_valid": 1.0, "acc_category": 1.0, "acc_urgency": 1.0, "acc_product": 1.0}
        saved -> C:\Users\<you>\llm-lab\finetune\qlora (33.6 MiB of safetensors)
full:   loaded in 1.5s, weights on GPU=0.920 GiB, trainable=494,032,768 / 494,032,768 (100.00%)
        train time 43.1s, 1,438 tok/s, peak allocated 4.51 GiB, peak reserved 8.62 GiB
        AFTER:  {"strict_em": 1.0, "json_valid": 1.0, "acc_category": 1.0, "acc_urgency": 1.0, "acc_product": 1.0}
        saved -> C:\Users\<you>\llm-lab\finetune\full (942.3 MiB of safetensors)
LoRA + grad-ckpt:
        train time 40.2s, 1,540 tok/s, peak allocated 2.53 GiB, peak reserved 5.73 GiB
        AFTER:  {"strict_em": 1.0, "json_valid": 1.0, "acc_category": 1.0, "acc_urgency": 1.0, "acc_product": 1.0}
```

Observations: the QLoRA weights take 0.713 GiB, not ~0.43 GiB, because `prepare_model_for_kbit_training` upcasts the
136M-parameter tied embedding to fp32 (Lesson 11.3 §3.2); its BEFORE scores differ from bf16's (NF4 changes the base
model's answers). "Peak reserved" above 6 GiB means the Windows WDDM driver backed part of the allocator cache with
shared system memory (sysmem fallback) — on Linux the same run would either fit tighter or OOM.

### 5.3 Merge and verify

```bash
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/merge_adapter.py --method lora
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/merge_adapter.py --method qlora
```

*Not yet run on the reference machine* (the run was cut short; execute the command above to produce it). Expected: B (bf16 merge) and B' (reloaded) match A to within bf16 rounding; for QLoRA, C (dequantize-then-merge) has the lowest KL vs the NF4 reference, B is slightly higher, D (re-quantized) highest.

### 5.4 Deploy with llama.cpp

The Python converters are **not** shipped with the prebuilt llama.cpp release (binaries only), and the `gguf` pip
package (0.19.0, installed) contains the GGUF reader/writer library and tools like `gguf-dump`, but not
`convert_hf_to_gguf.py`. Get the source at the *same tag* as your binaries (b12952 here) with a ~45 MB sparse clone
(module README); the scripts import their bundled `gguf-py` first, so versions always match. Then:

```bash
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/export_gguf.py
```

which runs, in order:

```bash
python ~/llm-lab/llama.cpp-src/convert_hf_to_gguf.py ~/llm-lab/finetune/lora-merged --outfile triage-merged-f16.gguf --outtype f16
llama-quantize triage-merged-f16.gguf triage-merged-q8_0.gguf Q8_0
llama-quantize triage-merged-f16.gguf triage-merged-q4_k_m.gguf Q4_K_M
python ~/llm-lab/llama.cpp-src/convert_lora_to_gguf.py ~/llm-lab/finetune/lora --base <HF snapshot dir> --outfile triage-lora-f16.gguf --outtype f16
llama-server -m <each model> [--lora triage-lora-f16.gguf] -ngl 99 -c 2048 -np 1 --no-webui     # then 80 chat requests, temperature 0
```

(`--lora FNAME` and `--lora-scaled FNAME:SCALE` are listed by `llama-server --help` in b12952; adapters can also be
loaded without applying them, `--lora-init-without-apply`, and toggled per request via the `/lora-adapters`
endpoint.)

*Not yet run on the reference machine* (the run was cut short; execute the command above to produce it). Converter availability was verified: `convert_hf_to_gguf.py --help` and `convert_lora_to_gguf.py --help` run from the b12952 sparse checkout (outtypes f32/f16/bf16/q8_0/tq1_0/tq2_0/auto and f32/f16/bf16/q8_0/auto respectively).

### 5.5 Serving an adapter with vLLM (🔒 Requires: Linux or WSL2 + vLLM; not installed on the reference machine)

From the vLLM documentation (LoRA adapters page, vLLM 0.x docs as of December 2026; **unverified here**):

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --enable-lora --lora-modules triage=/path/to/llm-lab/finetune/lora --max-lora-rank 16
# then request model="triage" through the OpenAI-compatible API
```

vLLM keeps one base in memory and applies many adapters per request (batched LoRA kernels), which is the reason to
serve unmerged adapters at scale. The merged-model route works with any runtime.

## 6. Performance implications

Measured (80 steps, batch 8, ~31k tokens/epoch, Qwen2.5-0.5B-Instruct, RTX 1000 Ada 6 GiB):

| Method | Trainable | Weights on GPU | Peak allocated | Train time | tok/s | Artifact | Test strict EM before → after |
|---|---|---|---|---|---|---|---|
| LoRA r=16 | 8.8 M (1.75 %) | 0.953 GiB | 3.96 GiB | 32.1 s | 1,929 | 33.6 MiB adapter | 10 % → 100 % |
| LoRA r=16 + grad ckpt | 8.8 M | 0.953 GiB | **2.53 GiB** | 40.2 s | 1,540 | 33.6 MiB | — → 100 % |
| QLoRA (NF4 + DQ) | 8.8 M | 0.713 GiB | 4.53 GiB | 39.4 s | 1,571 | 33.6 MiB | 15 % → 100 % |
| Full FT (bf16, 8-bit AdamW) | 494 M (100 %) | 0.920 GiB | 4.51 GiB | 43.1 s | 1,438 | 942 MiB model | — → 100 % |

At 0.5B, QLoRA is **23 % slower and uses more peak memory than LoRA** (fp32 embedding upcast; logits dominate either way):
its benefit only appears for models whose bf16 weights do not fit. Gradient checkpointing saved 1.43 GiB (36 %) for a 25 %
time cost. The task is easy enough that all methods reach 100 % — a harder or noisier task is needed to separate them.

## 7. Experiments

1. **No masking.** In `encode()`, set `labels = f_ids` (train on everything). Retrain LoRA and compare the AFTER
   scores and the training loss curve. (Expect a higher loss — it now includes the system prompt — and possibly
   slower convergence on the answer.)
2. **Rank sweep.** `--r 4`, `--r 64` (keep `--alpha` = 2r). Does the task need more than r = 4?
3. **Fewer examples.** Generate `--n-train 40`. How few examples does this behaviour need?
4. **Forgetting check.** Before and after LoRA, run three general questions (e.g. from Module 12's MMLU subset) and
   compare. Did the triage tuning damage general answers? (Hint: the model may now answer everything in JSON when
   given the triage system prompt — and normally without it.)
5. **Learning rate.** Run full fine-tuning at `--lr 1e-4`. What happens to the loss and to the held-out score?
6. **8-bit vs 32-bit AdamW for full FT.** Try `--method full --optim adamw` and record whether it fits 6 GiB.

## 8. Common mistakes

- **Evaluating only after training.** Without the BEFORE row you cannot attribute the score to fine-tuning.
- **Test data drawn from the training set** (or the same products/entities): you measure memorisation.
- **Different generation settings before and after** (sampling, max tokens, a different system prompt).
- **Serving with a different chat template** than training (e.g. raw completion without ChatML) — the fine-tune
  appears not to work.
- **Merging a QLoRA adapter into the 4-bit model and saving that** — rounding erases part of the update; merge into
  16-bit weights instead (§5.3).
- **Using `--lora` with a base GGUF that is not the model the adapter was trained on** (different revision or
  architecture) — llama.cpp checks tensor shapes, not provenance.
- **Forgetting `use_kernels=False` on Windows** with transformers 5.x and the `kernels` package installed:
  `ModuleNotFoundError: No module named 'triton'` the moment `model.train()` is called.

## 9. Best practices

- Write the scorer and the BEFORE evaluation first; keep test entities disjoint from training entities.
- Log every run with `save_result` (method, r, α, LR, epochs, data version, seed, library versions, VRAM, time).
- Prefer LoRA on a 16-bit base when it fits; use QLoRA when it does not.
- After merging, always re-evaluate the merged artifact *in the runtime you deploy* (here: llama.cpp, including after
  Q4_K_M quantization).
- Keep the adapter even after merging: it is small, documents what changed, and can be re-merged into a newer base
  revision (after re-validation).

## 10. Knowledge checks

1. Why does the BEFORE strict score of 10 % coexist with 100 % JSON validity?
2. Your LoRA run's peak allocated memory is ~4 GiB for a 1 GiB model. Where did the other ~3 GiB go?
3. Why is the QLoRA adapter evaluated on an NF4 base the "reference" in `merge_adapter.py`?
4. Give two reasons to serve an unmerged adapter instead of a merged model.
5. What exactly do you need, beyond the prebuilt llama.cpp binaries, to turn a merged Hugging Face model into a GGUF?
6. **Implementation:** add `--trl` to `sft.py` that trains the same LoRA with `trl.SFTTrainer`
   (`SFTConfig(assistant_only_loss=True, max_length=256, per_device_train_batch_size=8, num_train_epochs=2,
   learning_rate=2e-4, bf16=True)`) and compare time, memory and scores with the plain loop.

<details>
<summary>Answers</summary>

1. The base model already emits valid JSON, but pretty-printed across lines and with its own judgement of category and
   urgency (30 % / 44 % field accuracy): strict exact match needs both the exact values and no extra text.
2. Logits (≈ 0.9 GiB: 776 tokens × 151,936 × ~8 B), activations kept for backward (~0.8 GiB without checkpointing),
   adapter gradients and AdamW states (0.1 GiB), temporary buffers in the backward pass, and allocator caching.
3. It is the model exactly as trained: the adapter learned to correct the *NF4* base. Any deployment variant should be
   compared against it.
4. One base in memory can serve many adapters (per-customer/per-task) and switch per request; adapters are tiny to
   ship and update; the base can be shared/quantized independently.
5. The llama.cpp source tree at the matching tag (for `convert_hf_to_gguf.py` and its bundled `gguf-py` and
   `conversion/` package) plus Python with torch, transformers' tokenizer files and safetensors; then `llama-quantize`
   (a binary) for the k-quants.
6. See the TRL docs; expect similar scores, somewhat different speed (Trainer overheads, packing options) and similar
   memory with the same batch size and dtype.

</details>

## References

- Hugging Face PEFT — LoRA, `merge_and_unload`, quantization guide — https://huggingface.co/docs/peft
- TRL `SFTTrainer` documentation — https://huggingface.co/docs/trl/sft_trainer
- Dettmers et al., *QLoRA*, 2023 — https://arxiv.org/abs/2305.14314
- llama.cpp: `convert_hf_to_gguf.py`, `convert_lora_to_gguf.py`, `tools/server/README.md` (LoRA adapters) — https://github.com/ggml-org/llama.cpp
- vLLM LoRA adapters documentation — https://docs.vllm.ai/en/latest/features/lora.html
- Qwen2.5 model card — https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

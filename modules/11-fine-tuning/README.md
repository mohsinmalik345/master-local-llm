# Module 11 — Fine-tuning, LoRA & QLoRA

Level 4 (Expert) · Effort 10–12 h · Depends on M05 (quantization) and M10 (loading models)

Fine-tuning changes a model's *behaviour* with your own examples. This module explains what training costs in
memory (and why it is ~8× inference), implements LoRA from scratch and verifies it bit-for-bit against `peft`,
explains QLoRA down to the NF4 codebook, and ends with a complete lab on the 6 GiB reference GPU: LoRA, QLoRA and
full fine-tuning of Qwen2.5-0.5B-Instruct, before/after evaluation on held-out data, merging, and deployment to
llama.cpp both as a merged GGUF and as a runtime `--lora` adapter.

## Learning objectives

- Write the training memory equation (weights + gradients + optimizer + activations + logits + overhead) and
  estimate full FT / LoRA / QLoRA VRAM for 0.5B, 7B and 70B models.
- Explain mixed precision (bf16 compute, fp32 master weights), AdamW's two states, 8-bit and paged optimizers and
  gradient checkpointing, with numbers.
- Implement a `LoRALinear` module, explain `W + (α/r)·B·A`, the initialisation, scaling and target modules, and count
  trainable parameters exactly.
- Explain NF4, double quantization and the difference between quantizing for inference and training on a
  quantized base.
- Prepare chat data with the model's template and loss masking; run SFT; evaluate; merge; convert to GGUF; serve.

## Lessons

| # | Lesson | Code |
|---|---|---|
| 11.1 | [Fine-tuning & training memory](01-fine-tuning-and-training-memory.md) | `training_memory.py` |
| 11.2 | [LoRA from scratch](02-lora-from-scratch.md) | `lora_from_scratch.py` |
| 11.3 | [QLoRA & memory savers](03-qlora-and-memory-savers.md) | `nf4_from_scratch.py` |
| 11.4 | [Lab: LoRA/QLoRA → merge → deploy](04-lab-lora-qlora-merge-deploy.md) | `make_dataset.py`, `sft.py`, `merge_adapter.py`, `export_gguf.py` |

## Prerequisites

- M05 (number formats and quantization, especially NF4 in lesson 5.4), M06 (VRAM model), M10 (loading models,
  caching, device maps). Comfortable with PyTorch `nn.Module`, autograd and an optimizer loop.

## Track notes

| Track | What runs |
|---|---|
| NVIDIA Windows (reference) / NVIDIA Linux / WSL2 | everything |
| Apple silicon | 11.1–11.3 scripts (CPU); the lab needs CUDA (bitsandbytes NF4, bf16 autocast). Use MLX-LM's LoRA trainer as an alternative (not covered) |
| CPU only | 11.1–11.3 scripts; read the lab's recorded output |

Windows-specific note: transformers 5.x swaps in Hugging Face "Hub kernels" (e.g. Liger) when `model.train()` is
called and the `kernels` package is installed. Those need Triton, which has no official Windows build, so training
crashes with `ModuleNotFoundError: No module named 'triton'`. All scripts pass `use_kernels=False` to
`from_pretrained` (or set the environment variable `USE_HUB_KERNELS=0`).

## How to run the code

From the course root, with the lab venv (`~/llm-lab/venv/Scripts/python` on Windows):

```bash
python modules/11-fine-tuning/code/training_memory.py            # CPU, arithmetic
python modules/11-fine-tuning/code/lora_from_scratch.py          # CPU, tiny random Qwen2, verifies vs peft
python modules/11-fine-tuning/code/nf4_from_scratch.py           # CPU (bnb row needs CUDA)
python modules/11-fine-tuning/code/make_dataset.py               # writes code/data/triage_{train,test}.jsonl

# GPU jobs: always through the lab lock
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/sft.py --method lora
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/sft.py --method qlora
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/sft.py --method full --skip-base-eval
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/merge_adapter.py --method lora
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/merge_adapter.py --method qlora
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/export_gguf.py
```

Artifacts go to `~/llm-lab/finetune/` (adapters, merged models, GGUF files); results are appended to
`~/llm-lab/results/finetune_lab.jsonl`, `finetune_merge.jsonl` and `finetune_gguf.jsonl`.

### Extra requirements

- Already in the lab venv: torch, transformers, peft, bitsandbytes, safetensors, huggingface_hub, httpx.
- Installed for this module: `trl==1.19.0` (only for the optional `SFTTrainer` comparison mentioned in the
  lessons; the lab itself uses a plain PyTorch loop).
- For GGUF conversion: a llama.cpp **source** checkout at the same tag as the binaries (the release zips contain no
  Python converters; the `gguf` pip package contains the GGUF library but not `convert_hf_to_gguf.py`):

  ```bash
  git clone --depth 1 --branch b12952 --filter=blob:none --sparse https://github.com/ggml-org/llama.cpp ~/llm-lab/llama.cpp-src
  cd ~/llm-lab/llama.cpp-src
  git sparse-checkout set --no-cone /convert_hf_to_gguf.py /convert_lora_to_gguf.py /gguf-py/ /conversion/ /requirements/
  ```
  (Git Bash on Windows: prefix the last command with `MSYS_NO_PATHCONV=1`.) ~45 MB on disk.

## Checkpoint

Without notes: (1) estimate the VRAM to LoRA-fine-tune an 8B model at r=16 on 2,048 tokens per step, in bf16 and in
QLoRA, and say which GPU each needs; (2) write `LoRALinear` with correct initialisation and scaling and explain why
the model is unchanged at step 0; (3) explain why a QLoRA adapter should be merged into dequantized NF4 weights (or
validated after merging into the original bf16 weights), and how you would then ship it as a Q4_K_M GGUF.

## References

- Hu et al., *LoRA*, 2021 — https://arxiv.org/abs/2106.09685
- Dettmers et al., *QLoRA*, 2023 — https://arxiv.org/abs/2305.14314
- Hugging Face PEFT — https://huggingface.co/docs/peft · TRL — https://huggingface.co/docs/trl
- llama.cpp — https://github.com/ggml-org/llama.cpp (convert_hf_to_gguf.py, convert_lora_to_gguf.py, tools/server)

# Module 6 — VRAM calculation

> **Level 2 (Intermediate).** **Effort:** 6–8 hours. **Depends on:** M03 (GPU memory, bandwidth), M04 (number
> formats), M05 (quantization formats). **Leads to:** M07 (KV cache) and Project 3 (VRAM calculator).

Before you download a 40 GB model you should know whether it will fit, how much context you can afford, and how many
users it can serve. This module builds a complete memory model of LLM inference — weights, KV cache, activations,
temporary tensors, workspaces, CUDA context, runtime overhead, fragmentation, batch, context and concurrency —
implements it once in `llmlab.vram`, and then **calibrates it against real measurements** on the reference machine
in both Hugging Face Transformers and llama.cpp.

## Learning objectives

By the end of the module you can:

1. List every consumer of GPU memory during inference and say which ones grow with context, batch and concurrent
   requests.
2. Compute weight memory as `params × bits / 8` and explain every reason the real number is higher (block scales,
   unquantized embeddings, tied embeddings duplicated in GGUF, K-quant fallbacks, load-time spikes).
3. Derive the KV-cache formula `2 × layers × seq_len × kv_heads × head_dim × bytes × batch` from a `config.json`,
   including the corrections for MLA, sliding-window/hybrid layers, cross-attention, quantized KV and paged blocks.
4. Measure memory in Transformers and llama.cpp, attribute every MiB, and calibrate the estimator's heuristic terms.
5. Estimate memory for 7B → 671B models across formats and contexts, and choose hardware accordingly.

## Lessons

| # | Lesson | What you run |
|---|---|---|
| 6.1 | [The VRAM memory model](01-vram-memory-model.md) | `kv_from_config.py`, llama.cpp buffer breakdown |
| 6.2 | [Weight memory](02-weight-memory.md) | `weight_breakdown.py` (GGUF + safetensors headers) |
| 6.3 | [Activations, overhead & calibration](03-activations-overhead-calibration.md) | `calibrate_transformers.py`, `calibrate_llamacpp.py` (GPU) |
| 6.4 | [Worked examples 0.5B → 671B](04-worked-examples.md) | `vram_tables.py` |

## Code

| File | Purpose | GPU? |
|---|---|---|
| `code/kv_from_config.py` | derive layers / kv_heads / head_dim from real `config.json` files; MLA, SWA, MoE notes | no |
| `code/weight_breakdown.py` | tensor bytes per quant type in GGUF files; safetensors header | no |
| `code/calibrate_transformers.py` | measured weights / KV / activation peak / CUDA context vs `llmlab.vram.estimate` | yes |
| `code/calibrate_llamacpp.py` | llama.cpp model / KV / compute buffers vs estimate; `parse_llama_log()` reused by P4 | yes (or CPU with `-ngl 0`) |
| `code/vram_tables.py` | the Lesson 6.4 tables, generated from `llmlab.vram` | no |

## How to run

From the course root, with the lab venv (`~/llm-lab/venv/Scripts/python` on Windows):

```bash
python modules/06-vram-calculation/code/kv_from_config.py
python modules/06-vram-calculation/code/weight_breakdown.py
python modules/06-vram-calculation/code/vram_tables.py > my_tables.md
# GPU / model jobs go through the lab lock:
python tools/gpu_lock_run.py python modules/06-vram-calculation/code/calibrate_transformers.py
python tools/gpu_lock_run.py python modules/06-vram-calculation/code/calibrate_llamacpp.py --gguf fp16
```

Calibration results are appended to `~/llm-lab/results/vram_calibration.jsonl` (with hardware and versions).
No extra packages beyond the lab venv (`gguf` and `huggingface_hub` are already installed).

## Track notes

- **NVIDIA Windows (reference):** everything runs. Note the two Windows-specific findings of Lesson 6.3: PyTorch's
  Windows wheels have no FlashAttention kernel (Transformers' GQA path then falls back to an O(n²) math kernel unless
  K/V heads are repeated — the scripts do this by default), and the driver's sysmem fallback lets allocations exceed
  VRAM silently.
- **NVIDIA Linux / WSL2:** everything runs; the PyTorch context is usually smaller; FlashAttention kernels exist.
- **Apple Silicon:** unified memory — "VRAM" is the share of RAM the GPU may wire (about 65–75% by default). The
  llama.cpp calibration works with the Metal build (`MTL0` buffers); the Transformers calibration needs CUDA.
- **CPU only:** the arithmetic scripts run; llama.cpp calibration with `-ngl 0` shows CPU buffers.

## Checkpoint

Without running anything, estimate the VRAM of Llama-3.1-8B at Q4_K_M with 16K context and say whether it fits in
8 GiB (Lesson 6.4 §4.1 has the worked answer — do it yourself first). Then run Project 3 to check your arithmetic,
and explain the one term you got most wrong.

## References

- Kwon et al., *PagedAttention* (2023), https://arxiv.org/abs/2309.06180
- DeepSeek-AI, *DeepSeek-V2* (MLA), https://arxiv.org/abs/2405.04434
- PyTorch CUDA memory management, https://pytorch.org/docs/stable/notes/cuda.html#memory-management
- llama.cpp, https://github.com/ggml-org/llama.cpp
- GGUF specification, https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

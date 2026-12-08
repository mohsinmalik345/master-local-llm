# Module 08 — Attention & inference optimization

Module 7 made the KV cache concrete. This module covers everything engines do *around* it to make inference fast:
fused attention kernels, paged KV memory and scheduling, kernel fusion and CUDA graphs, speculative decoding, and
— most importantly — a disciplined view of **which optimisation improves which metric**, measured on a real laptop GPU.

## Learning objectives

By the end of the module you can:

- derive the cost of standard attention and implement FlashAttention's tiled online-softmax algorithm, proving it
  equal to naive attention;
- measure every PyTorch SDPA backend and every Hugging Face `attn_implementation` on your GPU and read the kernels in
  `torch.profiler`;
- explain PagedAttention, continuous batching, chunked prefill and prefix caching, and quantify them with a
  simulator and two real engines;
- explain kernel fusion, CUDA graphs, `torch.compile` and static KV caches, and measure what works on your platform;
- derive speculative-decoding speed-ups from acceptance rate and draft cost, and run draft-model, prompt-lookup and
  llama.cpp speculation;
- describe multi-token prediction and disaggregated prefill/decode and their status (December 2026);
- build a technique × metric table (prefill, decode, TTFT, ITL, throughput, VRAM) with its dependencies.

## Lessons

| # | Lesson | Key code |
|---|---|---|
| 8.1 | [FlashAttention & SDPA backends](01-flashattention-sdpa-backends.md) | `tiled_attention.py`, `sdpa_backends_bench.py`, `attn_impl_compare.py` |
| 8.2 | [PagedAttention, continuous batching, chunked prefill](02-paged-attention-continuous-batching.md) | `paged_kv.py`, `batching_simulator.py`, `hf_batching_compare.py` |
| 8.3 | [Fusion, CUDA graphs, torch.compile](03-fusion-cuda-graphs-compile.md) | `cuda_graph_demo.py`, `compile_static_cache.py` |
| 8.4 | [Speculative decoding, MTP, disaggregation](04-speculative-decoding-mtp-disaggregation.md) | `speculative.py`, `llamacpp_speculative.py` |
| 8.5 | [What improves what](05-what-improves-what.md) | `evidence_table.py` |

## Prerequisites

M02 (attention, GQA), M03 (memory hierarchy, bandwidth, why decode is bandwidth-bound), M05 (quantization basics),
M07 (KV cache). Comfortable reading PyTorch.

## Track notes

| Track | What runs |
|---|---|
| NVIDIA Windows (reference) | everything; FlashAttention packages and `torch.compile`/Inductor (needs `triton`) do **not** — the lessons show the errors and the working alternatives (cuDNN SDPA, CUDA graphs captured manually, llama.cpp) |
| NVIDIA Linux / WSL2 | everything, plus `flash-attn` (FA2 on Ampere/Ada/Hopper, FA3 Hopper, FA4 Hopper/Blackwell), Inductor, vLLM/SGLang commands |
| Apple Silicon | `tiled_attention.py`, simulators, llama.cpp scripts (Metal); SDPA backend forcing and CUDA graphs do not apply |
| CPU only | simulators, `tiled_attention.py --device cpu`, `paged_kv.py`, theory tables, llama.cpp scripts without `-ngl` (slow) |

## How to run the code

From the course root, with the course venv (`~/llm-lab/venv/Scripts/python` on the reference machine). Every script
that loads a model or uses the GPU must go through the lab lock:

```bash
python tools/gpu_lock_run.py python modules/08-inference-optimization/code/<script>.py [args]
python modules/08-inference-optimization/code/batching_simulator.py          # CPU-only scripts run directly
python -m pytest tests/test_perf.py -q                                       # fast CPU tests for this module
```

Models: `Qwen/Qwen2.5-0.5B-Instruct` (default) and, for Lesson 8.4, `Qwen/Qwen2.5-1.5B-Instruct` (3.1 GB) plus the
GGUF files `qwen2.5-{0.5b,1.5b}-instruct-q4_k_m.gguf` in `~/llm-lab/models/gguf`. Results are appended to
`~/llm-lab/results/m08_*.jsonl` with hardware metadata (`llmlab.measure.save_result`).

No extra pip packages are required. Two environment findings on the reference machine (December 2026) that every
learner on Windows should know:

1. The PyTorch 2.8 Windows wheel has **no built-in FlashAttention kernel**, and Transformers' `sdpa` path for GQA models
   then falls back to PyTorch's **math** attention (Lesson 8.1 shows the fix: a custom attention function).
2. If the `kernels` package is installed, Transformers 5.25 applies Hub kernels by default when you load with
   `device_map="cuda"`; some (e.g. liger) import `triton` and crash on Windows. Pass `use_kernels=False` or set
   `USE_HUB_KERNELS=0` (Lesson 8.3).

## Checkpoint

You are done with this module when you can, without notes: (1) write the online-softmax update and explain why
FlashAttention is exact; (2) predict whether a given optimisation helps TTFT, ITL or throughput for a described
workload and justify it with a number from this module; (3) compute the speculative speed-up for α = 0.8, γ = 4,
c = 0.3 and say when it would be below 1.

## References

See each lesson. Core papers: FlashAttention 1/2/3 (arXiv 2205.14135, 2307.08691, 2407.08608), PagedAttention
(2309.06180), Orca (OSDI 2022), Sarathi-Serve (2403.02310), speculative decoding (2211.17192), DeepSeek-V3 MTP
(2412.19437), DistServe (2401.09670).

# Module 3 — GPU architecture & memory

Every speed and memory number later in this course is a consequence of how a GPU is built: how many bytes per
second its memory delivers, how many FLOPs its tensor cores can do in which data types, how far system RAM is
behind the PCIe link, and how much time the CPU spends launching kernels. This module builds that model from
the transistors up and measures every number on the reference machine.

## Learning objectives

By the end of the module you can:

1. Describe an NVIDIA GPU (SMs, warps, CUDA cores, tensor cores, schedulers, register file, shared memory/L1, L2,
   VRAM) and map each LLM operation to the unit that runs it.
2. Measure and explain memory bandwidth (device and PCIe, pinned vs pageable), matmul TFLOPS per data type
   (FP32/TF32/FP16/BF16/FP8/INT8), kernel launch overhead and asynchronous execution.
3. Read the PyTorch caching allocator (allocated vs reserved, fragmentation, `empty_cache`, `PYTORCH_CUDA_ALLOC_CONF`)
   and Windows/WDDM behaviour (shared-memory spill-over, no TCC on GeForce/laptop GPUs).
4. Derive and apply **decode tok/s ≤ bandwidth / bytes per token** and **prefill tok/s ≤ FLOPS / (2 × params)**,
   and explain why GPUs with the same VRAM differ hugely in LLM speed.
5. Choose between offloading modes (streamed, split compute, MoE expert placement) and multi-GPU strategies.

## Lessons

| # | Lesson | Key measured result on the reference machine |
|---|---|---|
| 3.1 | [GPU architecture](01-gpu-architecture.md) | 20 SMs × 48 warps, 256 KiB registers/SM, 24 MiB L2 |
| 3.2 | [Memory hierarchy, VRAM, bandwidth, PCIe](02-memory-hierarchy.md) | VRAM read 183 GB/s (95% of 192), PCIe 6 GB/s (gen 3 ×8), allocator fragmentation demo |
| 3.3 | [Compute, FLOPS, data types, kernels](03-compute-flops-dtypes-kernels.md) | FP32 2.7 / TF32 6.4 / BF16 18.5 / FP8 37.9 TFLOPS at ~1 GHz; 16.9 µs per launch; 1,341 kernels per decode step |
| 3.4 | [Why decode is bandwidth-bound](04-why-decode-is-bandwidth-bound.md) | Qwen2.5-0.5B: bound 167 tok/s; Transformers 17.7 (launch-bound), batch-64 aggregate 1,103; Ollama Q4_K_M 240.8 tok/s |
| 3.5 | [Offloading & multi-GPU overview](05-offloading-and-multi-gpu.md) | llama.cpp `-ngl` sweep 37.9 → 113.7 tok/s; Accelerate streamed offload 3.0 tok/s |

## Prerequisites

M02 (transformer architecture). Basic Python and PyTorch tensors.

## Track notes

| Track | What runs |
|---|---|
| NVIDIA, Windows (reference) | Everything. Set NVIDIA Control Panel → *CUDA – Sysmem Fallback Policy* → *Prefer No Sysmem Fallback* before benchmarking. `expandable_segments` is unsupported on Windows. |
| NVIDIA, Linux / WSL2 | Everything; launch overhead is usually lower than on WDDM; `expandable_segments:True` works on Linux. |
| Apple Silicon | Concepts apply; replace `cuda` with `mps` in `matmul_tflops.py`; no FP8/TF32/INT8 paths; unified memory replaces the VRAM/PCIe split. |
| CPU only | `decode_roofline.py` (calculator) runs; the rest is read-only. |
| Multi-GPU | 🔒 Requires 2+ GPUs: commands in lesson 3.5 are marked unverified-here; Module 14 covers them in depth. |

## How to run the code

All commands from the course root, with the course venv's Python. Every script that touches the GPU or a model
goes through the lab lock so benchmarks never overlap:

```bash
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/gpu_inspect.py        # 3.1
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/bandwidth_bench.py    # 3.2
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/pcie_bench.py         # 3.2
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/allocator_demo.py     # 3.2
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/matmul_tflops.py      # 3.3
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/launch_overhead.py    # 3.3
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/profile_forward.py    # 3.3 (loads Qwen2.5-0.5B)
python modules/03-gpu-architecture/code/decode_roofline.py                                 # 3.4 calculator (CPU)
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/decode_roofline.py --measure --ollama   # 3.4
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/offload_demo.py       # 3.5
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/offload_llamacpp.py   # 3.5 (needs llama.cpp)
```

Results are appended to `~/llm-lab/results/m03_*.jsonl` with hardware and package versions
(`llmlab.measure.save_result`). No extra packages are needed beyond the course venv (torch, transformers,
accelerate, httpx; llama.cpp binaries for 3.5; Ollama for the optional `--ollama` flag).

**Environment notes found while writing this module (Transformers 5.25.1, Windows):** passing a `device_map` to
`from_pretrained` made Transformers try to load Hub kernels (`liger-kernels`), which import Triton (unavailable on
Windows) → `ModuleNotFoundError: No module named 'triton'`. `offload_demo.py` passes `use_kernels=False`; the
environment variable `USE_HUB_KERNELS=0` also works. Transformers 5.25 also warns that `past_key_values` is
deprecated in favour of `cache` (seen in `profile_forward.py`; harmless here).

## Checkpoint

Without notes, you should be able to:

1. Given a GPU's datasheet (bandwidth, dense BF16 TFLOPS, VRAM) and a model (parameters, bits per weight, KV bytes
   per token), compute the decode bound, the prefill bound, and the batch size where decode turns compute-bound.
2. Explain why `torch.cuda.memory_allocated`, `memory_reserved` and nvidia-smi disagree, and what
   `empty_cache()` does and does not do.
3. Time a GPU operation correctly and explain why an unsynchronized timing is wrong.
4. Explain why a 24 GB Tesla P40 and a 24 GB RTX 4090 differ by >5× in LLM speed.
5. Choose an offloading mode for a model that is 20% larger than your VRAM and estimate its decode speed.

## References

* NVIDIA, *Ada GPU Architecture whitepaper*: https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf
* NVIDIA, *CUDA C++ Programming Guide*: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
* NVIDIA, *Matrix Multiplication Background User's Guide*: https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html
* PyTorch, *CUDA semantics*: https://pytorch.org/docs/stable/notes/cuda.html
* S. Williams et al., *Roofline*, CACM 2009: https://doi.org/10.1145/1498765.1498785
* R. Pope et al., *Efficiently Scaling Transformer Inference*, 2022: https://arxiv.org/abs/2211.05102
* Hugging Face Accelerate, *Big model inference*: https://huggingface.co/docs/accelerate/usage_guides/big_modeling
* llama.cpp: https://github.com/ggml-org/llama.cpp

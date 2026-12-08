# Module 09 — Local inference runtimes

Modules 1–8 explained what an inference engine has to do. This module covers the engines you actually run:
llama.cpp, Ollama, vLLM, Hugging Face Transformers, and the wider ecosystem (LM Studio, MLX, SGLang, TensorRT-LLM,
TGI, ExLlama, MLC LLM and others). Each one is installed, configured and measured on a laptop GPU, or, where it
needs Linux, set up with exact WSL2 commands. The module ends with a lab that runs one model in three runtimes under
matched settings and explains every difference in the results.

## Learning objectives

By the end of the module you can:

- explain llama.cpp's architecture (ggml, backends, GGUF, offload, slots, the unified KV cache) and configure
  `llama-server` and `llama-bench` from their `--help` output, choosing `-ngl`, `-c`/`-np`, `-b`/`-ub`, `-ctk`/`-ctv`,
  `-fa` and threads from measurements;
- run Ollama through its CLI and its REST and OpenAI-compatible APIs, write a Modelfile, read its timing counters,
  and know which environment variables control parallelism, context, KV type and keep-alive;
- explain vLLM's design (PagedAttention, continuous batching, the V1 engine, `gpu_memory_utilization`) and deploy
  it on WSL2/Linux;
- control Transformers generation (`GenerationConfig`, `attn_implementation`, cache implementations, quantization
  configs) and profile a decode step;
- choose between the other runtimes, using a comparison of platform, formats, batching and maintenance status;
- run a fair cross-runtime comparison and explain the differences in output and speed it shows.

## Lessons

| # | Lesson | Key code |
|---|---|---|
| 9.1 | [llama.cpp](01-llama-cpp.md) | `llamacpp_server_tour.py` |
| 9.2 | [Ollama](02-ollama.md) | `ollama_tour.py`, `Modelfile.course-qwen` |
| 9.3 | [vLLM](03-vllm.md) | `paged_kv_sim.py`, `vllm_wsl2_setup.sh` 🔒 |
| 9.4 | [Hugging Face Transformers](04-transformers.md) | `hf_generation_tour.py`, `hf_profile_decode.py` |
| 9.5 | [Other ecosystems](05-other-ecosystems.md) | `ecosystem_probe.py` |
| 9.6 | [Lab: one model, three runtimes](06-lab-one-model-three-runtimes.md) | `three_runtimes_lab.py`, `runtime_clients.py` |

`code/runtime_clients.py` contains the streaming clients and the `llama_server()` context manager. They are reused by
Lesson 10.4 and Project P5.

## Prerequisites

You need:

- **M03** (bandwidth and why decode is memory-bound);
- **M05** (quantization formats, GGUF k-quants);
- **M06** (VRAM budgets);
- **M07** (the KV cache);
- **M08** (paged attention, continuous batching, CUDA graphs).

## Track notes

| Track | What runs |
|---|---|
| NVIDIA Windows (reference) | llama.cpp (CUDA build), Ollama, Transformers, LM Studio. vLLM, SGLang and TensorRT-LLM need Linux, so you run them in WSL2 🔒 |
| NVIDIA Linux / WSL2 | everything, including vLLM (`vllm_wsl2_setup.sh`) and the vLLM backend of P5 |
| Apple Silicon | llama.cpp (Metal), Ollama, LM Studio, MLX-LM, Transformers on `mps`. vLLM/SGLang do not apply |
| CPU only | llama.cpp, Ollama and Transformers all work, slowly; use Q4_K_M GGUFs and short outputs |

## How to run the code

From the course root, using the course venv (`~/llm-lab/venv/Scripts/python` on the reference machine). Any script
that starts a server or loads a model must run inside the lab lock. Servers the scripts start are always stopped
before the script exits.

```bash
python tools/gpu_lock_run.py python modules/09-runtimes/code/llamacpp_server_tour.py
python tools/gpu_lock_run.py python modules/09-runtimes/code/ollama_tour.py          # needs `ollama serve` running
python modules/09-runtimes/code/paged_kv_sim.py                                       # CPU only
python tools/gpu_lock_run.py python modules/09-runtimes/code/hf_generation_tour.py
python tools/gpu_lock_run.py python modules/09-runtimes/code/three_runtimes_lab.py
python -m pytest tests/test_runtimes.py -q
```

**Software and models used:**

- **Software versions on the reference machine (December 2026):**
  - llama.cpp build b12952 (CUDA), with binaries in `~/llm-lab/llama.cpp`
  - Ollama 0.40.16
  - Transformers 5.25.1
  - PyTorch 2.8
  - huggingface_hub 2.5.0
- **Models:**
  - `Qwen/Qwen2.5-0.5B-Instruct`, pinned to revision `7ae5576…`
  - The GGUF files `qwen2.5-0.5b-instruct-{fp16,q8_0,q4_k_m}.gguf` in `~/llm-lab/models/gguf`
  - Ollama's `qwen2.5:0.5b`
- **Ollama model created by this module:** Lesson 9.2 creates `course-qwen` (from `Modelfile.course-qwen`) and
  leaves it installed. Remove it with `ollama rm course-qwen` when you no longer need it.
- **Packages:** none beyond the course requirements.

**Windows findings every learner should know:**

1. Ollama runs the bundled upstream `llama-server.exe` as its inference runner, so Ollama and llama.cpp speeds
   match.
2. A Transformers static KV cache triggers `torch.compile`, which needs Triton. Triton is not available on Windows,
   so pass `disable_compile=True`.
3. If the `kernels` package is installed, Hub kernels can break a CUDA `device_map`. Pass `use_kernels=False`.
4. Creating a new `httpx.Client` costs about 0.4–0.6 s on Windows. Create the client once, outside the timed region,
   or that cost ends up inside your TTFT numbers.

## Checkpoint

You are done when you can do these four things without notes:

1. Write the `llama-server` command for a 7B Q4_K_M model serving 4 users with 8k context each on a 12 GiB GPU, and
   justify each flag.
2. Explain why Ollama and llama.cpp give the same decode speed on one stream but behave very differently at
   concurrency 4.
3. Name four settings that must match before two runtimes can be compared fairly.
4. Explain from Lesson 9.6's data why llama.cpp Q8_0 agrees with fp32 Transformers better than bf16 Transformers
   does.

## References

- llama.cpp: https://github.com/ggml-org/llama.cpp (server README, `llama-bench`)
- Ollama docs: https://github.com/ollama/ollama/tree/main/docs (API, Modelfile, FAQ/env vars)
- vLLM docs: https://docs.vllm.ai; Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention*,
  arXiv 2309.06180
- Transformers generation and caching: https://huggingface.co/docs/transformers/main/en/generation_strategies,
  https://huggingface.co/docs/transformers/main/en/kv_cache
- Each lesson has its own reference list.

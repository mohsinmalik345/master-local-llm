# Module 10 — Loading models

This module covers what happens between "I want model X" and "model X is ready to generate". It looks at the file
formats a model is distributed in, how files are downloaded and cached, how weights are placed across GPU, CPU and
disk, and how loading differs between runtimes. It ends with a guide for choosing a model, a quantization and an
engine.

## Learning objectives

By the end of the module you can:

- read a model repository: config files, tokenizer files, safetensors vs pickle (`weights_only`), GGUF metadata;
- explain why `trust_remote_code` is a security decision;
- use the Hugging Face cache, the `hf` CLI, revision pinning and offline mode;
- place a model with `device_map` and `max_memory`, offload to CPU or disk and predict the cost, and read and write
  sharded checkpoints;
- tell offload apart from tensor and pipeline parallelism;
- load one model four ways and choose a model, quantization and engine for given hardware.

## Lessons

| # | Lesson | Key code |
|---|---|---|
| 10.1 | [Model repositories & file formats](01-repositories-and-formats.md) | `inspect_model_files.py`, `pickle_safety_demo.py` |
| 10.2 | [Downloading, caching, revisions](02-downloading-caching-revisions.md) | `hf_cache_tour.py` |
| 10.3 | [Device maps, offloading, sharding](03-device-maps-offloading-sharding.md) | `device_map_demo.py` |
| 10.4 | [Lab: four ways to load a model](04-lab-four-ways.md) | `four_ways.py`, `choose_stack.py` |

## Prerequisites

- M05: quantization formats
- M06: VRAM formulas, `llmlab.vram`
- M09: the runtimes; Lesson 10.4 reuses `modules/09-runtimes/code/runtime_clients.py`

## Track notes

| Track | What runs |
|---|---|
| NVIDIA Windows (reference) | everything except vLLM |
| NVIDIA Linux / WSL2 | everything; vLLM is the fourth way in Lesson 10.4 🔒 |
| Apple Silicon | 10.1 and 10.2 fully; 10.3 with `mps`; Lesson 10.4 with Transformers, llama.cpp and Ollama |
| CPU only | 10.1, 10.2, `choose_stack.py`; 10.3 disk offload and sharding |

## How to run

```bash
python modules/10-loading-models/code/inspect_model_files.py
python modules/10-loading-models/code/pickle_safety_demo.py
python modules/10-loading-models/code/hf_cache_tour.py
python tools/gpu_lock_run.py python modules/10-loading-models/code/device_map_demo.py
python tools/gpu_lock_run.py python modules/10-loading-models/code/four_ways.py
python modules/10-loading-models/code/choose_stack.py --model Llama-3.1-8B --vram 6
python -m pytest tests/test_runtimes.py -q
```

The examples use `Qwen/Qwen2.5-0.5B-Instruct`, pinned to revision `7ae5576…`, and the GGUFs in
`~/llm-lab/models/gguf`. Two things to know:

- `device_map_demo.py` writes a temporary sharded copy to `~/llm-lab/tmp` and deletes it afterwards.
- No packages are needed beyond the course requirements. On Windows, pass `use_kernels=False` when using a CUDA
  `device_map` if the `kernels` package is installed.

## Checkpoint

You are done when you can do these four things:

1. Explain why `torch.load(weights_only=False)` on an untrusted file is code execution.
2. Pin a model to a commit hash and load it with `HF_HUB_OFFLINE=1`.
3. Predict roughly how much slower decode becomes when half the layers are offloaded to the CPU, and why llama.cpp
   offload behaves differently.
4. Pick a format and engine for an 8B model on a 6 GiB laptop GPU, and for 8 users on a 24 GiB Linux server.

## References

- safetensors: https://huggingface.co/docs/safetensors
- GGUF spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- Hub cache and CLI: https://huggingface.co/docs/huggingface_hub/guides/manage-cache
- Accelerate big-model inference: https://huggingface.co/docs/accelerate/usage_guides/big_modeling

# Lesson 9.5 — Other ecosystems

> **Track notes:** Mostly a reading and decision lesson. The probe script runs everywhere. ExLlamaV3/TabbyAPI:
> NVIDIA on Linux or Windows. SGLang, TensorRT-LLM: Linux/WSL2 + NVIDIA (SGLang also AMD and others).
> MLX: Apple Silicon only. LM Studio: Windows/macOS/Linux desktop. MLC LLM: everywhere including phones and
> browsers. Nothing in this lesson except the probe and LM Studio's CLI help was run on the reference machine; every
> status claim is dated **as of 2026-12-04** with its source. **Prerequisites:** 9.1–9.4. **Effort:** 2 h.

## 1. Learning objectives

1. Place every major inference engine on a map: who it is for, what hardware, what weight formats.
2. Explain the distinctive technique of each (EXL3 quantization, RadixAttention, TensorRT engines, unified memory
   on Apple, compiler-based portability).
3. Know the current maintenance status of each project — and why that matters before you build on it.
4. Choose an engine from requirements using the comparison tables, and justify the choice with numbers.

## 2. Conceptual explanation

An inference engine is three things: **kernels** (how a matmul or attention runs on given hardware and number
format), a **memory manager** (weights, KV cache), and a **scheduler/front end** (batching, API). Engines differ
in which of these they optimize and for which hardware:

```
                    one user, any hardware ◄──────────────────────────► many users, datacenter GPUs
 Apple only:   MLX / mlx-lm, LM Studio (MLX engine)
 Desktop app:  LM Studio, Ollama, Jan
 Portable:     llama.cpp ──────── MLC LLM (compiler; phones, browsers, Vulkan, Metal, CUDA)
 NVIDIA local: ExLlamaV3 + TabbyAPI
 Servers:                                   vLLM ── SGLang ── TensorRT-LLM (+ Triton / Dynamo)
 Library:      Transformers (reference, research, fine-tuning)          TGI (maintenance mode)
```

### 2.1 ExLlamaV2 → ExLlamaV3 (turboderp)

A CUDA inference library for consumer NVIDIA GPUs built around its own quantization formats. **ExLlamaV2** and its
**EXL2** format (mixed 2–8-bit per layer, chosen by measuring each layer's error on calibration data, any average
bit rate such as 4.65 bpw) were the go-to for single-GPU quality-per-byte in 2023–24. As of December 2026 the
ExLlamaV2 repository says *"This project is archived for now. Development continues on ExLlamaV3."*
**ExLlamaV3** introduces **EXL3**, "a streamlined variant of QTIP" (trellis-coded quantization from Cornell RelaxML),
which holds quality better than EXL2/GPTQ at very low rates (2–3 bpw). Its README lists tensor and expert
parallelism, continuous batching, speculative decoding, 2–8-bit KV-cache quantization and CPU offload for large
MoE models; it runs on Linux and Windows with CUDA (PyTorch with CUDA ≥ 12.4). **TabbyAPI** is its official
OpenAI-compatible server. Choose it when you have one or two NVIDIA GPUs and want the best quality for a model that
*just* fits.

### 2.2 SGLang

A serving engine from LMSYS (the Chatbot Arena team), comparable to vLLM in scope (OpenAI API, continuous
batching, paged KV, tensor/pipeline/expert/data parallelism, FP8/INT4/FP4 quantization) and often faster on
workloads with shared prefixes. Its signature is **RadixAttention**: all cached KV is kept in a radix tree keyed by
token sequences, so any request reusing any prefix — multi-turn chats, few-shot templates, agent loops, tree
search — finds it automatically, with LRU eviction. It also has a structured-generation front-end language and fast
constrained decoding. Latest release when checked: **v0.5.23** (GitHub releases, November 2026). Linux; NVIDIA, AMD
and other accelerators; no native Windows. Default port 30000.

### 2.3 TensorRT-LLM (NVIDIA)

NVIDIA's engine: hand-tuned CUDA kernels, in-flight (continuous) batching, paged KV, FP8/FP4 (NVFP4 on Blackwell),
INT4 AWQ, speculative decoding, multi-GPU/multi-node. Originally it compiled each model into a GPU-specific
**TensorRT engine** (a build step per model × GPU × max batch/sequence shape); current releases center on a
**PyTorch-based runtime** with the TensorRT path still available. It serves with `trtllm-serve` (OpenAI-compatible)
or behind NVIDIA's Triton Inference Server / Dynamo. Latest stable when checked: **v1.3.0** (GitHub releases,
November 2026; v1.4.0rc5 pre-release on 2026-12-02). Choose it for maximum throughput per dollar on NVIDIA
datacenter GPUs when you can afford the operational complexity. Linux (containers recommended).

### 2.4 MLX and mlx-lm (Apple)

**MLX** is Apple's array framework for Apple Silicon; **mlx-lm** runs and fine-tunes LLMs on it
(`mlx_lm.generate`, `mlx_lm.server`, `mlx_lm.convert -q` to quantize, LoRA training). The key hardware fact is
**unified memory**: CPU and GPU share one LPDDR pool (up to 128–512 GB on Max/Ultra chips) at 120–800 GB/s, so
"does it fit in VRAM" becomes "does it fit in RAM minus the OS". There is no offloading cliff — but bandwidth is
lower than a discrete datacenter GPU's, so decode speed follows bandwidth ÷ model bytes as always. MLX models are
safetensors with MLX-specific 2–8-bit group quantization (`mlx-community/*` on the Hub). Ollama (2026) and LM Studio
both use MLX as their Apple engine for supported models.

### 2.5 LM Studio

A desktop application (closed-source app, open-source CLI and SDKs) for discovering, downloading and chatting with
models, plus an OpenAI-compatible local server on port **1234**. Its engines are llama.cpp (GGUF, all platforms) and
MLX (Apple). The `lms` CLI is installed on the reference machine (`~/.lmstudio/bin/lms`); its help (verified here)
shows the workflow:

```
lms get <model>                    # search/download            lms ls          # models on disk
lms load <model> --gpu max|0.5|off -c 8192 --parallel 4 --ttl 600 --estimate-only
lms ps / lms unload                # loaded models              lms server start|stop|status [--port] [--bind]
lms runtime ls|select|update       # installed engines (llama.cpp CUDA/Vulkan/CPU builds, MLX)
```

`lms load --gpu` takes an *offload ratio* (`max`, `off` or 0–1) — llama.cpp's `-ngl` expressed as a fraction —
and `--estimate-only` prints the memory estimate without loading. Good for: non-programmers, model shopping,
quick A/B of quants. Limits: desktop-oriented, single-node, closed-source core.

> Note from running the probe: invoking `lms` wakes LM Studio's background service, which on this machine also
> started its local server on :1234 (no model loaded). Remember that `lms` commands can have side effects.

### 2.6 MLC LLM

A **compiler** approach (Apache TVM): a model is compiled ahead of time into optimized kernels for a target —
CUDA, ROCm, Vulkan, Metal, OpenCL, WebGPU (WebLLM runs models in the browser), Android and iOS. Its niche is
deployment where nothing else runs: phones, browsers, unusual GPUs. Status caveat: the GitHub repository's release
page lists no releases and its activity could not be confirmed as of 2026-12-04 — check recent commits before
building on it.

### 2.7 Hugging Face TGI — maintenance mode

Text Generation Inference was Hugging Face's production server (Rust router + Python model servers, continuous
batching, FlashAttention, paged KV). Its README now states: *"text-generation-inference is now in maintenance
mode. Going forward, we will accept pull requests for minor bug fixes, documentation improvements and lightweight
maintenance tasks."* It recommends vLLM, SGLang, or local engines such as llama.cpp and MLX instead (secondary
sources date the change to December 2025). Do not start new deployments on TGI; existing ones keep working.

### 2.8 Archived/superseded quantization tooling (context for 2.1–2.4)

AutoGPTQ (last release 0.7.1) and AutoAWQ (last release 0.2.9) are archived; **GPTQModel** (GPTQ) and
**llm-compressor** (AWQ, W8A8, FP8, NVFP4 — vLLM's `compressed-tensors` format) replace them (Module 5).

## 3. Internal mechanics — the distinctive ideas

| Engine | Distinctive mechanism | What it buys |
|---|---|---|
| llama.cpp | ggml backends + GGUF k-/i-quants, per-layer CPU/GPU split | runs anywhere; big models on small machines |
| Ollama | Go scheduler/model manager over llama-server (+ MLX on Apple) | zero-config UX, model swapping |
| vLLM | PagedAttention, V1 scheduler, chunked prefill | throughput under concurrency |
| SGLang | RadixAttention (prefix tree cache), fast constrained decoding | prefix-heavy and agentic workloads |
| TensorRT-LLM | NVIDIA-tuned kernels, FP8/FP4, in-flight batching | peak throughput on NVIDIA datacenter GPUs |
| ExLlamaV3 | EXL3 (QTIP-style trellis quantization) | quality at 2–4 bpw on consumer NVIDIA |
| MLX | unified-memory arrays on Apple GPU | large models on Macs, no offload cliff |
| MLC LLM | ahead-of-time compilation (TVM) | phones, browsers, exotic GPUs |
| Transformers | reference PyTorch code, every model | correctness, research, training |

**RadixAttention vs vLLM prefix caching.** Both reuse KV for repeated prefixes. vLLM hashes fixed-size blocks
(a match must cover whole 16-token blocks from the start); SGLang keeps a token-level radix tree and an LRU policy
over its nodes, plus a scheduler that orders queued requests to maximize cache hits. On chat or agent traffic with
long shared histories, hit rates — and hence prefill savings — can differ substantially.

## 4. Mathematics — choosing by bytes

The same two equations decide every engine choice on a given machine (Lessons 3.4, 6.x):

```
fits:    W(format) + KV(context, concurrency, kv_dtype) + overhead ≤ memory budget
speed:   decode tok/s per user ≲ η · bandwidth / (bytes read per token)
```

Worked example — **Llama-3.1-8B on three machines**, 8K context, one user:

| Machine | Engine + format | W | KV (f16, 8K) | Fits? | Decode ceiling | Expect (η≈0.7) |
|---|---|---:|---:|---|---:|---:|
| RTX 1000 Ada 6 GiB (134 GB/s) | llama.cpp Q4_K_M, partial offload | 4.6 GiB | 1.0 GiB | barely (needs ~0.6 GiB more) → ~85 % on GPU | — | ~15–20 tok/s |
| RTX 4090 24 GiB (1008 GB/s) | ExLlamaV3 4.0 bpw | 4.0 GiB | 1.0 GiB (or 0.25 GiB at 4-bit KV) | yes | ~200 tok/s | ~140 tok/s |
| MacBook M3 Max 64 GB (400 GB/s) | MLX 4-bit | 4.5 GiB | 1.0 GiB | yes | ~85 tok/s | ~60 tok/s |
| H100 80 GB (3350 GB/s), 64 users | vLLM FP8 | 8.0 GiB | 64 × 1.0 GiB = 64 GiB | yes | per user lower; aggregate thousands of tok/s | — |

(*Heuristic* η; real values in Module 13.) The table shows why "which engine is fastest" has no single answer: the
format determines bytes, the hardware determines bandwidth, and the scheduler determines how many users share one
weight read.

## 5. Practical implementation

### 5.1 What is on this machine?

[`code/ecosystem_probe.py`](code/ecosystem_probe.py) checks binaries, Python packages and default ports.

```bash
~/llm-lab/venv/Scripts/python modules/09-runtimes/code/ecosystem_probe.py
```

Output on the reference machine:

```
OS: Windows 10 | Python 3.11.9

Native binaries
  llama.cpp      : C:\Users\<you>\llm-lab\llama.cpp\llama-server.exe  [version: 1.1.0-dev (build 12952, commit 445d5f041)]
  ollama CLI     : C:\Users\<you>\AppData\Local\Programs\Ollama\ollama.EXE  [ollama version is 0.40.16]
  LM Studio lms  : C:\Users\<you>\.lmstudio\bin\lms.EXE
  docker         : C:\Program Files\Docker\Docker\resources\bin\docker.EXE
  wsl            : C:\WINDOWS\system32\wsl.EXE
  nvidia-smi     : C:\WINDOWS\system32\nvidia-smi.EXE

Python packages in this interpreter
  Hugging Face Transformers  5.25.1
  vLLM                       -
  SGLang                     -
  TensorRT-LLM               -
  ExLlamaV2                  -
  ExLlamaV3                  -
  MLX-LM                     -
  MLC LLM                    -
  llama-cpp-python           -
  TGI client                 -

Servers listening on their default ports
  Ollama (:11434)                      HTTP 200
  LM Studio server (:1234)             not running
  vLLM / SGLang-style server (:8000)   not running
  SGLang default (:30000)              not running
  llama-server b12952 default (:9931)  not running
```

(`platform.release()` reports "10" on Windows 11 — the kernel version string is still 10.0.26100.)

### 5.2 🔒 Trying the others (commands for later; not run here)

All expose an OpenAI-compatible endpoint, so Project P5's `openai_chat_stream()` can benchmark any of them by URL.

```bash
# SGLang (Linux/WSL2, NVIDIA) -- from the SGLang docs
pip install "sglang[all]"
python -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct --port 30000 --mem-fraction-static 0.7

# ExLlamaV3 via TabbyAPI (Linux/Windows, NVIDIA): clone theroyallab/tabbyAPI, run its start script,
# put an EXL3 model (e.g. from turboderp's Hub repos) in models/, set it in config.yml; serves on :5000

# MLX (Apple Silicon)
pip install mlx-lm
mlx_lm.generate --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --prompt "Hello" --max-tokens 64
mlx_lm.server --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --port 8080

# LM Studio (any desktop OS) -- downloads ~400 MB; not done on the reference machine
lms get qwen2.5-0.5b-instruct     # choose a GGUF quant
lms load qwen2.5-0.5b-instruct --gpu max -c 4096
lms server start --port 1234
```

The flag names for SGLang/TabbyAPI/MLX come from their READMEs as of 2026-12-04 and are unverified-here; confirm
with `--help` after installing.

## 6. Performance implications — comparison tables

**Table 1 — purpose and platform**

| Engine | Best use case | Hardware | OS | Multi-user serving | Ease of deployment |
|---|---|---|---|---|---|
| llama.cpp (llama-server) | local apps, edge, CPU+GPU split, small servers | CPU, NVIDIA, AMD, Intel, Apple, mobile | all | yes (slots, continuous batching); modest scale | single binary ★★★★★ |
| Ollama | developer laptops, prototypes, internal tools | same as llama.cpp (+MLX on Mac) | all | limited (`OLLAMA_NUM_PARALLEL`, default 1) | ★★★★★ |
| LM Studio | GUI exploration, non-programmers | same as llama.cpp + MLX | Win/macOS/Linux desktop | limited | ★★★★★ (GUI) |
| vLLM | production APIs, many concurrent users | NVIDIA ≥ CC 7.5, AMD, Intel XPU, TPU | Linux | ★★★★★ | pip/Docker ★★★ |
| SGLang | production, prefix-heavy/agentic/structured output | NVIDIA, AMD, others | Linux | ★★★★★ | pip/Docker ★★★ |
| TensorRT-LLM | max throughput on NVIDIA datacenter | NVIDIA (Ampere+; best Hopper/Blackwell) | Linux | ★★★★★ | containers, build steps ★★ |
| ExLlamaV3 (+TabbyAPI) | best quality-per-GiB on 1–2 consumer NVIDIA GPUs | NVIDIA | Linux, Windows | moderate | ★★★ |
| MLX / mlx-lm | Macs, including very large models | Apple Silicon | macOS | light | ★★★★ |
| MLC LLM | phones, browsers, Vulkan devices | almost anything (compiled) | all + Android/iOS/Web | light | compile step ★★ |
| Transformers | research, evaluation, fine-tuning, reference | anything PyTorch supports | all | `transformers serve` (dev) | ★★★★ |
| TGI | existing deployments only (maintenance mode) | NVIDIA, AMD, Gaudi | Linux | ★★★★ | Docker ★★★ |

**Table 2 — formats and quantization**

| Engine | Weight formats | Weight quantization | KV-cache quantization |
|---|---|---|---|
| llama.cpp / Ollama / LM Studio | GGUF | Q2_K…Q8_0, IQ1–IQ4, TQ, MXFP4 | q8_0, q4_0, q4_1, q5_x, iq4_nl, f8_e4m3 (`-ctk/-ctv`) |
| vLLM | HF safetensors (+ GGUF experimental) | FP8, AWQ, GPTQ (Marlin), compressed-tensors (W4A16, W8A8, NVFP4), bitsandbytes, MXFP4 | fp8 and newer schemes (`--kv-cache-dtype`) |
| SGLang | HF safetensors (+ GGUF) | FP8, AWQ, GPTQ, compressed-tensors, FP4 | fp8 |
| TensorRT-LLM | HF checkpoints → TRT-LLM checkpoints | FP8, NVFP4, INT4 AWQ, INT8 SmoothQuant | fp8, int8 |
| ExLlamaV3 | EXL3 | 1.x–8 bpw, any fractional rate | 2–8-bit |
| MLX | MLX safetensors | 2/3/4/6/8-bit group quant | quantized KV (mlx-lm option) |
| MLC LLM | compiled MLC weights | q4f16, q4f32, q3f16, … | — |
| Transformers | safetensors (reads GGUF by dequantizing) | bnb, GPTQ, AWQ, HQQ, Quanto, torchao, FP8, … | quanto/HQQ quantized cache |

**Table 3 — memory efficiency and speed (qualitative, single node)**

| Engine | Memory efficiency | Batch-1 decode speed | Throughput at high concurrency |
|---|---|---|---|
| llama.cpp | ★★★★★ (low-bit GGUF, mmap, CPU offload) | ★★★★ | ★★★ |
| Ollama | same as llama.cpp | ★★★★ | ★★ (default 1 parallel) |
| vLLM | ★★★★ (paged KV, but pre-allocates; little offload) | ★★★ | ★★★★★ |
| SGLang | ★★★★ | ★★★ | ★★★★★ |
| TensorRT-LLM | ★★★★ (FP8/FP4) | ★★★★ | ★★★★★ |
| ExLlamaV3 | ★★★★★ (EXL3 at 2–4 bpw) | ★★★★★ on NVIDIA | ★★★ |
| MLX | ★★★★ (unified memory) | ★★★★ on Apple | ★★ |
| Transformers | ★★ (16-bit unless quantized) | ★★ (launch-bound, Lesson 9.4) | ★★ (`generate_batch` helps) |

Stars are the author's *qualitative judgment* from the measurements in this module and published benchmarks;
measure your own workload with Project P5 before deciding.

## 7. Experiments

1. Run `ecosystem_probe.py` on every machine you have access to and make a table of what each could run.
2. 🔒 (WSL2) Install SGLang and vLLM side by side in separate venvs; run P5 against both with a shared
   2,000-token system prompt and concurrency 8. Which wins and why?
3. LM Studio: `lms load <a model you already have> --estimate-only` for three context lengths; compare the estimate
   with `llmlab.vram.estimate()` for the same model.
4. 🔒 (Apple) mlx-lm vs llama.cpp Metal on the same 4-bit model: decode tok/s and memory.

## 8. Common mistakes

- Choosing by headline benchmarks measured on hardware and concurrency unlike yours.
- Building on an archived or maintenance-mode project (ExLlamaV2, TGI, AutoGPTQ/AutoAWQ) for new work.
- Assuming formats are portable: EXL3, GGUF, MLX and TRT engines are not interchangeable; keep the original
  safetensors and re-quantize per engine.
- Comparing engines at different quantization levels and calling it an engine comparison.
- Forgetting side effects of desktop tools' CLIs (services, servers, background downloads).

## 9. Best practices

- Decide by requirements: OS/hardware → formats available → users/concurrency → operations budget.
- Keep the engine behind an OpenAI-compatible API so you can swap it (all engines here offer one).
- Re-check project status (releases page, last commit, README banners) when choosing, and date your decision.
- Benchmark the 2–3 finalists with the same harness, prompts, quantization class and concurrency (P5).

## 10. Knowledge checks

1. What does RadixAttention do that block-hash prefix caching does not?
2. Why can a Mac with 64 GB unified memory run a 40 GB model that a PC with a 24 GB GPU cannot run fast?
3. Which two projects replaced AutoGPTQ and AutoAWQ, and which vLLM format does one of them write?
4. A team needs an API for 200 concurrent chat users on 2× H100. Which engines are candidates, and which would you
   exclude?
5. *Exercise:* add LM Studio (`http://127.0.0.1:1234`, OpenAI API) as a backend in P5's `config.json`/`bench.py`
   (hint: reuse the vLLM branch with a different URL and model name).

<details>
<summary>Answers</summary>

1. It keeps cached KV in a token-level radix tree, so any shared prefix (not only whole aligned blocks from a
   previous identical prefix) is found, evicts by LRU over tree nodes, and schedules requests to maximize reuse.
2. Unified memory lets the GPU address almost all 64 GB at ~400 GB/s; on the PC, 16+ GB would have to stay in
   system RAM and be processed by the CPU (or streamed over PCIe), so decode drops to CPU-bandwidth speed.
3. GPTQModel (GPTQ) and llm-compressor (AWQ, W8A8, FP8, NVFP4), which writes vLLM's `compressed-tensors` format.
4. Candidates: vLLM, SGLang, TensorRT-LLM (tensor parallel 2, FP8). Exclude Ollama/LM Studio (single-stream
   defaults, no auth/metrics), Transformers' dev server, TGI for a *new* deployment (maintenance mode), MLX
   (Apple only), ExLlamaV3 (consumer-oriented).
5. Add `"lmstudio": {"url": "http://127.0.0.1:1234", "model": "<loaded model id>"}` and an `elif name ==
   "lmstudio":` branch identical to the vLLM one; LM Studio's model id is shown by `lms ps`.

</details>

## References

(All read 2026-12-04.)

- ExLlamaV2 (archived notice): https://github.com/turboderp-org/exllamav2 ; ExLlamaV3: https://github.com/turboderp-org/exllamav3 ;
  TabbyAPI: https://github.com/theroyallab/tabbyAPI ; QTIP paper: https://arxiv.org/abs/2406.11235
- SGLang: https://github.com/sgl-project/sglang (releases) ; Zheng et al., "SGLang: Efficient Execution of
  Structured Language Model Programs": https://arxiv.org/abs/2312.07104
- TensorRT-LLM: https://github.com/NVIDIA/TensorRT-LLM (releases)
- MLX: https://github.com/ml-explore/mlx ; mlx-lm: https://github.com/ml-explore/mlx-lm
- LM Studio CLI: https://lmstudio.ai/docs/cli ; `lms --help` on the reference machine
- MLC LLM: https://github.com/mlc-ai/mlc-llm
- TGI maintenance notice: https://github.com/huggingface/text-generation-inference (README) ;
  https://huggingface.co/docs/text-generation-inference/index
- GPTQModel: https://github.com/ModelCloud/GPTQModel ; llm-compressor: https://github.com/vllm-project/llm-compressor

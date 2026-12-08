# Lesson 9.1 — llama.cpp

> **Track notes:** Runs on every track. NVIDIA Windows (reference machine): prebuilt CUDA release zip, as used
> here. NVIDIA Linux / WSL2: prebuilt `ubuntu-x64-cuda` zip or build with `cmake -B build -DGGML_CUDA=ON`.
> Apple Silicon: the Metal backend is on by default (`brew install llama.cpp` or the macOS release zip).
> CPU-only: use `-ngl 0` (or the CPU-only build) and expect roughly 5–10× slower decode than a mid-range GPU.
> AMD/Intel GPUs: Vulkan, HIP (ROCm) or SYCL builds. **Prerequisites:** 3.4 (why decode is bandwidth-bound),
> 5.5 (GGUF quant types), 7.4 (KV cache in real engines), 8.2 (continuous batching). **Effort:** 3–4 h.

## 1. Learning objectives

After this lesson you can:

1. Describe llama.cpp's layers — the **ggml** tensor library, **backends**, the **GGUF** file, `libllama`, and
   the tools (`llama-cli`, `llama-server`, `llama-bench`, `llama-quantize`, …) — and say which one does what.
2. Read a GGUF file's metadata and tensor table and predict from it the weight memory and the decode-speed
   ceiling.
3. Choose `-ngl`, `-c`, `-b`, `-ub`, `-ctk/-ctv`, `-fa`, `-t` and `-np` deliberately, and predict what each does to
   VRAM, prompt speed and decode speed.
4. Run `llama-server`, use its OpenAI-compatible API, and monitor it through `/health`, `/slots` and `/metrics`.
5. Benchmark llama.cpp correctly with `llama-bench` and explain the numbers.

Every flag in this lesson was checked against `llama-server --help` of the installed build **b12952**
(commit `445d5f041`). llama.cpp moves fast — flags get renamed and defaults change every few weeks — so treat
`--help` of *your* build as the source of truth.

## 2. Conceptual explanation

**llama.cpp** is an inference engine for large language models written in C/C++ with no Python dependency at
run time. It started in March 2023 as a weekend port of Meta's LLaMA to plain C++ so it could run on a MacBook
CPU; it is now the engine underneath much of local AI: Ollama bundles it, LM Studio ships it as one of its two
engines, and `llama-cpp-python`, `koboldcpp`, Jan and many desktop apps wrap it.

Its design goals explain almost every decision you will meet:

| Goal | Consequence |
|---|---|
| Run anywhere, with no dependencies | Own tensor library (ggml), own file format (GGUF), own tokenizer implementation; static binaries |
| Run big models on small machines | First-class low-bit quantization (1.5–8 bits), memory-mapped weights, CPU+GPU split by layer |
| Single user first | Batch-1 decode latency is optimized first; multi-user serving (slots, continuous batching) was added later |
| Fast iteration | New model architectures land in days; flags and defaults change often |

### The layers

```
 your app / curl / OpenAI SDK                     llama-cli   llama-bench   llama-quantize   llama-perplexity
            │ HTTP (OpenAI-compatible + native)        │            │              │                │
      ┌─────▼──────────────┐                           │            │              │                │
      │   llama-server     │  slots, continuous batching, prompt cache, chat templates (Jinja), metrics
      └─────┬──────────────┘                           │            │              │                │
            └──────────────────────┬───────────────────┴────────────┴──────────────┴────────────────┘
                          ┌────────▼─────────┐
                          │     libllama     │  model architectures, tokenizer, KV cache, sampling, batching
                          └────────┬─────────┘
                          ┌────────▼─────────┐
                          │       ggml       │  tensors, compute graph, quant types, backend scheduler
                          └──┬─────┬─────┬───┘
                     CPU backend  CUDA  Metal  Vulkan  HIP  SYCL  RPC ...   (one DLL / .so per backend)
                             │
                ggml-cpu-{haswell, alderlake, zen4, ...}.dll  (one build per instruction-set level)
```

- **ggml** ("Georgi Gerganov Machine Learning") is a small tensor library: tensors, about a hundred operations
  (matmul, RMS norm, RoPE, softmax, flash attention, …), the quantized block types (Q4_0, Q4_K, Q8_0, IQ4_XS, …)
  and a **backend** abstraction. You describe a forward pass as a *compute graph*; ggml schedules each node onto
  a backend and runs it.
- A **backend** is an implementation of ggml's operations for one kind of hardware. On the reference machine the
  release zip contains `ggml-cuda.dll` (NVIDIA), `ggml-rpc.dll` (send work to another machine over the network)
  and fourteen `ggml-cpu-*.dll` files. At start-up ggml loads every backend it finds and picks the CPU variant
  that matches your processor's instruction set. The log line
  `loaded CPU backend from ...\ggml-cpu-alderlake.dll` says the Core Ultra 7 165H got the AVX2/AVX-VNNI build.
- **libllama** knows model architectures (Llama, Qwen2/3, Gemma, Mistral, DeepSeek, gpt-oss, …), turns a GGUF
  file into a ggml graph, owns the KV cache and the samplers, and tokenizes text.
- **Tools** are thin programs on top of libllama. The ones you will use in this course:

| Tool | What it does | Used in |
|---|---|---|
| `llama-cli` | Interactive chat / one-shot generation in the terminal | this lesson |
| `llama-server` | HTTP server: OpenAI-compatible API, built-in web chat UI, slots, metrics | 9.1, 9.6, P5, M15 |
| `llama-bench` | Repeatable prompt-processing (`pp`) and text-generation (`tg`) speed tests | 9.1, M13 |
| `llama-quantize` | Convert a GGUF to another quant type | M05 |
| `llama-perplexity` / `llama-imatrix` | Measure quality; compute the importance matrix for IQ/K quants | M05, M12 |
| `llama-gguf-split` | Split / merge multi-file GGUFs | M10 |
| `llama-tokenize` | Show how a string tokenizes | M01 |
| `llama-fit-params` | Report what `--fit` would choose for your hardware | this lesson |

### GGUF in one paragraph

**GGUF** ("GGML Universal File") is a single binary file holding *everything* needed to run a model: the
architecture hyper-parameters, the tokenizer (vocabulary, merges, special-token IDs), the chat template, and
every weight tensor in its quantized block format. That is why `llama-server -m model.gguf` needs no other file,
unlike a Hugging Face repo where `config.json`, `tokenizer.json`, `tokenizer_config.json` and `*.safetensors`
must all agree. Lesson 10.1 dissects the format byte by byte; Lesson 5.5 explains the quant types.

### Backends you will meet

| Backend | Hardware | Build switch | Notes |
|---|---|---|---|
| CPU | x86 (AVX2/AVX-512/AMX), ARM (NEON, SVE) | always | Uses all cores; weights are *repacked* into SIMD-friendly layouts at load (`--repack`, default on) |
| CUDA | NVIDIA (Maxwell → Blackwell) | `GGML_CUDA=ON` | Custom quantized matmul kernels (MMQ), cuBLAS for large batches, CUDA graphs for decode, FlashAttention kernels |
| Metal | Apple Silicon | on by default on macOS | Unified memory: "offloading" costs no copy, so `-ngl` mostly selects which processor computes |
| Vulkan | NVIDIA, AMD, Intel, mobile GPUs | `GGML_VULKAN=ON` | One portable binary for any GPU; usually somewhat slower than CUDA on NVIDIA |
| HIP | AMD (ROCm) | `GGML_HIP=ON` | The CUDA code compiled for AMD |
| SYCL | Intel Arc / iGPU | `GGML_SYCL=ON` | oneAPI |
| RPC | any backend on another machine | `GGML_RPC=ON` | `ggml-rpc-server` on the remote host, `--rpc host:port` locally; latency-bound |

The reference laptop also has an Intel Arc iGPU. llama.cpp's CUDA build ignores it; Ollama's log shows it saw it
through Vulkan and dropped it (`dropping integrated GPU; to enable, set OLLAMA_IGPU_ENABLE=1`).

## 3. Internal mechanics

### 3.1 Loading: memory-mapping and buffers

`llama-server -m qwen2.5-0.5b-instruct-q4_k_m.gguf` does this:

1. Parses the GGUF header and metadata (architecture `qwen2`, 24 blocks, 14 heads, 2 KV heads, …).
2. **Memory-maps** the file (`-lm/--load-mode auto` = mmap): the OS maps the file into the process's address
   space without reading it. Pages are read from disk only when touched, and they live in the OS page cache, so a
   second start of the same model is much faster and two processes using the same file share the RAM.
3. Decides **where each tensor lives**. With `-ngl N`, the weights of N layers get a GPU buffer and are copied to
   VRAM; the rest stay in (mmapped) host memory and are computed by the CPU backend.
4. Allocates the **KV cache** (`-c` tokens × layers × 2 × `n_kv_heads` × `head_dim` × bytes per element) on the
   device of the layer it belongs to (unless `-nkvo`).
5. Allocates **compute buffers**: scratch memory for the activations of one micro-batch (`-ub` tokens). Sized
   by doing a dry run of the worst-case graph.
6. Runs a **warm-up** decode (`--warmup`, default on) so the first real request does not pay one-time costs.

### 3.2 Layer offloading (`-ngl`)

A transformer is a stack of identical blocks (Lesson 2.1). llama.cpp splits the model *by layer*: the first
layers on the CPU, the last `N` on the GPU, plus the output layer (the LM head). The hidden state — a vector of
`hidden_size` numbers per token — crosses the PCIe bus once at the boundary, which for one decode token is only
`896 × 4 B = 3.5 KiB` for our model. That is why layer offloading works at all: the expensive thing (weights)
stays put; only a tiny activation vector moves.

```
 -ngl 8 on a 24-block model (output layer counts as one more "layer": 25 in total)

  token ─► embd (CPU) ─► blk0 … blk16 (CPU, reads weights from RAM) ─► blk17 … blk23 (GPU) ─► output (GPU) ─► logits
                                                                ▲ 3.5 KiB hidden state crosses PCIe once per token
```

The output layer is part of the offload count, so `-ngl 1` offloads only the LM head, and `-ngl 24` on a 24-block
model still leaves block 0 on the CPU; you need `-ngl 25` (or `all`, or any large number like `99`) for a full
offload. In build b12952 the default is `-ngl auto` together with `--fit on`: llama.cpp measures free VRAM and
picks the largest `-ngl` and context that leave `--fit-target` (default 1024 MiB) free. Always pass an explicit
`-ngl` when you benchmark, so the configuration cannot silently change with the free memory.

`--op-offload` (default on) adds a twist: when a *large batch* (prompt processing) hits a layer whose weights
are on the CPU, ggml may copy those weights to the GPU just for that batch, because a big matmul on the GPU plus
a PCIe copy is still faster than the CPU doing it. This is why prompt processing stays fast even at `-ngl 0` in the
measurements below, while decode (batch 1) does not benefit.

### 3.3 Batches, micro-batches, threads

| Flag | Meaning | Default (b12952) |
|---|---|---|
| `-b, --batch-size` | *Logical* batch: max tokens submitted to `llama_decode` in one call (prompt chunk size) | 2048 |
| `-ub, --ubatch-size` | *Physical* micro-batch: tokens actually pushed through the graph at once; sizes the compute buffer | 512 |
| `-t, --threads` | CPU threads for generation | -1 (auto: physical cores) |
| `-tb, --threads-batch` | CPU threads for prompt processing | same as `-t` |

A 3,000-token prompt with `-b 2048 -ub 512` is submitted in two logical batches (2048 + 952) and computed as six
micro-batches. A bigger `-ub` gives the GPU bigger matmuls (higher utilization during prefill) but grows the compute
buffer linearly; a smaller `-ub` saves VRAM at the cost of prefill speed. Decode is always one token per sequence
per step, so `-b/-ub` do not affect single-user decode speed.

Threads matter only for work the CPU does. With everything on the GPU, the CPU only schedules kernels; with
`-ngl 0`, decode speed rises with threads until memory bandwidth saturates, then flattens or drops (threads fight
for the same DRAM channels and the hybrid P-/E-core layout adds stragglers). Measure it — Section 5.4.

### 3.4 The KV cache, flash attention and KV quantization

The KV cache (Module 7) is allocated up front for `-c` tokens. In build b12952 `-c 0` (the default) means *the
model's training context* — 32,768 for Qwen2.5 and 131,072 or more for many current models — capped by `--fit` if
it would not fit. Setting `-c` explicitly is the single most important VRAM decision you make with llama.cpp.

- `-ctk` / `-ctv` choose the element type of K and V: `f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl,
  q5_0, q5_1` (default `f16`). `q8_0` halves the cache with very small quality loss on most models; `q4_0`
  quarters it with measurable loss (Module 7.3).
- `-fa, --flash-attn on|off|auto` (default `auto`): fused attention kernel that never materializes the full
  score matrix (Lesson 8.1). A **quantized V cache requires flash attention**; with `-fa auto` the server enables
  it if the backend supports it.

### 3.5 Slots, continuous batching and the prompt cache (`llama-server`)

`llama-server` serves several requests at once with **slots**. A slot is one sequence's state: its position in
the KV cache, its sampler, its partial output.

- `-np, --parallel N` — number of slots (default `-1` = auto).
- With `--kv-unified` (default on when `-np` is auto) all slots share one KV pool of `-c` tokens; with a fixed
  `-np` and a non-unified cache, **`-c` is divided equally among the slots**. Our run below with `-c 4096 -np 2`
  reports `n_ctx_slot = 2048`: each user can have at most 2,048 tokens of prompt + output. Forgetting this
  division is the classic "context too long" error after enabling parallelism.
- `-cb, --cont-batching` (default on): each decode step batches *one token from every active slot* into one
  forward pass, and a new request joins the next step instead of waiting for others to finish (Lesson 8.2).
- `--cache-prompt` (default on): a slot keeps its KV cache after a request; if the next request starts with the
  same tokens (multi-turn chat, a long shared system prompt), only the new suffix is prefilled.
  `-cram, --cache-ram N` (default 8192 MiB) lets idle slots' caches be saved to host RAM.

llama.cpp's KV cache is a contiguous buffer with cells assigned to sequences — not vLLM's paged blocks — so it
cannot over-commit memory the way PagedAttention does (Lesson 9.3).

### 3.6 Sampling defaults — a trap for comparisons

`GET /props` on our server returned `temperature 0.8, top_k 40, top_p 0.95, min_p 0.05` and the sampler chain
`penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature`. If a request does not send `temperature`,
you get *sampled* output. Hugging Face uses the repo's `generation_config.json` instead (for Qwen2.5:
`temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.1`), and Ollama has its own defaults. Three runtimes,
three default samplers: Lesson 9.6 shows the effect.

## 4. Mathematics

**Symbols.** `P` = parameters; `b` = average bits per weight of the file; `L` = transformer blocks;
`H_kv` = KV heads; `d_h` = head dimension; `s_kv` = bytes per KV element; `C` = context (`-c`); `B_mem` =
memory bandwidth (bytes/s); `η` = fraction of bandwidth the kernels achieve.

**Weights.** `W = P × b / 8` bytes. Read the real number from the file (Lesson 10.1's script):

```
qwen2.5-0.5b-instruct-q4_k_m.gguf
  tensor group         params      MiB   bits/weight  types
  output.weight   136,134,656    137.9    8.50        Q8_0
  token_embd.weight 136,134,656   89.3    5.50        Q5_0
  blk.* (24)      357,897,216    235.8    5.53        Q5_0 x132, Q4_K x12, Q6_K x12, Q8_0 x12, F32 x120
  TOTAL           630,167,424    463.0    6.16
```

Two surprises worth remembering. (1) The "Q4_K_M" file averages **6.16 bits/weight**, not ~4.85: K-quants need
rows that are multiples of 256 elements, and Qwen2.5-0.5B's `hidden_size = 896` is not, so `llama-quantize` falls
back to Q5_0 (5.5 bpw) for most tensors. Names describe the *recipe*, not the result — always read the size. (2)
The tied embedding (one matrix used for input embedding and LM head, `tie_word_embeddings: true`) is stored
**twice** in this GGUF, as `token_embd` (Q5_0) and `output` (Q8_0), which is why llama-bench reports 630 M
parameters for a 494 M model.

**KV cache per token.** `kv = 2 × L × H_kv × d_h × s_kv` = `2 × 24 × 2 × 64 × 2 B = 12,288 B = 12 KiB` for f16.
At `-c 4096`: `4096 × 12 KiB = 48 MiB`. With `-ctk q8_0 -ctv q8_0` (`s_kv = 34/32 = 1.0625` bytes):
`25.5 MiB`. For an 8B Llama-3.1 (`L = 32, H_kv = 8, d_h = 128`) the same formula gives 128 KiB/token, so
`-c 32768` costs 4 GiB in f16 — more than the Q4_K_M weights of a 3B model. This is why `-c` matters.

**Decode ceiling.** Each generated token reads every weight used for that token once (Lesson 3.4). For this
file the token embedding is a *lookup* (one row, ~0.5 KiB), so the bytes per token are
`235.8 + 137.9 = 373.7 MiB = 391.9 MB`. With the reference GPU's measured copy bandwidth of 134 GB/s:

```
tok/s_max = B_mem / bytes_per_token = 134e9 / 391.9e6 ≈ 342 tok/s
```

Measured with everything on the GPU: **231–245 tok/s** across runs (tg64), i.e. `η ≈ 0.68–0.72` — typical for a model this small, where
per-token fixed costs (24 × ~10 kernel launches, sampling, the 151,936-way softmax) are a sizeable fraction of a
4 ms step. For a 7B model the same GPU's ceiling would be ~30 tok/s and `η` closer to 0.8.

**Partial offload, worked example.** If a fraction `f` of the per-token bytes is on the GPU and `1 − f` on the
CPU, a first-order model is `t_token = f·W_tok/B_gpu + (1−f)·W_tok/B_cpu + t_sync`. Take a Llama-3.1-8B Q4_K_M
(4.9 GB) on a 6 GiB GPU with `-c 8192` (1 GiB f16 KV) and ~0.8 GiB of buffers: about 4.1 GB of weights fit, so
`f ≈ 0.84`. With `B_gpu ≈ 134 GB/s`, effective `B_cpu ≈ 40 GB/s` (dual-channel LPDDR5x at ~60 % efficiency):
`t = 0.84·4.9/134 + 0.16·4.9/40 = 30.7 ms + 19.6 ms ≈ 50 ms → ~20 tok/s`, versus ~27 tok/s fully on the GPU.
Sixteen percent of the bytes on the CPU cost 40 % of the time — the slowest memory dominates. The *heuristic*
that follows: offload everything you can, and if you cannot, shrink `-c` or quantize the KV cache before you give
up layers.

## 5. Practical implementation

### 5.1 One-shot generation with `llama-cli`

```bash
# Git Bash on Windows; on Linux/macOS drop the .exe
L=~/llm-lab/llama.cpp; M=~/llm-lab/models/gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf
$L/llama-cli.exe -m $M -ngl all -c 4096 -sys "You are a concise assistant." \
    -p "Explain in two sentences what a KV cache is." -n 64 --temp 0 -st
```

`-st/--single-turn` runs one conversation turn and exits (without it `llama-cli` stays in interactive chat);
`-sys` sets the system message; the chat template comes from the GGUF metadata (`--jinja` is on by default).

### 5.2 A server tour: `llamacpp_server_tour.py`

[`code/llamacpp_server_tour.py`](code/llamacpp_server_tour.py) starts `llama-server`, waits for `/health`, calls
each endpoint, and always stops the server (the helper `llama_server()` in
[`code/runtime_clients.py`](code/runtime_clients.py) is a context manager whose `finally` terminates the
process). The command line it builds:

```
llama-server -m qwen2.5-0.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 8089 \
    -ngl all -c 4096 -np 2 -ctk f16 -ctv f16 -fa auto --metrics --no-webui
```

```bash
~/llm-lab/venv/Scripts/python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python \
    modules/09-runtimes/code/llamacpp_server_tour.py --ngl all --ctx 4096 --parallel 2
```

Output on the reference machine:

```
llama-server -ngl all -c 4096 -np 2 -ctk f16 -ctv f16 -fa auto --metrics --no-webui

GET /health -> {'status': 'ok'}
GET /props  -> total_slots: 2 | n_ctx per slot: 2048 | model: qwen2.5-0.5b-instruct-q4_k_m.gguf
               server default sampling: temperature 0.800000011920929 top_k 40 top_p 0.949999988079071 min_p 0.05000000074505806
GET /v1/models -> ['C:\\Users\\<you>\\llm-lab\\models\\gguf\\qwen2.5-0.5b-instruct-q4_k_m.gguf']

POST /v1/chat/completions -> 'A KV cache is a temporary storage device that stores frequently accessed data, such as user data, in a fast, temporary location to speed up access times.'
  usage  : {'completion_tokens': 32, 'prompt_tokens': 30, 'total_tokens': 62, 'prompt_tokens_details': {'cached_tokens': 0}}
  timings: prompt 30 tok in 372.3 ms (81 tok/s) | generated 32 tok in 192.7 ms (160.9 tok/s)

GET /slots -> [{'id': 0, 'n_ctx': 2048, 'is_processing': False}, {'id': 1, 'n_ctx': 2048, 'is_processing': False}]
GET /metrics (selected lines):
   llamacpp:prompt_tokens_total 30
   llamacpp:tokens_predicted_total 32
   llamacpp:n_tokens_max 61
   llamacpp:prompt_tokens_seconds 81.0104
   llamacpp:predicted_tokens_seconds 160.858
   llamacpp:requests_processing 0
   llamacpp:requests_deferred 0

GPU memory used (nvidia-smi): before 102.0 MiB, with server 650.0 MiB, delta 548.0 MiB
```

How to read it:

- **`n_ctx per slot: 2048`** — `-c 4096` divided by `-np 2`.
- **The answer is wrong** ("a temporary storage device … user data"). A 0.5B model at 4–6 bits is a weak
  model; it confidently confuses the transformer KV cache with a key-value store. This is a *quality* issue,
  not an engine issue: the bf16 model in Transformers gives a similar answer (Lesson 9.6).
- **Prompt 81 tok/s, decode 161 tok/s** — prompt processing should be thousands of tokens per second (see
  `llama-bench` below). The first request after start-up pays one-time costs (CUDA kernels JIT-loaded, CUDA graphs
  captured, cuBLAS handles created) inside its 372 ms. Decode at 161 tok/s over only 32 tokens includes ramp-up
  too. **Never benchmark the first request** — `llama-bench` and the course harness always warm up.
- **548 MiB on the GPU**: 463 MiB of weights (the whole file, including the token-embedding table which llama.cpp
  keeps on the CPU side for lookups but is counted in the file) + 48 MiB of f16 KV for 4,096 cells + compute
  buffers + the CUDA context's share. Section 6 reconciles this.
- The server's own log prints the same timings per request
  (`prompt eval time = 372.26 ms / 30 tokens ... eval time = 192.72 ms / 32 tokens`) and
  `graphs reused = 31`: decode steps 2…32 replayed a captured CUDA graph instead of launching ~250 kernels.

### 5.3 The HTTP API

| Endpoint | Purpose |
|---|---|
| `GET /health` | 200 `{"status":"ok"}` when the model is loaded; 503 while loading. Use it as a readiness probe |
| `GET /v1/models` | OpenAI-style model list (the id is the path or `--alias`) |
| `POST /v1/chat/completions` | OpenAI Chat Completions: `messages`, `max_tokens`, `temperature`, `top_p`, `seed`, `stream`, `stop`, `response_format`, `tools`. llama.cpp extensions: `top_k`, `min_p`, `repeat_penalty`, `cache_prompt`, `n_probs`, … and a `timings` object in the response |
| `POST /v1/completions` | Raw text completion (no chat template) |
| `POST /v1/embeddings` | Embeddings (start with `--embeddings` and an embedding model) |
| `POST /completion` | Native API: `prompt`, `n_predict`, sampler params; returns `timings` and per-token `probs` with `n_probs` |
| `POST /tokenize`, `/detokenize`, `/apply-template` | Inspect what the model sees |
| `GET /props` | Server settings: slots, context per slot, default sampling, chat template |
| `GET /slots` | Per-slot state (disable with `--no-slots` in production; it reveals prompts) |
| `GET /metrics` | Prometheus text format; only with `--metrics` |

Streaming uses **Server-Sent Events**: the body is a sequence of `data: {json}\n\n` lines ending with
`data: [DONE]`. Each chunk carries `choices[0].delta.content`. With `stream_options: {"include_usage": true}` the
last chunk carries `usage` — the course's `openai_chat_stream()` parses exactly this and is reused for vLLM, LM
Studio and Ollama's `/v1`.

Any OpenAI SDK works by changing the base URL:

```python
from openai import OpenAI                       # pip install openai
client = OpenAI(base_url="http://127.0.0.1:8089/v1", api_key="unused")
r = client.chat.completions.create(model="qwen", messages=[{"role": "user", "content": "Hi"}],
                                   max_tokens=32, temperature=0)
```

**Production switches** you should know exist (all verified in `--help`): `--api-key KEY` / `--api-key-file`
(bearer-token auth), `--ssl-key-file/--ssl-cert-file`, `--host` (default `127.0.0.1` — keep it unless you add
auth), `-to/--timeout` (default 3600 s), `--no-slots`, `--metrics`, `--threads-http`, `-a/--alias`. Note that
b12952's default `--port` is **9931**, not the 8080 that older tutorials show — another reason to always pass
`--port`. The server warns at start-up when no API key is set and CORS allows all origins.

### 5.4 Benchmarking with `llama-bench`

`llama-bench` runs `pp` (prompt processing: process `-p` tokens in one batch) and `tg` (text generation: decode
`-n` tokens one at a time) tests, repeats each `-r` times and prints mean ± standard deviation. Comma-separated
values sweep a parameter.

```bash
B=~/llm-lab/llama.cpp/llama-bench.exe; G=~/llm-lab/models/gguf
~/llm-lab/venv/Scripts/python tools/gpu_lock_run.py $B -m $G/qwen2.5-0.5b-instruct-q4_k_m.gguf     -ngl 0,1,8,16,24,25 -p 512 -n 64 -r 5
```

Output on the reference machine (columns trimmed: model `qwen2 1B Q4_K - Medium`, 462.96 MiB, 630.17 M
params, backend CUDA, build 445d5f041 (12952)):

| `-ngl` | what is on the GPU | pp512 (tok/s) | tg64 (tok/s) |
|---:|---|---:|---:|
| 0 | nothing (CPU decode) | 5765.88 ± 580.40 | 119.52 ± 5.51 |
| 1 | LM head only (138 MiB) | 6574.46 ± 520.22 | 129.45 ± 6.30 |
| 8 | LM head + 7 blocks | 5348.97 ± 2015.37 | 138.37 ± 7.14 |
| 16 | LM head + 15 blocks | 9234.92 ± 1214.02 | 178.51 ± 8.65 |
| 24 | LM head + 23 blocks | 13244.21 ± 435.18 | 225.62 ± 4.80 |
| 25 | everything | 13958.62 ± 558.12 | 230.86 ± 5.74 |

What it shows:

- **Decode (tg64) is what offloading buys**: 119.5 tok/s all-CPU → 230.9 tok/s fully offloaded (1.9×). For this
  tiny model the CPU is respectable — 374 MiB per token at 119.5 tok/s is an effective ~47 GB/s from the laptop's
  LPDDR5x. For a 7B model the CPU would deliver ~10 tok/s and the gap to the GPU grows (Section 4).
- **`-ngl 24` is not "all"**: one block stays on the CPU (225.6 vs 230.9). Use `all`/`99`.
- **Prompt processing at `-ngl 0` is still ~5,800 tok/s** — that is `--op-offload` copying CPU weights to the GPU
  for big batches. A CPU-only build would show a few hundred tok/s here.
- **Noise is real.** An earlier identical sweep (`-r 3`) on the same machine measured only **29.65 ± 8.25 tok/s**
  at `-ngl 0`, while another course author's CPU-heavy job was running (CPU work is not covered by the GPU lock).
  GPU-resident configurations were barely affected (245 vs 231 tok/s at full offload). On a laptop, clocks change
  with temperature and power state, and Windows' WDDM driver adds scheduling jitter. Repeat runs (`-r 5`+), plug
  the laptop in, keep other programs idle, and compare configurations within one `llama-bench` invocation.

**Threads (CPU decode).** `-ngl 0 -t 2,4,8,16 -p 256 -n 32 -r 2`:

| `-t` | pp256 (tok/s) | tg32 (tok/s) |
|---:|---:|---:|
| 2 | 3395.29 ± 502.77 | 41.30 ± 0.85 |
| 4 | 2244.28 ± 239.13 | 65.02 ± 0.77 |
| 8 | 2961.25 ± 289.21 | 82.96 ± 1.23 |
| 16 | 2908.42 ± 354.74 | 99.75 ± 14.42 |

Decode scales sub-linearly (8× threads → 2.4× speed): a few cores already saturate a good part of the memory
bandwidth, and the Core Ultra 7 165H mixes 6 P-cores, 8 E-cores and 2 low-power E-cores, so threads beyond the
P-cores add less each. Prompt processing barely changes because op-offload sends it to the GPU anyway.

**Micro-batch and KV type (prefill of a 4,096-token prompt).** `-ngl 99 -p 4096 -n 0 -ub 128,512,2048
-ctk f16,q8_0 -ctv f16,q8_0 -fa on -r 3`:

| `-ub` | f16/f16 | f16 K, q8_0 V | q8_0 K, f16 V | q8_0/q8_0 |
|---:|---:|---:|---:|---:|
| 128 | 9324.56 ± 149.97 | 8965.48 ± 68.43 | 8850.67 ± 43.47 | 8653.35 ± 40.29 |
| 512 | 11972.31 ± 139.32 | 11917.89 ± 79.63 | 11753.56 ± 62.87 | 11408.50 ± 38.58 |
| 2048 | 12351.00 ± 199.01 | 12475.62 ± 75.74 | 12407.40 ± 171.61 | 12351.79 ± 67.88 |

`-ub 128 → 512` is worth +28 % prefill; `512 → 2048` only +3 % more, while the compute buffer grows 4×. A q8_0 KV
cache costs 0–7 % prefill speed here and halves KV memory — on a long-context deployment that trade is almost
always worth it.

**Quantization type (full offload).** `-ngl 99 -p 512 -n 128 -r 5`, one invocation per file set:

| File | Size | bytes read / token | pp512 (tok/s) | tg128 (tok/s) | ceiling at 134 GB/s | η |
|---|---:|---:|---:|---:|---:|---:|
| F16 | 1.17 GiB | ~988 MB | 13550.99 ± 283.74 | 89.62 ± 20.37 | 136 | 0.66 |
| Q8_0 | 638.74 MiB | ~525 MB | 16303.80 ± 1579.56 | 233.15 ± 2.71 | 255 | 0.91 |
| Q4_K_M (≈6.2 bpw here) | 462.96 MiB | ~392 MB | 15536.98 ± 431.91 | 250.55 ± 4.09 | 342 | 0.73 |

("bytes read per token" excludes the token-embedding table, which is only looked up.) F16 → Q8_0 is a 2.6×
decode speed-up for 1.9× fewer bytes: the F16 run is fully bandwidth-bound and also pays for slower f16 matmul
kernels. Q8_0 → Q4_K_M saves another 25 % of bytes but gains only 7 %: at ~4 ms per token, fixed per-token costs
(kernel launches even with CUDA graphs, sampling over 151,936 logits, synchronization) are now a large share, and
the Q5_0/Q4_K dequantization math is more expensive than Q8_0's. Prefill (pp512) is compute-bound and nearly
flat. On a 7B model the same comparison tracks bytes much more closely (Module 13 measures it).


## 6. Performance implications

**VRAM accounting for the server run** (`-c 4096`, f16 KV, `-ub 512`):

| Item | Estimate | How |
|---|---:|---|
| Weights on GPU | 463 MiB | whole file with `-ngl all` |
| KV cache | 48 MiB | 4,096 × 12 KiB |
| Compute buffer | ~10–40 MiB | activations for one 512-token micro-batch; logits buffer 512 × 151,936 × 4 B = 297 MiB is only needed for the tokens that require logits |
| CUDA context, cuBLAS workspace | ~30–80 MiB | partly charged to the process, partly already present |
| **Measured delta (nvidia-smi)** | **548 MiB** | |

The arithmetic leaves ~40 MiB unexplained by weights + KV, which is the compute buffer and context; on a WDDM
laptop `nvidia-smi` cannot attribute memory per process, so whole-GPU deltas are the honest measurement.

**Throughput vs latency.** One user on this GPU sees ~230–245 tok/s (~220 tok/s through llama-server over HTTP, Project P5). With `-np 4` and four concurrent users, each
decode step reads the weights once for four tokens, so aggregate tokens/s rises (Project P5 measures by how much)
while each user's own speed drops slightly. The KV cache — `-c` total — is now split four ways.

**Quantization trade-off on this model** (Section 5.4 table; and Module 5): F16 → Q8_0 → Q4_K_M reduces bytes per
token, so decode speeds up roughly in proportion to file size until fixed per-token costs dominate (90 → 233 → 251
tok/s); prompt processing on the GPU can *slow down* for low-bit types because dequantization adds compute to
a compute-bound phase. Quality loss on a 0.5B model is much larger than on a 7B+ model at the same bit width
(Module 12 measures it).

## 7. Experiments

1. **Context cost.** Start the tour with `--ctx 4096` and `--ctx 32768` (and `-np 1`). Predict the VRAM delta
   (`+28,672 tokens × 12 KiB = +336 MiB`) before running. Record nvidia-smi deltas. Explain any difference.
2. **KV quantization.** Repeat with `--ctk q8_0 --ctv q8_0 --fa on` and `--fa off`. What happens to the server
   with a quantized V cache and flash attention off? (Read the log.)
3. **Offload curve.** Extend the `-ngl` sweep to `0,1,2,4,8,12,16,20,24,25`. Plot tg64 against `-ngl`. Where is the
   biggest single jump and why (hint: `-ngl 1` moves the 138 MiB LM head)?
4. **Micro-batch.** `llama-bench -p 2048 -ub 64,128,256,512,1024 -ngl 99`. Plot pp2048 vs `-ub`. Read the
   compute-buffer size for each from the server log at `-lv 4`.
5. **Slots.** Run the tour with `--parallel 4` and fire four requests concurrently (P5 does this). Check
   `/slots` while they run and `llamacpp:requests_processing` in `/metrics`.

Record for every run: build number, GGUF file + size, `-ngl -c -b -ub -ctk -ctv -fa -t -np`, and the
`llmlab.hardware.collect()` dictionary (`save_result` does this for you).

## 8. Common mistakes

- **Comparing first-request timings.** The first request includes one-time initialization (5.2 shows 81 tok/s
  "prefill" for a model that does ~14,000 tok/s warmed up).
- **Forgetting that `-c` is shared.** `-c 8192 -np 4` gives each user 2,048 tokens.
- **Leaving `-c` at default.** `-c 0` = model maximum: 131,072 tokens × 128 KiB = 16 GiB of KV for a Llama-3.1-8B.
  `--fit` will shrink it on a small GPU, but the result then depends on how much VRAM happened to be free.
- **`-ngl` equal to the block count** — the LM head counts too; use `all`/`99`.
- **Assuming a quant name tells the size** — Qwen2.5-0.5B "Q4_K_M" is 6.16 bpw (Section 4).
- **Omitting `temperature`** in API calls and then comparing outputs between runtimes — default sampling is 0.8.
- **Exposing the server**: `--host 0.0.0.0` without `--api-key` gives the whole network a free GPU, `/slots`
  shows everyone's prompts, and experimental `--tools`/`--agent` flags can execute shell commands.
- **Old flags from tutorials**: `-fa` now takes `on|off|auto`; `--draft` was replaced by `--spec-draft-n-max`;
  the default port is 9931 in this build. Check `--help`.

## 9. Best practices

- Pin the **build number** (b12952) alongside every result; llama.cpp performance changes release to release.
- Pass every performance-relevant flag explicitly: `-ngl -c -np -b -ub -ctk -ctv -fa -t`.
- Benchmark with `llama-bench` (synthetic, repeatable) *and* with an HTTP client against `llama-server`
  (realistic: chat template, sampling, HTTP, streaming) — P5 does the second.
- For production: `--host 127.0.0.1` behind a reverse proxy, `--api-key-file`, `--metrics`, `--no-slots`,
  `--no-webui`, an explicit `-c` and `-np`, and `/health` as the readiness probe (Module 15).
- Prefer an official or well-known GGUF (e.g. the model author's own `*-GGUF` repo or `ggml-org/*`), check the
  file size against your VRAM budget, and keep the fp16 GGUF so you can re-quantize locally.

## 10. Knowledge checks

1. Why does layer offloading work over a PCIe link that is 10–20× slower than VRAM?
2. You run `-c 16384 -np 4`. What is the maximum prompt + output length for one request?
3. Qwen2.5-0.5B-Instruct's "Q4_K_M" file averages 6.16 bits/weight. Give two reasons.
4. `-ngl 0` prompt processing ran at ~5,800 tok/s on the reference machine but decode at only 120 tok/s (231 tok/s with full offload). Explain.
5. Compute the f16 KV cache for Mistral-7B (`L = 32, H_kv = 8, d_h = 128`) at `-c 32768`, and with
   `-ctk q8_0 -ctv q8_0`.
6. *Exercise:* extend `llamacpp_server_tour.py` with a `--api-key` option that starts the server with
   `--api-key` and sends `Authorization: Bearer ...`; show that a request without the header gets HTTP 401.
7. *Exercise:* use the native `/completion` endpoint with `"n_probs": 5` to print the top-5 candidate tokens and
   probabilities for each generated token.

<details>
<summary>Answers</summary>

1. Only the hidden state (one vector of `hidden_size` values per token, a few KiB) crosses the link at each
   CPU/GPU boundary; the gigabytes of weights stay where they are. Bandwidth demand at the boundary is tiny.
2. 16,384 / 4 = 4,096 tokens (non-unified cache with a fixed `-np`). With `--kv-unified` the pool is shared and a
   single request may use more as long as the others leave room.
3. (a) K-quant blocks need rows that are multiples of 256 elements; `hidden_size 896` is not, so most tensors fall
   back to Q5_0 (5.5 bpw); (b) the tied embedding is stored twice, and the LM-head copy is Q8_0 (8.5 bpw) — for
   a model whose vocabulary matrix is 27 % of its parameters that weighs heavily.
4. `--op-offload` copies CPU-resident weights to the GPU for large batches, so the 512-token prompt is computed on
   the GPU anyway; decode has batch size 1, so the copy would cost more than the computation and the CPU does it,
   reading all weights from system RAM for every token.
5. `2 × 32 × 8 × 128 × 2 B = 131,072 B = 128 KiB` per token; × 32,768 = **4 GiB** in f16; with q8_0
   (1.0625 B/element) **2.125 GiB**.
6. Pass `["--api-key", key]` in `server_args`; send `headers={"Authorization": f"Bearer {key}"}`; without it the
   server answers 401 with an "Invalid API Key" error object. `/health` stays public by design.
7. `httpx.post(url + "/completion", json={"prompt": rendered_prompt, "n_predict": 16, "n_probs": 5,
   "temperature": 0})` — get `rendered_prompt` from `POST /apply-template` with your `messages`; the response's
   `completion_probabilities` list holds, per generated token, the top-5 tokens with their probabilities.

</details>

## References

- llama.cpp repository and server README: https://github.com/ggml-org/llama.cpp and
  https://github.com/ggml-org/llama.cpp/tree/master/tools/server
- GGUF specification: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- llama.cpp build guide (CUDA, Metal, Vulkan, HIP, SYCL): https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md
- `llama-server --help`, `llama-bench --help` of build b12952 (the source of every flag in this lesson)
- Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative Models" (continuous batching),
  OSDI 2022: https://www.usenix.org/conference/osdi22/presentation/yu
- Dao et al., "FlashAttention", 2022: https://arxiv.org/abs/2205.14135

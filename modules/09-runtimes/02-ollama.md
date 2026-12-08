# Lesson 9.2 — Ollama

> **Track notes:** Ollama runs on Windows, macOS and Linux (and in Docker). NVIDIA Windows (reference machine):
> the Windows installer, running as a tray app. Linux / WSL2: `curl -fsSL https://ollama.com/install.sh | sh`
> (systemd service). Apple Silicon: the macOS app; recent versions run supported models on Apple's MLX instead of
> llama.cpp's Metal backend. CPU-only: works; it falls back automatically. **Prerequisites:** 9.1. **Effort:** 2–3 h.

## 1. Learning objectives

1. Explain what Ollama adds on top of llama.cpp — and verify on your own machine what it actually runs.
2. Manage models (`pull`, `list`, `show`, `create`, `cp`, `rm`, `ps`, `stop`) and understand the blob store.
3. Write a **Modelfile** (`FROM`, `PARAMETER`, `TEMPLATE`, `SYSTEM`) and build a custom model.
4. Configure the server with environment variables (`OLLAMA_CONTEXT_LENGTH`, `OLLAMA_FLASH_ATTENTION`,
   `OLLAMA_KV_CACHE_TYPE`, `OLLAMA_NUM_PARALLEL`, `OLLAMA_KEEP_ALIVE`, `OLLAMA_MAX_LOADED_MODELS`, …).
5. Use the native REST API (`/api/generate`, `/api/chat`, `/api/ps`) and the OpenAI-compatible `/v1` API, and
   compute speed from Ollama's nanosecond counters.
6. Say when Ollama is the right tool and where it falls short for production serving.

## 2. Conceptual explanation

**Ollama** is a model manager and local inference server with a Docker-like user experience:
`ollama run qwen2.5:0.5b` downloads a model if needed, loads it onto the GPU, and opens a chat. Underneath it
is a **Go server** that:

- keeps a **model library**: content-addressed blobs (`sha256-…`) plus manifests that name them, pulled from the
  `ollama.com` registry (or created locally from GGUF/safetensors files);
- **schedules** models: decides how many layers fit on which GPU, loads a model on first request, keeps it loaded
  for `keep_alive`, evicts it when memory is needed or the timer expires;
- **spawns a runner process per loaded model** and proxies requests to it;
- exposes a **REST API** on `127.0.0.1:11434` (native `/api/*` plus OpenAI-compatible `/v1/*`) and the CLI.

### What runs the model? Check, don't assume

Ollama's inference engine has changed several times: it began as a wrapper around a vendored copy of llama.cpp,
then added its own Go engine on top of ggml ("Ollama engine") for newer architectures, and in 2026 added an MLX
runner for Apple Silicon. Rather than trust a blog post, ask the machine. The tour script below lists the processes
the Ollama server spawned while `qwen2.5:0.5b` was loaded on the reference machine (Ollama **0.40.16**, Windows):

```
ollama.exe (parent ollama app.exe, RSS 27 MiB): ...\Ollama\ollama.exe serve
llama-server.exe (parent ollama.exe, RSS 616 MiB): ...\Ollama\lib\ollama\llama-server.exe
    --model ...\.ollama\models\blobs\sha256-c5396e06af29... --port 51937 --host 127.0.0.1 --no-webui --offline ...
```

So in this version, for a GGUF model on an NVIDIA GPU, **the runner is upstream llama.cpp's `llama-server`**,
shipped in `lib\ollama\` together with per-backend `ggml-*.dll` folders (`cuda_v12`, `cuda_v13`, `rocm_v7_1`,
`vulkan`). Ollama's release notes for 0.40.x agree ("bump llama-server", "llama.cpp: version bump b12651") and
also list `mlxrunner` changes for Apple Silicon. The `ollama serve --help` of 0.40.16 even documents
`LLAMA_ARG_FIT` / `LLAMA_ARG_FIT_TARGET` — llama.cpp's own `--fit` options from Lesson 9.1.

```
             ollama CLI / your app / OpenAI SDK
                         │  HTTP :11434   (/api/chat, /api/generate, /v1/chat/completions, ...)
             ┌───────────▼────────────┐
             │   ollama serve  (Go)   │  registry & blob store, scheduler (VRAM fit, keep_alive,
             │                        │  max loaded models, queue), templates (Go), API translation
             └───┬───────────────┬────┘
   spawn + HTTP  │               │ spawn (Apple Silicon, safetensors models)
   ┌─────────────▼─────┐   ┌─────▼────────┐
   │ llama-server.exe  │   │  MLX runner  │
   │ (llama.cpp, GGUF) │   │              │
   └──┬───────┬────────┘   └──────────────┘
   ggml-cuda ggml-cpu-* ggml-vulkan ...
```

**Consequence:** everything you learned about llama.cpp in Lesson 9.1 — GGUF, quant types, KV cache, flash
attention, offloading — applies, but Ollama chooses the llama.cpp flags for you from its own settings. Its value
is *management* (download, versioned names, automatic GPU fit, model swapping, a stable API), not a faster engine.

### Model names and the blob store

`qwen2.5:0.5b` is `model:tag`. The tag selects a variant; the default quant in the Ollama library is usually
Q4_K_M (`ollama show` reported `quantization Q4_K_M`), and other quants have explicit tags (for example
`qwen2.5:0.5b-instruct-q8_0`). On disk (`%USERPROFILE%\.ollama\models` on Windows, `~/.ollama/models` on Linux/macOS,
or `OLLAMA_MODELS`):

```
models/
  manifests/registry.ollama.ai/library/qwen2.5/0.5b    # JSON: list of layer digests + media types
  blobs/sha256-c5396e06...   (398 MB)  application/vnd.ollama.image.model     <- the GGUF file itself
  blobs/sha256-66b9ea09...   (68 B)    ...image.template / params / system / license
```

A Modelfile-derived model (Section 5.2) adds a manifest and small blobs but **reuses the same weight blob** —
`course-qwen` costs a few hundred bytes, not another 398 MB.

## 3. Internal mechanics

### 3.1 Request lifecycle

1. `POST /api/chat {"model": "qwen2.5:0.5b", "messages": [...], "options": {...}}` arrives.
2. The scheduler checks whether a runner for that model **with compatible load-time options** is running.
   Load-time options are things that size memory: `num_ctx`, `num_gpu` (layers to offload), `num_batch`, …
   If `num_ctx` differs from the loaded runner's, **the model is reloaded** — the tour below catches this.
3. If not loaded: estimate memory (weights + KV for `num_ctx` + graph), evict idle models if needed
   (`OLLAMA_MAX_LOADED_MODELS`), spawn a runner with the chosen layer split, wait until it is healthy.
4. Render the prompt with the model's **Go template** (`TEMPLATE` in the Modelfile; not the Jinja template in the
   GGUF), add the default `SYSTEM` message if the request has none.
5. Forward to the runner, stream tokens back as newline-delimited JSON (`/api/*`) or SSE (`/v1/*`).
6. After the response, the model stays loaded for `keep_alive` (default 5 minutes), then is unloaded.

### 3.2 Context length: the setting that bites

Ollama does **not** use the model's maximum context by default. Ollama 0.40.16 picks a default from VRAM: its log
on the reference machine says

```
msg="vram-based default context" total_vram="6.0 GiB" default_num_ctx=4096
```

(`ollama serve --help`: *"default: 4k/32k/256k based on VRAM"*; the FAQ simply says 4096). A prompt longer than
`num_ctx` is **truncated from the front** — silently losing your system prompt or the beginning of a document —
which is the most common "Ollama ignores my instructions" bug. Raise it per request (`"options": {"num_ctx":
16384}`), per model (`PARAMETER num_ctx 16384` in a Modelfile), or globally (`OLLAMA_CONTEXT_LENGTH`). Every
doubling of `num_ctx` doubles the KV cache: for Qwen2.5-0.5B 12 KiB/token, for Llama-3.1-8B 128 KiB/token.

### 3.3 Parallelism and queueing

`OLLAMA_NUM_PARALLEL` sets how many requests **one loaded model** serves concurrently (slots of the underlying
`llama-server`). The FAQ (December 2026) says it defaults to **1** on non-MLX backends. Extra requests wait in a
queue of up to `OLLAMA_MAX_QUEUE` (default 512), then get HTTP 503. With `NUM_PARALLEL = N` the KV cache is
allocated for `N × num_ctx` tokens. So out of the box, Ollama is a **single-stream server**: four concurrent
users are served one after another (Project P5 measures this).

### 3.4 Memory placement

Ollama computes how many layers fit on each GPU (`num_gpu`, normally automatic) and passes that to the runner.
`ollama ps` (or `GET /api/ps`) shows the result: `size` (total memory of the loaded model) and `size_vram` (the
part on the GPU). `100% GPU` is what you want; `48%/52% CPU/GPU` means partial offload and decode speed closer to
CPU speed (Lesson 9.1, Section 4). `OLLAMA_GPU_OVERHEAD` reserves VRAM per GPU, `OLLAMA_SCHED_SPREAD` spreads a
model across all GPUs, and `CUDA_VISIBLE_DEVICES` restricts which GPUs Ollama may use.

## 4. Mathematics

**Speed from the API counters.** The final object of `/api/chat` or `/api/generate` carries durations in
**nanoseconds**:

| Field | Meaning |
|---|---|
| `load_duration` | time to load the model (≈0 if already loaded) |
| `prompt_eval_count`, `prompt_eval_duration` | prompt tokens actually evaluated and time spent (prefill). Cached prefix tokens are not re-evaluated |
| `eval_count`, `eval_duration` | generated tokens and decode time |
| `total_duration` | whole request inside the server |

```
prefill tok/s = prompt_eval_count / (prompt_eval_duration × 1e-9)
decode  tok/s = eval_count       / (eval_duration       × 1e-9)
```

Worked example from the warm request below: `eval_count = 26`, `eval_duration = 131.3 ms` →
`26 / 0.1313 = 198 tok/s`. The server-side number excludes HTTP and JSON overhead; the client-side TTFT measured
by your own clock is what a user experiences.

**Memory of `num_ctx` × `NUM_PARALLEL`.** KV bytes = `num_ctx × NUM_PARALLEL × 2 × L × H_kv × d_h × s_kv`.
`ollama ps` reported **435 MiB** for qwen2.5:0.5b at `num_ctx 2048` and **461 MiB** at `num_ctx 4096` (parallel 1):
the weight blob (398 MB = 380 MiB; Ollama's library Q4_K_M is smaller than the 491 MB file Qwen publishes) plus
KV (24 or 48 MiB) plus graph buffers. The measured difference, 26 MiB, matches the predicted
`2048 × 12 KiB = 24 MiB` for the extra KV cells. Setting `OLLAMA_NUM_PARALLEL=4` and `num_ctx 8192` would add
`4 × 8192 × 12 KiB = 384 MiB` — trivial here, 4 GiB for an 8B Llama: half of an 8 GB card.

**KV quantization.** `OLLAMA_KV_CACHE_TYPE=q8_0` (allowed: `f16` default, `q8_0`, `q4_0`) multiplies the KV term
by `1.0625/2 ≈ 0.53`; `q4_0` by `0.5625/2 ≈ 0.28`. It applies only when flash attention is active.

## 5. Practical implementation

### 5.1 The CLI in five minutes

```bash
ollama list                         # models on disk
ollama pull qwen2.5:0.5b            # download (resumable, content-addressed)
ollama show qwen2.5:0.5b            # architecture, params, context, quant, template source, SYSTEM, license
ollama show qwen2.5:0.5b --modelfile    # the full Modelfile, including the Go TEMPLATE
ollama run qwen2.5:0.5b "Why is the sky blue?" --verbose   # --verbose prints timing stats
ollama ps                           # loaded models: SIZE, PROCESSOR (GPU/CPU split), CONTEXT, UNTIL
ollama stop qwen2.5:0.5b            # unload now
ollama cp / ollama rm               # copy a name / delete a name (blobs are removed when unreferenced)
```

`ollama show qwen2.5:0.5b` on the reference machine:

```
  Model
    architecture        qwen2
    parameters          494.03M
    context length      32768
    embedding length    896
    quantization        Q4_K_M
    template source     go_template
  Capabilities
    completion
    tools
  System
    You are Qwen, created by Alibaba Cloud. You are a helpful assistant.
```

Note `System`: the library model injects Qwen's default system prompt when you send none — the same default
that Qwen's Jinja chat template injects in Transformers. Not every model's Ollama packaging matches its
original template; compare them before trusting outputs (Lesson 9.6).

### 5.2 A custom model with a Modelfile

A **Modelfile** is to Ollama what a Dockerfile is to Docker: a base plus layers of configuration.

| Instruction | Purpose |
|---|---|
| `FROM` | base: an Ollama model name, a `.gguf` path, or a safetensors directory (Ollama converts/quantizes it) |
| `PARAMETER` | default options: `num_ctx`, `temperature`, `top_k`, `top_p`, `min_p`, `seed`, `num_predict`, `stop`, `repeat_penalty`, `repeat_last_n`, … |
| `TEMPLATE` | Go `text/template` that renders messages to the prompt string (`.System`, `.Messages`, `.Prompt`, `.Tools`, `.Response`) |
| `SYSTEM` | default system message |
| `ADAPTER` | a LoRA adapter (safetensors or GGUF) to apply on top of `FROM` |
| `MESSAGE` | few-shot example turns baked into the model |
| `LICENSE` | license text |

The course model ([`code/Modelfile.course-qwen`](code/Modelfile.course-qwen)):

```dockerfile
FROM qwen2.5:0.5b
PARAMETER num_ctx 8192
PARAMETER temperature 0
PARAMETER seed 42
PARAMETER num_predict 256
PARAMETER stop "<|im_end|>"
SYSTEM """You are a concise assistant for the Local LLM Engineering course. Answer in at most three sentences."""
```

```bash
ollama create course-qwen -f modules/09-runtimes/code/Modelfile.course-qwen
ollama show course-qwen --modelfile
```

Output on the reference machine (abridged):

```
creating new layer sha256:95b67efd42cf...
writing manifest
success
FROM C:\Users\...\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515
TEMPLATE """{{- if .Messages }}      <- inherited from qwen2.5:0.5b
SYSTEM You are a concise assistant for the Local LLM Engineering course. Answer in at most three sentences.
PARAMETER num_ctx 8192
PARAMETER num_predict 256
PARAMETER seed 42
PARAMETER stop <|im_end|>
PARAMETER temperature 0
```

The `FROM` line resolves to the *same* blob `sha256-c5396e06…` as `qwen2.5:0.5b`, and `ollama list` shows both at
397 MB because it reports the referenced size — the disk holds the weights once. **`course-qwen` is left installed
on the reference machine** for later lessons; remove it with `ollama rm course-qwen` (this deletes only the
derived manifest and its small blobs).

To replace the template (needed when you import a raw GGUF whose chat format Ollama does not recognize), write it
in Go template syntax. ChatML, the format Qwen uses, minimal version:

```dockerfile
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
"""
```

A wrong template is invisible — the model still answers, just worse. That is why Lesson 9.6 compares
prompt-token counts across runtimes.

### 5.3 The API tour: `ollama_tour.py`

[`code/ollama_tour.py`](code/ollama_tour.py) calls `/api/version`, `/api/tags`, `/api/show`, `/api/chat` twice
(cold and warm), `/api/ps`, lists runner processes, calls the OpenAI-compatible `/v1/chat/completions` with the
course's streaming client, and finally unloads the model with a `keep_alive: 0` request. It changes **no** server
configuration.

```bash
~/llm-lab/venv/Scripts/python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python \
    modules/09-runtimes/code/ollama_tour.py --model qwen2.5:0.5b --num-ctx 2048
```

Output on the reference machine (first run after the model was pulled):

```
GET /api/version -> {'version': '0.40.16'}
GET /api/tags    -> [('course-qwen:latest', 'Q4_K_M', '398 MB'), ('qwen2.5:0.5b', 'Q4_K_M', '398 MB'), ('mistral:latest', 'Q4_K_M', '4373 MB')]
POST /api/show   -> {'parent_model': '', 'format': 'gguf', 'family': 'qwen2', 'families': ['qwen2'], 'parameter_size': '494.03M', 'quantization_level': 'Q4_K_M'} | capabilities: ['completion', 'tools']
                    qwen2.context_length=32768, block_count=24, head_count_kv=2

POST /api/chat [cold (includes load)] -> 'A KV cache is a type of memory cache that stores frequently accessed data in a fast, volatile form, allowing for quick access and reducing the need for disk I/O'
  load 30668 ms | prompt 30 tok in 43971.6 ms | generated 36 tok in 2437.5 ms = 14.8 tok/s | total 77090 ms | done_reason=stop

POST /api/chat [warm] -> 'A KV cache is a type of memory cache that stores frequently accessed data in a faster, more efficient manner than traditional RAM.'
  load 4 ms | prompt 30 tok in 5.6 ms | generated 26 tok in 131.3 ms = 198.0 tok/s | total 147 ms | done_reason=stop

GET /api/ps -> qwen2.5:0.5b: size 435 MiB, size_vram 435 MiB (100% GPU), context_length 2048, expires 2026-12-04T00:24:20.6749538+05:00

Runner processes:
   ollama.exe (parent ollama app.exe, RSS 27 MiB): C:\Users\<you>\AppData\Local\Programs\Ollama\ollama.exe serve
   llama-server.exe (parent ollama.exe, RSS 616 MiB): C:\Users\<you>\AppData\Local\Programs\Ollama\lib\ollama\llama-server.exe --model C:\Users\<you>\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515 --port 51937 --host 127.0.0.1 --no-webui --offline

POST /v1/chat/completions (OpenAI-compatible, streamed) -> 'Memory bandwidth tight,\nData storms and delays,\nEfficiency at its best.'
  client-side: TTFT 3071 ms, decode 193.1 tok/s, 16 tokens

unloaded qwen2.5:0.5b (request with keep_alive=0); /api/ps now: []
```

A second run, minutes later, with `--num-ctx 4096` (matching Ollama's default, so the `/v1` call needs no reload)
and the script printing the runner's full command line:

```
POST /api/chat [cold (includes load)] -> 'A KV cache is a type of memory cache that stores frequently accessed data in a fast, volatile form, allowing for quick access and reducing the need for disk I/O'
  load 2227 ms | prompt 30 tok in 157.4 ms | generated 36 tok in 167.5 ms = 214.9 tok/s | total 2556 ms | done_reason=stop

POST /api/chat [warm] -> 'A KV cache is a type of memory cache that stores frequently accessed data in a faster, more efficient manner than traditional RAM.'
  load 9 ms | prompt 30 tok in 4.6 ms | generated 26 tok in 108.1 ms = 240.6 tok/s | total 128 ms | done_reason=stop

GET /api/ps -> qwen2.5:0.5b: size 461 MiB, size_vram 461 MiB (100% GPU), context_length 4096, expires 2026-12-04T00:41:38.2263311+05:00

Runner processes:
   llama-server.exe (parent ollama.exe, RSS 554 MiB): C:\Users\<you>\AppData\Local\Programs\Ollama\lib\ollama\llama-server.exe --model C:\Users\<you>\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515 --port 51838 --host 127.0.0.1 --no-webui --offline -c 4096 -np 1 --log-verbosity 4 --no-log-prefix --no-log-timestamps --no-jinja --chat-template chatml --load-mode none --flash-attn auto -b 512 -ub 512 --context-shift --keep 4

POST /v1/chat/completions (OpenAI-compatible, streamed) -> 'Memory bandwidth tight,\nData storms and delays,\nEfficiency at its best.'
  client-side: TTFT 454 ms, decode 60.0 tok/s, 16 tokens
```

The full runner command line is the most useful line in this lesson: it is the **llama.cpp configuration Ollama
chose for you** — `-c 4096` (= `num_ctx`), `-np 1` (= `OLLAMA_NUM_PARALLEL`), `--flash-attn auto`, `-b 512 -ub 512`
(a smaller logical batch than llama-server's 2048 default), `--load-mode none` (no mmap: weights are read into
memory), `--context-shift --keep 4` (when the context fills, discard old tokens but keep the first 4 instead of
failing — this is the "silent truncation" of Section 3.2), and `--no-jinja --chat-template chatml`. No `-ngl` is
passed here, so llama.cpp's automatic fit decides placement (everything fitted: 100 % GPU). The cold load took
2.2 s instead of 30.7 s: the one-time GPU initialization of the first run was cached.

What to learn from it:

1. **The very first load is pathological: 30.7 s load + 44 s "prompt eval" for 30 tokens.** This was the first
   time this Ollama build used its bundled CUDA 13 backend on this machine; the driver compiled/cached GPU
   kernels and the runner initialized. It is a one-time cost, but it is exactly what your first user sees after
   an install or upgrade — warm the model at deploy time (Module 15).
2. **Warm: 30 prompt tokens in 5.6 ms** — far faster than prefill speed would allow at the 30-token scale? No: the
   *same* prompt was sent twice, and llama-server's prompt cache reused the KV of the identical prefix, so almost
   nothing was evaluated. Vary the prompt when you benchmark prefill.
3. **Decode 198 tok/s (server-side)** vs 245 tok/s from `llama-bench` on Qwen's own Q4_K_M GGUF: different file
   (Ollama's 398 MB blob vs Qwen's 491 MB), HTTP/JSON per token, and only 26 tokens (ramp-up dominates).
4. **The first run's `/v1` call had a 3,071 ms TTFT** although the model was loaded. The `/v1` request carried
   no `num_ctx`, so Ollama used its default (4096), which differs from the 2048 the native requests set → **the
   model was reloaded**. Mixing clients with different `num_ctx` on one server causes reload thrash. Set the
   context once, server- or Modelfile-side. In the second run (`num_ctx` 4096 everywhere) the `/v1` TTFT was
   454 ms — still far above the 4.6 ms prefill. That remainder was **our own measurement bug**: the client built a
   new `httpx.Client` per request, and constructing one (it loads an SSL context even for `http://` URLs) took
   370–590 ms on this Windows machine. `runtime_clients.py` now creates one shared client outside the timed
   region, and Project P5 measures Ollama's TTFT at **16 ms**. Measure your harness's own overhead before you
   trust a latency number.
5. **The Go template, not the GGUF's Jinja template, renders the prompt** — yet the prompt token count (30) is the
   same as llama-server's in Lesson 9.1, evidence that both rendered the same ChatML text.

### 5.4 The native API vs the OpenAI-compatible API

```bash
# native, streaming NDJSON by default; "stream": false returns one JSON object
curl http://localhost:11434/api/chat -d '{
  "model": "qwen2.5:0.5b",
  "messages": [{"role": "user", "content": "Hi"}],
  "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 32},
  "keep_alive": "10m"
}'
# raw completion with your own prompt string (bypasses the template)
curl http://localhost:11434/api/generate -d '{"model": "qwen2.5:0.5b", "prompt": "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", "raw": true, "stream": false}'
# OpenAI-compatible
curl http://localhost:11434/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen2.5:0.5b", "messages": [{"role": "user", "content": "Hi"}], "temperature": 0}'
```

The native API exposes Ollama-specific controls (`options.num_ctx`, `keep_alive`, `format` for JSON/JSON-schema
output, `think`, `raw`, `images`) and the nanosecond counters. The `/v1` API lets OpenAI-SDK code switch to Ollama
by changing `base_url` to `http://localhost:11434/v1`, but OpenAI requests have no portable way to set `num_ctx`.

### 5.5 Server configuration with environment variables — commands for later

The reference machine's Ollama server is shared by several course authors, so **this lesson does not change its
configuration**. The variables below were checked against `ollama serve --help` of 0.40.16 and the Ollama FAQ
(read 2026-12-04):

| Variable | Default | Effect |
|---|---|---|
| `OLLAMA_CONTEXT_LENGTH` | VRAM-based: 4096 on this 6 GiB GPU | default `num_ctx` for requests that do not set one |
| `OLLAMA_FLASH_ATTENTION` | auto (used when backend supports it) | `1` force on, `0` off |
| `OLLAMA_KV_CACHE_TYPE` | `f16` | `q8_0` / `q4_0` quantize the KV cache (needs flash attention) |
| `OLLAMA_NUM_PARALLEL` | 1 (non-MLX backends) | concurrent requests per loaded model; KV is allocated × N |
| `OLLAMA_MAX_QUEUE` | 512 | queued requests before HTTP 503 |
| `OLLAMA_KEEP_ALIVE` | `5m` | how long an idle model stays loaded (`-1` = forever, `0` = unload immediately) |
| `OLLAMA_MAX_LOADED_MODELS` | 3 × number of GPUs (3 for CPU) | models resident at once |
| `OLLAMA_HOST` | `127.0.0.1:11434` | bind address; `0.0.0.0` exposes it to the network (no auth!) |
| `OLLAMA_MODELS` | `~/.ollama/models` | blob store location |
| `OLLAMA_ORIGINS` | localhost origins | CORS allow-list for browser apps |
| `OLLAMA_GPU_OVERHEAD` | 0 | bytes of VRAM to keep free per GPU |
| `OLLAMA_DEBUG` | off | verbose logs (shows the runner command line and memory estimates) |

Windows (PowerShell; Ollama reads *user* environment variables at start-up, so quit the tray app first):

```powershell
[Environment]::SetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "8192", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "q8_0", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_NUM_PARALLEL", "4", "User")
# then: quit Ollama from the tray icon and start it again from the Start menu
```

Linux (systemd service installed by `install.sh`):

```bash
sudo systemctl edit ollama        # add the lines below in the override, save
#   [Service]
#   Environment="OLLAMA_CONTEXT_LENGTH=8192"
#   Environment="OLLAMA_FLASH_ATTENTION=1"
#   Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
#   Environment="OLLAMA_NUM_PARALLEL=4"
sudo systemctl daemon-reload && sudo systemctl restart ollama
```

A throw-away server for experiments, without touching the main one (any OS):

```bash
OLLAMA_HOST=127.0.0.1:11500 OLLAMA_NUM_PARALLEL=4 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_FLASH_ATTENTION=1 ollama serve
OLLAMA_HOST=127.0.0.1:11500 ollama run qwen2.5:0.5b "hi"     # the CLI talks to the second server
```

(It shares the model store, so no re-download. Stop it with Ctrl+C.)

## 6. Performance implications

| Aspect | Ollama (0.40.16, defaults) | Plain llama-server (b12952) |
|---|---|---|
| Engine for GGUF on NVIDIA | llama-server (bundled build) | llama-server |
| Decode speed, one user | same engine; within noise once warm, minus HTTP/JSON overhead | baseline |
| Concurrency | 1 request per model (queue) unless `OLLAMA_NUM_PARALLEL` | `-np auto` slots, continuous batching |
| Context | VRAM-based default (4096 here), silent front truncation | `-c 0` = model max, capped by `--fit` |
| Model switching | automatic load/unload, several models resident | one model per process (or router mode with `--models-dir`) |
| Quant choice | library tags (mostly Q4_K_M default) | any GGUF you have |
| Observability | `/api/ps`, logs; no Prometheus endpoint | `/metrics`, `/slots` |
| Auth / TLS | none built in | `--api-key`, `--ssl-*` |

**Production limitations** (the reasons Ollama is a developer tool first): no authentication or TLS (put a
reverse proxy in front); single-stream by default; no Prometheus metrics; context and parallelism are global
server settings rather than per-deployment; automatic memory fitting means the same request can run 100 % on GPU
today and 60 % tomorrow if another model is resident, so latency is not predictable; and engine versions move
with Ollama releases rather than being pinned by you. For a single developer or a small team, these rarely
matter; for a multi-user API with an SLO, use llama-server with explicit flags or vLLM (Lesson 9.3).

## 7. Experiments

1. **Reload detection.** Send `/api/chat` with `num_ctx` 2048, then 4096, then 2048 again; record `load_duration`
   each time. Then send three requests with the same `num_ctx`.
2. **Prompt cache.** Send the same 1,000-token prompt twice and a different one once; compare
   `prompt_eval_count` and `prompt_eval_duration`.
3. **Second server** (Section 5.5 throw-away server on port 11500) with `OLLAMA_NUM_PARALLEL=4`: run P5 against it
   (`--backends ollama` with the URL changed in `config.json`) and compare aggregate tok/s at concurrency 4 with
   the default server.
4. **KV cache type** on the second server: `f16` vs `q8_0` with `num_ctx 32768`; compare `size_vram` in `/api/ps`
   and predict the difference first (`32768 × 12 KiB × (1 − 0.53) ≈ 180 MiB`).
5. **Template check.** `ollama show <model> --modelfile` vs the `chat_template` in the HF repo's
   `tokenizer_config.json` for a model of your choice. Do they render the same string for a two-turn chat?

## 8. Common mistakes

- **Long prompts silently truncated** at the default `num_ctx`.
- **Benchmarking the cold request** (first load here: 77 s total).
- **Comparing `eval_duration` speed with a client-side TTFT** — different clocks, different scopes.
- **Reload thrash** from clients that send different `num_ctx` values.
- **Assuming four users run in parallel** — the default `OLLAMA_NUM_PARALLEL` is 1.
- **Setting environment variables in a terminal on Windows** and expecting the tray app to see them; the tray app
  reads the user environment when it starts.
- **`OLLAMA_HOST=0.0.0.0`** on a laptop on public Wi-Fi: an unauthenticated API to your GPU and your files'
  embeddings.
- **Assuming the tag's quant**: check `ollama show` (`quantization`) and the blob size.

## 9. Best practices

- Pin the model by **digest** (the ID in `ollama list`, e.g. `a8b0c5157701`) in your notes, not just the tag:
  tags can be re-pushed.
- Put deployment settings in a **Modelfile** (`num_ctx`, `SYSTEM`, `stop`, sampling) and version it in git.
- Set `keep_alive` deliberately: `-1` for a dedicated server (no cold starts), short values on a shared laptop.
- Warm up models after start (`ollama run model ""` or a dummy request) before taking traffic.
- Measure with your own client clock (P5), and read `/api/ps` to confirm 100 % GPU.

## 10. Knowledge checks

1. What process actually runs a GGUF model on an NVIDIA GPU in Ollama 0.40.16 on Windows, and how did we verify it?
2. Why did the `/v1/chat/completions` request in the tour have a 3-second TTFT?
3. `OLLAMA_NUM_PARALLEL=4`, `num_ctx=8192`, Llama-3.1-8B, f16 KV: how much KV memory is allocated?
4. Name three reasons the same model can produce different output in Ollama and in Transformers with
   "temperature 0".
5. *Exercise:* write a Modelfile that imports `~/llm-lab/models/gguf/qwen2.5-0.5b-instruct-q8_0.gguf` directly
   (`FROM ./path.gguf`) with the minimal ChatML `TEMPLATE` from 5.2, build it as `course-qwen-q8`, and compare its
   prompt token count with `qwen2.5:0.5b` for the same messages.
6. *Exercise:* extend `ollama_tour.py` to print the `/api/chat` prefill speed and to warn when `prompt_eval_count`
   is smaller than the rendered prompt's length (cache hit).

<details>
<summary>Answers</summary>

1. The bundled `lib\ollama\llama-server.exe` (upstream llama.cpp's server), spawned by `ollama.exe serve` with
   `--model <blob path> --port <random> --host 127.0.0.1 --no-webui --offline ...`. Verified by listing the server's
   child processes with `psutil` while the model was loaded, and corroborated by the release notes.
2. It sent no `num_ctx`, so the default (4096) applied; the loaded runner had `num_ctx 2048`, so the scheduler
   restarted the runner with the new context — a reload, not slow inference.
3. `4 × 8192 × 128 KiB = 4 GiB`.
4. Quantization (Q4_K_M vs bf16), the chat template / default system prompt (Go template vs Jinja), sampling
   defaults (Transformers uses `generation_config.json`, e.g. `repetition_penalty 1.1` for Qwen), and kernel
   numerics (different matmul/attention kernels and accumulation order change the last bits of the logits, which
   can flip a near-tie in greedy argmax).
5. `FROM C:/Users/<you>/llm-lab/models/gguf/qwen2.5-0.5b-instruct-q8_0.gguf` plus the TEMPLATE; `ollama create
   course-qwen-q8 -f Modelfile`; compare `prompt_eval_count` (send different prompts to avoid the cache). With a
   template missing the default system prompt you will see fewer tokens than `qwen2.5:0.5b` when no system message
   is sent. (This creates a ~530 MB blob; remove it afterwards with `ollama rm course-qwen-q8`.)
6. `prefill = r["prompt_eval_count"] / (r["prompt_eval_duration"] * 1e-9)`; compute the rendered length with the
   HF tokenizer's `apply_chat_template(..., tokenize=True)` and compare.

</details>

## References

- Ollama repository and docs (API, Modelfile, FAQ): https://github.com/ollama/ollama ,
  https://github.com/ollama/ollama/blob/main/docs/api.md , https://github.com/ollama/ollama/blob/main/docs/modelfile.mdx ,
  https://github.com/ollama/ollama/blob/main/docs/faq.mdx (read 2026-12-04)
- Ollama releases (0.40.x notes on llama-server and mlxrunner): https://github.com/ollama/ollama/releases
- Ollama OpenAI compatibility: https://github.com/ollama/ollama/blob/main/docs/openai.mdx
- `ollama serve --help`, `ollama --help` of version 0.40.16 (environment variables and commands in this lesson)
- llama.cpp server (the runner Ollama spawns): https://github.com/ggml-org/llama.cpp/tree/master/tools/server

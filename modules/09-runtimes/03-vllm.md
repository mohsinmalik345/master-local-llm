# Lesson 9.3 — vLLM

> **Track notes:** `🔒 Requires: Linux or WSL2, an NVIDIA GPU with compute capability ≥ 7.5 (or AMD ROCm / Intel
> XPU builds), Python 3.11–3.14.` vLLM does not run natively on Windows; on the reference machine it would run inside
> WSL2 Ubuntu (installed but stopped, so nothing in this lesson was executed with vLLM). Apple Silicon: the
> community `vllm-metal` plugin exists but is outside this course. CPU-only: vLLM has a CPU backend for x86/ARM
> servers, far slower than llama.cpp on a laptop. Every vLLM command here was written from the official docs
> (docs.vllm.ai, stable = **v0.34.x**, read 2026-12-04) and is marked unverified-here. The PagedAttention simulator
> in Section 5.1 runs on any machine. **Prerequisites:** 7.4, 8.2, 9.1. **Effort:** 3 h.

## 1. Learning objectives

1. Explain vLLM's architecture: API server, engine core, scheduler, KV-cache manager, workers.
2. Derive why **PagedAttention** wastes almost no KV memory, and compute how many concurrent sequences a GPU can
   hold for a given `--gpu-memory-utilization` and `--max-model-len`.
3. Explain continuous batching, chunked prefill and prefix caching as vLLM implements them.
4. Configure `vllm serve` for a small GPU and for multi-GPU tensor parallelism, choose a quantization format it
   supports, and read its metrics.
5. Decide when vLLM beats llama.cpp/Ollama and when it does not.

## 2. Conceptual explanation

**vLLM** ("virtual LLM", UC Berkeley, 2023) is a high-throughput inference and serving engine for many concurrent
users. Its founding idea came from operating systems: manage the KV cache like **virtual memory**, in fixed-size
pages ("blocks") allocated on demand, instead of one contiguous buffer per sequence. That single change roughly
doubled-to-quadrupled serving throughput over the systems of its time (Kwon et al., SOSP 2023), because the
GPU could hold far more sequences at once.

Where llama.cpp optimizes *one user on any hardware*, vLLM optimizes *many users on datacenter GPUs*:

| | llama.cpp / Ollama | vLLM |
|---|---|---|
| Primary goal | low latency for 1 user, runs anywhere | maximum tokens/s across many users |
| Weights | GGUF (1.5–8-bit, CPU+GPU split) | HF safetensors: BF16/FP16, FP8, AWQ/GPTQ int4, compressed-tensors, NVFP4, … |
| KV cache | contiguous cells, `-c` fixed at start | paged blocks; pool sized from leftover VRAM |
| Batching | slots + continuous batching | continuous batching, chunked prefill, prefix caching, preemption |
| Hardware | CPU, CUDA, Metal, Vulkan, … | CUDA (CC ≥ 7.5), ROCm, XPU, TPU; Linux |
| Offload to CPU | per layer, routine | limited (`--cpu-offload-gb`), slow |

### Architecture (V1 engine)

```
 HTTP clients ──► API server (FastAPI, OpenAI-compatible: /v1/chat/completions, /v1/completions, /metrics, /health)
                      │  tokenization, chat template, detokenization (CPU, separate process)
                      ▼
               EngineCore (busy loop, own process)
               ┌──────────────────────────────────────────────────────────────┐
               │ Scheduler: every step picks which requests run, how many of  │
               │   their tokens (prefill chunks + 1 decode token each), under │
               │   a token budget (--max-num-batched-tokens) and a sequence   │
               │   limit (--max-num-seqs); preempts when blocks run out       │
               │ KVCacheManager: block pool, block tables, prefix-hash cache  │
               └──────────────┬───────────────────────────────────────────────┘
                              ▼
               Workers / ModelRunner (one per GPU; TP ranks exchange activations with NCCL)
                 model forward with paged-attention kernels (FlashAttention / FlashInfer backends),
                 CUDA graphs for decode batches, sampling on GPU
```

Since 2025 vLLM runs only its "V1" engine (the original V0 code path was removed). The engine core runs in its
own process so the scheduler loop is never blocked by HTTP or detokenization work.

## 3. Internal mechanics

### 3.1 PagedAttention

The KV cache is a pool of **blocks**, each holding K and V for `block_size` tokens (default 16) for every layer.
Each sequence owns a **block table** — a list of block IDs, like a page table — and the attention kernel gathers
K/V through it:

```
 logical view (seq A, 37 tokens)          block table A        physical KV pool (GPU)
 [t0..t15][t16..t31][t32..t36 +11 free] → [ 7, 2, 9 ]          [0][1][2:A][3][4][5][6][7:A][8][9:A][10]...
 seq B, 20 tokens                       → [ 4, 1 ]             [1:B] [4:B]
```

Consequences:

- **No pre-reservation.** A sequence holds `ceil(len / 16)` blocks; waste is at most 15 token slots in its last
  block (internal fragmentation), never `max_model_len − len`.
- **Sharing.** Two sequences with the same prefix (system prompt, parallel sampling `n > 1`, beam search) can
  point at the same physical blocks; copy-on-write when they diverge.
- **Preemption.** When the pool is exhausted, the scheduler evicts a running sequence (frees its blocks and later
  recomputes its prefix) instead of failing — throughput degrades gracefully under overload.

### 3.2 Continuous batching and chunked prefill

Every engine step builds one batch from: one decode token for each running sequence, plus *chunks* of waiting
prompts, until the step's token budget `--max-num-batched-tokens` is used. A 10,000-token prompt is therefore
processed over several steps while other users keep receiving tokens (chunked prefill, Lesson 8.2), which keeps
inter-token latency stable. `--max-num-seqs` caps the number of sequences in a step.

### 3.3 Prefix caching

Full blocks are identified by a hash of their tokens (and of all previous blocks). When a new request starts with
the same tokens — a shared system prompt, a multi-turn chat, a RAG template — matching blocks are reused and
their prefill is skipped. `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries` in `/metrics` give the hit
rate. (`--enable-prefix-caching` controls it; in the V1 engine it is on by default according to the docs —
unverified-here, check `vllm serve --help` on your install.)

### 3.4 How vLLM sizes memory: `--gpu-memory-utilization`

At start-up vLLM:

1. loads the weights;
2. runs a **profiling forward pass** with the largest batch the scheduler may build (`--max-num-batched-tokens`)
   and records peak activation memory;
3. captures CUDA graphs for common decode batch sizes (skipped with `--enforce-eager`);
4. gives **all remaining memory up to `gpu_memory_utilization × total VRAM`** to the KV block pool, and logs the
   number of blocks and the "maximum concurrency" for `--max-model-len`-token requests.

So vLLM *takes* most of the GPU on purpose, even for a tiny model; that is where its throughput comes from. The
docs list the default as 0.92 (1.0 with the newer "extensible KV cache" mode). On a shared GPU or a laptop that
also drives a display, lower it. `--kv-cache-memory-bytes` sets the pool size directly instead.

### 3.5 Tensor and pipeline parallelism

- `--tensor-parallel-size N` (`-tp`): split every weight matrix across N GPUs (column-parallel for QKV and
  up-projections, row-parallel for output projections, Megatron-style); two all-reduces per layer synchronize the
  activations. Needs a fast interconnect (NVLink, or PCIe for small N). Use it when the model does not fit on
  one GPU or to cut per-token latency.
- `--pipeline-parallel-size N` (`-pp`): put different layers on different GPUs/nodes; less communication, more
  latency per token. Common across nodes. Module 14 covers both in depth.

### 3.6 Quantization in vLLM

vLLM loads quantized *Hugging Face* checkpoints and detects the method from `quantization_config` in
`config.json` (or `--quantization`). Families supported per its docs: **FP8** (W8A8 on Ada/Hopper/Blackwell; also
online FP8 with `--quantization fp8`), **AWQ** and **GPTQ** int4/int8 (fast Marlin kernels on Ampere+),
**compressed-tensors** (the format `llm-compressor` writes: W4A16, W8A8-INT8/FP8, NVFP4, 2:4 sparsity),
**bitsandbytes**, **GGUF** (experimental, single-file, slower than native formats), **MXFP4/NVFP4** on Blackwell.
KV cache: `--kv-cache-dtype fp8` (and in v0.34 a long list of newer options, e.g. `fp8_e4m3`, `nvfp4`,
`int8_per_token_head`). The AutoAWQ and AutoGPTQ projects that used to produce these checkpoints are archived;
use **GPTQModel** for GPTQ and **llm-compressor** for AWQ/W8A8/FP8/NVFP4 (Module 5).

## 4. Mathematics

**Symbols.** `M` = total VRAM; `u` = `gpu_memory_utilization`; `W` = weight bytes; `A` = peak activation bytes from
profiling; `O` = non-PyTorch overhead (CUDA context, NCCL, CUDA graphs); `k` = KV bytes per token (all layers,
K+V); `b` = block size in tokens; `L_max` = `max_model_len`.

```
KV pool       P      = u·M − W − A − O
blocks        n_blk  = floor(P / (b·k))
max tokens    T      = n_blk · b
concurrency (worst case: every request uses L_max)      = T / L_max
concurrency (typical: mean request length ℓ)            ≈ T / (ℓ + b/2)
```

**Worked example 1 — the reference laptop (6 GiB RTX 1000 Ada), Qwen2.5-0.5B-Instruct, bf16.**
`M = 6.0 GiB`, `u = 0.70` (leave room for the Windows desktop in WSL2), `W = 0.92 GiB`, `A ≈ 0.4 GiB`,
`O ≈ 0.5 GiB`; `k = 12 KiB/token`.
`P = 4.2 − 0.92 − 0.4 − 0.5 ≈ 2.4 GiB` → `T = 2.4 GiB / 12 KiB ≈ 210,000 tokens` → `n_blk ≈ 13,100`.
With `--max-model-len 4096`: worst-case concurrency ≈ 51 sequences; for 500-token chats ≈ 400 (in practice
capped by `--max-num-seqs`). A 0.5B model has a tiny KV footprint: this GPU could serve hundreds of short chats
concurrently — the limit would be compute, not memory.

**Worked example 2 — Llama-3.1-8B-Instruct, bf16, on a 24 GiB GPU.** `k = 128 KiB`, `W = 15.0 GiB`, `u = 0.92`,
`A + O ≈ 2.0 GiB`: `P = 22.1 − 15.0 − 2.0 = 5.1 GiB` → `T ≈ 41,800 tokens`. With `--max-model-len 32768` the log
would report a maximum concurrency of ≈ **1.3×** — one long-context user. With AWQ int4 weights (`W ≈ 5.5 GiB`):
`P ≈ 14.6 GiB` → 119,600 tokens → 3.6× at 32K, or ~58 users at 2K tokens each. With `--kv-cache-dtype fp8` the
token capacity doubles again. This is the core vLLM capacity calculation; Module 15.5 turns it into capacity
planning.

**Fragmentation, contiguous vs paged.** With contiguous per-sequence reservation the expected waste per
sequence is `L_max − ℓ`; with paging it is `≤ b − 1`, on average `(b − 1)/2 = 7.5` tokens. For `L_max = 4096`,
`ℓ = 2111` (the simulator's workload below): contiguous wastes 48 % of the reservation, paged 0.4 %.

## 5. Practical implementation

### 5.1 Simulate PagedAttention and continuous batching (runs anywhere)

[`code/paged_kv_sim.py`](code/paged_kv_sim.py) serves the same 200 random requests (prompt + output up to
4,096 tokens) from a 4 GiB KV budget with three schedulers: **static** batching with contiguous reservation,
**continuous** batching with contiguous reservation (≈ llama-server slots), and **paged** continuous batching
(≈ vLLM). One simulation step = one decode iteration of the running batch.

```bash
~/llm-lab/venv/Scripts/python modules/09-runtimes/code/paged_kv_sim.py
```

Output on the reference machine:

```
Qwen2.5-7B: 56 KiB of fp16 KV per token -> 4.0 GiB holds 74,898 tokens
workload: 200 requests, mean prompt+output 2111 tokens, max_model_len 4096
contiguous reservation fits 18 sequences at once; paged could fit ~35 average-length sequences

scheduler      steps  mean batch   KV used  preempted  speed-up
static         22239         8.8      21%          0     1.00x
continuous     11555        16.9      41%          0     1.92x
paged           5797        35.0      84%        171     3.84x

Steps are decode iterations. If one iteration costs about the same for batch 1..64 (decode is
bandwidth-bound, Lesson 3.4), fewer steps = proportionally more tokens/s for the whole server.
```

Reading it:

- **Static batching** keeps only 8.8 sequences busy on average: batches shrink as short requests finish and
  nobody may join. KV utilization 21 %.
- **Continuous batching** refills a slot the moment it frees: 1.92× fewer steps. But each sequence still
  reserves 4,096 tokens, so only 18 fit and 59 % of the memory is reserved-but-empty.
- **Paging** holds 35 sequences in the same memory (84 % used) — another 2× — at the cost of 171 preemptions,
  because this toy admits greedily and evicts later; vLLM's scheduler is more careful (it admits a request only
  when the blocks for its prompt are free and keeps a small watermark), so real preemption counts are lower.
- The "speed-up" assumes a decode step costs the same at batch 9 and batch 35. On a real GPU that is close to
  true for small batches (bandwidth-bound, Lesson 3.4) and stops being true when batches become compute-bound;
  the paper's measured gains (2–4× over the best earlier systems) are in the same range as the toy's.

### 5.2 Install and serve (🔒 Linux / WSL2)

[`code/vllm_wsl2_setup.sh`](code/vllm_wsl2_setup.sh) contains the full sequence. The essential commands,
verified against the vLLM installation and engine-arguments docs (stable v0.34.x, read 2026-12-04) — **not
executed here**:

```bash
# inside WSL2 Ubuntu (the Windows NVIDIA driver provides CUDA; nvidia-smi must work in WSL)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 --seed ~/vllm-env && source ~/vllm-env/bin/activate
uv pip install vllm --torch-backend=auto

vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization 0.70 --max-num-seqs 32 \
  --generation-config vllm --port 8000
```

| Flag | Why this value on a 6 GiB laptop GPU |
|---|---|
| `--revision <sha>` | reproducible: the exact commit the rest of the course uses |
| `--dtype bfloat16` | the checkpoint's dtype; Ada supports bf16 |
| `--max-model-len 4096` | otherwise 32,768 from `config.json`; a smaller value lets vLLM size fewer CUDA-graph/activation buffers and report higher concurrency |
| `--gpu-memory-utilization 0.70` | the docs' default (0.92) would leave too little for the WDDM desktop and the WSL2 overhead |
| `--max-num-seqs 32` | caps the batch; keeps CUDA-graph capture and activation memory small |
| `--generation-config vllm` | ignore `generation_config.json`; by default (`auto`) vLLM applies the repo's sampling defaults (Qwen: T 0.7, top_p 0.8, top_k 20, repetition_penalty 1.1) to requests that do not set them |

**Expected behaviour** (from the docs, not observed here): the log shows the weights loading (~0.9 GiB), a memory
profiling step, CUDA-graph capture, then a line with the KV-cache size in tokens and the maximum concurrency for
4,096-token requests, and finally the server listening on `:8000`. `nvidia-smi` then shows ~70 % of the GPU in
use regardless of load — that is the pre-allocated block pool, not a leak.

Then, from WSL2 or from Windows (WSL2 forwards `localhost`):

```bash
curl -s http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "Qwen/Qwen2.5-0.5B-Instruct", "max_tokens": 64, "temperature": 0,
  "messages": [{"role":"system","content":"You are a concise assistant."},
               {"role":"user","content":"Explain in two sentences what a KV cache is."}]}'
curl -s http://localhost:8000/metrics | grep -E "^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc)"
```

The course benchmark (Project P5) talks to it unchanged — it skips vLLM gracefully when nothing listens on
`:8000`, which is what happened on the reference machine:

```
[vllm] skipped: vLLM not reachable at http://127.0.0.1:8000 (🔒 needs Linux/WSL2; see Lesson 9.3)
```

```bash
~/llm-lab/venv/Scripts/python projects/p5-inference-benchmark/bench.py --backends vllm --vllm-url http://localhost:8000
```

vLLM also has its own load generator (flags verified in the `vllm bench serve` docs):

```bash
vllm bench serve --model Qwen/Qwen2.5-0.5B-Instruct --dataset-name random \
  --random-input-len 256 --random-output-len 128 --num-prompts 200 --request-rate 8
```

### 5.3 Offline (batch) inference from Python (🔒)

For dataset-scale jobs — evaluation, synthetic data, embeddings — skip HTTP and use the `LLM` class; vLLM
batches all prompts internally:

```python
from vllm import LLM, SamplingParams
llm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct", max_model_len=4096, gpu_memory_utilization=0.70)
params = SamplingParams(temperature=0.0, max_tokens=64)
msgs = [[{"role": "user", "content": f"Give one fact about the number {i}."}] for i in range(1000)]
outs = llm.chat(msgs, params)          # applies the chat template, returns RequestOutput objects
print(outs[0].outputs[0].text)
```

### 5.4 Monitoring

Prometheus metrics at `GET /metrics` (names from the vLLM metrics docs):

| Metric | Type | Use |
|---|---|---|
| `vllm:num_requests_running` / `vllm:num_requests_waiting` | gauge | load; waiting > 0 for long = saturated |
| `vllm:kv_cache_usage_perc` | gauge (1 = 100 %) | near 1 → preemptions coming |
| `vllm:num_preemptions` | counter | should stay ~flat; growth = KV pool too small |
| `vllm:time_to_first_token_seconds` | histogram | TTFT SLO |
| `vllm:inter_token_latency_seconds` | histogram | streaming smoothness |
| `vllm:request_time_per_output_token_seconds` | histogram | per-request decode speed |
| `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries` | counters | prefix-cache hit rate |

## 6. Performance implications

- **Throughput scales with concurrency** until the step becomes compute-bound or the KV pool is full. For one
  user, a well-tuned llama.cpp on the same GPU is usually as fast or faster at decode (it uses low-bit GGUF;
  vLLM's int4 kernels are tuned for batches); vLLM wins as soon as several users are active.
- **Memory is pre-allocated**: vLLM's VRAM use does not tell you its load; `kv_cache_usage_perc` does.
- **Start-up is slow**: weight load + profiling + CUDA-graph capture + (optionally) `torch.compile` take tens of
  seconds to minutes. `--enforce-eager` starts faster and saves memory but decodes more slowly.
- **Small GPUs**: on 6–8 GiB cards vLLM can serve ≤3B models in bf16 or 7–8B models in AWQ/GPTQ int4 with short
  contexts; llama.cpp's CPU offload and more compact GGUF quants stretch further.
- **Tuning knobs, in order**: `--max-model-len` (as small as your use case allows), `--gpu-memory-utilization`
  (as high as is safe), `--kv-cache-dtype fp8` (2× tokens; check quality), quantized weights (frees memory for KV),
  `--max-num-seqs` and `--max-num-batched-tokens` (latency vs throughput), prefix caching for shared prompts,
  `-tp` across GPUs.

## 7. Experiments

1. **Simulator sweep.** Run `paged_kv_sim.py --kv-gib 1,2,8` (one at a time) and `--max-len 1024,16384`. When does
   paging stop helping? (When memory is not the constraint: large `--kv-gib`, short `max-len`.)
2. **Block size.** `--block 1, 16, 128`. Why does vLLM not use block size 1? (Kernel efficiency: gathers of tiny
   blocks are slow, block tables grow; the toy only counts memory.)
3. 🔒 **Capacity check.** Start vLLM with `--max-model-len 4096` and `32768`; compare the logged KV tokens and
   "maximum concurrency" with Section 4's formula.
4. 🔒 **P5 against vLLM** at concurrency 1/2/4/16 (`--concurrency 1 2 4 16`), then the same for llama.cpp with
   `-np 16`. Plot aggregate tok/s vs concurrency for both.
5. 🔒 **Prefix caching.** Send 50 requests sharing a 2,000-token system prompt; watch the prefix-cache hit counters
   and TTFT, with prefix caching on and off.

## 8. Common mistakes

- **Running on native Windows** — not supported; use WSL2 or Docker with the NVIDIA runtime.
- **OOM at start-up on small GPUs** with default `--gpu-memory-utilization` and a 32K–128K `max_model_len` from
  the model config. Lower both.
- **Assuming VRAM use means load** — the pool is pre-allocated.
- **Forgetting `generation_config.json`**: vLLM applies the repo's sampling defaults unless the request overrides
  them or you pass `--generation-config vllm`. Comparisons with other engines silently use different samplers.
- **Serving a GGUF through vLLM for speed** — GGUF support is experimental; use the safetensors/AWQ/FP8 release.
- **Benchmarking one request at a time** and concluding vLLM is "not faster" — its advantage is concurrency.
- **Exposing the port without `--api-key`** (or a gateway).

## 9. Best practices

- Pin the vLLM version and the model `--revision`; record the logged KV capacity with every benchmark.
- Size `--max-model-len` to the real 99th-percentile request, not the model's maximum.
- Prefer pre-quantized checkpoints in formats vLLM has fast kernels for (FP8 on Ada/Hopper, AWQ/GPTQ via Marlin,
  compressed-tensors) over on-the-fly quantization.
- Monitor `kv_cache_usage_perc`, waiting requests and preemptions; alert before preemptions climb.
- Benchmark with realistic arrival patterns (`vllm bench serve --request-rate`), not only closed-loop bursts.

## 10. Knowledge checks

1. Why does contiguous KV reservation waste memory, and how much does paging waste per sequence?
2. A 24 GiB GPU, `u = 0.9`, weights 14 GiB, activations+overhead 2 GiB, `k = 128 KiB/token`, `b = 16`. How many
   blocks, and how many 8,192-token requests can run at once?
3. What happens in vLLM when the block pool is exhausted mid-generation?
4. Why might vLLM produce different "default" output from llama-server for the same request with no
   `temperature` field?
5. *Exercise:* add a fourth scheduler to `paged_kv_sim.py`: paged with *admission control* (admit only if the
   prompt's blocks plus a 5 % watermark are free). Compare preemptions and steps with plain paging.
6. *Exercise:* extend `paged_kv_sim.py` to model prefix sharing: 50 % of requests share a 1,000-token prefix;
   shared blocks are counted once. How many more sequences fit?

<details>
<summary>Answers</summary>

1. Each sequence reserves `max_model_len` slots up front although most requests are much shorter, and the
   unused tail cannot be lent to others; paging allocates 16-token blocks on demand, wasting at most 15 slots
   (≈ 7.5 on average) per sequence.
2. `P = 0.9 × 24 − 14 − 2 = 5.6 GiB`; one block = `16 × 128 KiB = 2 MiB` → `5.6 × 1024 / 2 ≈ 2,867` blocks
   = 45,875 tokens → `45,875 / 8,192 ≈ 5.6` → 5 full-length requests.
3. The scheduler preempts one or more running sequences (the most recently admitted first), frees their blocks
   and re-queues them; they are recomputed (re-prefilled) when resumed. Nothing fails, but those requests'
   latency grows.
4. vLLM's default `--generation-config auto` applies `generation_config.json` sampling (Qwen: T 0.7, top_p 0.8,
   top_k 20, repetition_penalty 1.1); llama-server uses its own defaults (T 0.8, top_k 40, top_p 0.95, min_p 0.05).
5. In `simulate`, for `mode == "paged_ac"` admit only if `reserved(running + [q]) + ceil(q.prompt/16)*16
   <= 0.95 * capacity`; preemptions drop to near zero and steps rise slightly (fewer concurrent sequences), a
   better trade in real systems where preemption costs recomputation.
6. Count the shared prefix blocks once per distinct prefix in `reserved()`. With 1,000 of ~2,100 average tokens
   shared by half the requests, about 25–30 % more sequences fit; real systems see this as prefix-cache hits.

</details>

## References

- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023:
  https://arxiv.org/abs/2309.06180
- vLLM docs (stable, read 2026-12-04): installation https://docs.vllm.ai/en/stable/getting_started/installation/gpu.html ,
  engine arguments https://docs.vllm.ai/en/stable/configuration/engine_args.html ,
  metrics https://docs.vllm.ai/en/stable/usage/metrics.html , `vllm bench serve` https://docs.vllm.ai/en/stable/cli/bench/serve.html
- vLLM repository and releases (v0.34.0, 2026-11-16): https://github.com/vllm-project/vllm/releases
- Yu et al., "Orca" (iteration-level scheduling), OSDI 2022: https://www.usenix.org/conference/osdi22/presentation/yu
- Shoeybi et al., "Megatron-LM" (tensor parallelism), 2019: https://arxiv.org/abs/1909.08053
- llm-compressor: https://github.com/vllm-project/llm-compressor ; GPTQModel: https://github.com/ModelCloud/GPTQModel

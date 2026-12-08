# Project P5 — Local inference benchmark

## Goal

Benchmark llama.cpp, Ollama, Hugging Face Transformers and, when reachable, vLLM on the same model with identical
prompts, greedy decoding and token budget. For each backend it measures:

- streaming **TTFT**
- **decode tok/s per request**
- **end-to-end latency**
- **aggregate throughput** at concurrency 1, 2 and 4

Each cell is repeated and reported as mean ± stdev. Every cell is logged with `save_result("inference_benchmark")`,
and the run prints a comparison table.

## Background

The project builds on these lessons:

- 9.1–9.4: the runtimes
- 9.6: the fair-comparison checklist and `runtime_clients.py`
- 8.2: continuous batching

## Architecture

```
config.json --> for backend in backends:
                  with backend(name):                # starts llama-server (-np = max concurrency) and stops it,
                                                     # loads Transformers, or checks Ollama/vLLM are reachable;
                                                     # vLLM unreachable -> skipped with a message
                    warm-up request
                    for conc in [1,2,4]:
                      repeat R times: burst(call, conc)  # conc threads, each a streaming request on a PROMPT
                      summarize() -> mean/sd of TTFT, decode tok/s/req, latency, aggregate tok/s
                      save_result("inference_benchmark", cell)
print table
```

**Definitions:**

| Metric | Definition |
|---|---|
| TTFT | time from submitting the request to the first content token (client side) |
| decode | `(new_tokens − 1) / (t_last − t_first)` |
| aggregate | all tokens generated in the burst / wall time of the burst |

The clients come from `modules/09-runtimes/code/runtime_clients.py`. llama.cpp and vLLM use the OpenAI streaming API
with `include_usage`. Ollama uses `/api/chat`. Transformers runs in-process behind a lock, so its requests are
served one at a time.

## Step-by-step build

1. Reuse the Lesson 9.6 clients. Make sure one shared `httpx.Client` is created outside the timing; creating a new
   client per request added about 0.4 s to every TTFT on Windows.
2. `burst(call, n)`: submit `n` requests at once with a `ThreadPoolExecutor`, timestamp each one, and return results
   plus wall time.
3. `summarize(reps)`: compute mean and sample stdev for each metric across repetitions.
4. `backend()` context manager:
   - **llama.cpp:** `-c ctx×maxconc -np maxconc`, so every slot keeps the full per-request context.
   - **Ollama:** check that it is up; its config is not changed.
   - **Transformers:** load in bf16.
   - **vLLM:** check `/v1/models`, or skip.
5. Print the table and log each cell.

## How to run

```bash
python tools/gpu_lock_run.py python projects/p5-inference-benchmark/bench.py
python tools/gpu_lock_run.py python projects/p5-inference-benchmark/bench.py --backends llama.cpp ollama --concurrency 1 4 --repeats 5
# 🔒 vLLM in WSL2 (Lesson 9.3): vllm serve Qwen/Qwen2.5-0.5B-Instruct --max-model-len 4096 --gpu-memory-utilization 0.6
python projects/p5-inference-benchmark/bench.py --backends vllm --vllm-url http://localhost:8000
```

**Configuration and limits:**

- The defaults in `config.json`: 64 max tokens, concurrency 1/2/4, 3 repeats, the Q4_K_M GGUF for llama.cpp,
  `qwen2.5:0.5b` for Ollama, bf16 Transformers.
- The vLLM path has **not been run on the reference machine** (Windows; no vLLM server).

## Expected output (reference machine, Qwen2.5-0.5B, vLLM skipped)

```
backend       conc           TTFT ms    decode tok/s/req       latency s     aggregate tok/s
--------------------------------------------------------------------------------------------
llama.cpp        1             7 ± 1         234.4 ± 1.7     0.14 ± 0.00         221.8 ± 0.7
llama.cpp        2            19 ± 9        199.7 ± 15.0     0.26 ± 0.04        294.0 ± 16.8
llama.cpp        4           29 ± 12         111.3 ± 2.1     0.45 ± 0.01         252.7 ± 2.1
ollama           1            16 ± 1         239.0 ± 1.5     0.13 ± 0.00         207.3 ± 3.3
ollama           2          139 ± 50         220.2 ± 3.2     0.34 ± 0.05         207.1 ± 3.3
ollama           4          271 ± 43         229.9 ± 1.4     0.44 ± 0.05         211.5 ± 0.6
transformers     1            50 ± 3          23.8 ± 0.6     1.40 ± 0.03          23.6 ± 0.5
transformers     2          793 ± 56          22.5 ± 1.2     2.93 ± 0.17          22.1 ± 1.3
transformers     4        2749 ± 146          22.7 ± 0.7     4.57 ± 0.22          22.6 ± 0.8
```

**Interpretation:**

- **llama.cpp** batches concurrent requests in its slots. Aggregate throughput rises from 222 to 294 tok/s at
  concurrency 2, and TTFT stays under 30 ms. At concurrency 4, per-request decode halves (111 tok/s) and aggregate
  throughput drops to 253 tok/s. For a 0.5B model on this GPU, batch overheads outweigh the bandwidth saved beyond a
  batch of 2.
- **Ollama** uses the same engine, but its default `OLLAMA_NUM_PARALLEL` is 1 here, so requests **queue**:
  - per-request decode stays around 230 tok/s;
  - aggregate throughput stays flat at around 207–212 tok/s;
  - TTFT grows with queue position (139 ms, then 271 ms).

  Raising `OLLAMA_NUM_PARALLEL` (Lesson 9.2, documented command) would let it batch like llama.cpp.
- **Transformers** with a lock is one request at a time. Throughput is flat at about 23 tok/s, and TTFT at
  concurrency 4 is 2.7 s of pure queueing. Plain `generate()` is not a server; use vLLM, or batched `generate`, to
  serve concurrent users.

## Extension ideas

- Add concurrency 8/16 and plot aggregate throughput against p95 latency.
- Vary prompt length (32 / 512 / 4,096 tokens) to separate prefill from decode effects.
- Add LM Studio (OpenAI endpoint at `:1234`) or SGLang as a backend. Each takes about five lines with
  `openai_chat_stream`.
- Report p50/p95 latency instead of only mean ± sd.

## Evaluation rubric

| Criterion | Points |
|---|---|
| Fairness: same model family, prompts, template, greedy decoding, max tokens; precision reported | 20 |
| Correct streaming TTFT and decode-rate definitions, with warm-up | 20 |
| Concurrency bursts and aggregate throughput computed correctly | 15 |
| Repeats with mean ± stdev; results saved with `save_result` | 15 |
| Optional backends skipped gracefully (vLLM); servers always stopped | 10 |
| Interpretation of the table (batching vs queueing, launch-bound Transformers) | 15 |
| Code clarity and README | 5 |

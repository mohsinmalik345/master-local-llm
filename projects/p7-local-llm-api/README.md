# P7 — Local LLM API

**After:** Module 15 · **Builds on:** M09 (llama.cpp), M13 (benchmarking), M15 (deployment)

## Goal

An OpenAI-compatible HTTP service in front of a real local model, with the features a shared deployment needs:
streaming, auth, per-key rate limits, a bounded queue, metrics, health/readiness probes, structured logs, and a
graceful shutdown.

## Architecture

```
client (httpx, SSE) ──► P7 gateway (FastAPI, server.py) ──► backend
                          auth → rate limit → queue/semaphore     ├─ LlamaServerBackend → llama-server :8081 (primary)
                          /metrics /health /ready, JSON logs      ├─ TransformersBackend (in-process, thread + streamer)
                                                                  └─ FakeBackend (tests)
```

| File | Role |
|---|---|
| `server.py` | `create_app(settings, backend)`: endpoints, auth (`hmac.compare_digest`), `TokenBucket`, admission queue, Prometheus metrics, drain on shutdown |
| `backends.py` | the three backends behind one async `stream()` interface |
| `client.py` | streaming client (prints tokens, TTFT, tok/s) and concurrency test |
| `Dockerfile`, `docker-compose.yml`, `prometheus.yml` | container deployment: llama-server (CUDA) + API + Prometheus |
| `../../tests/test_deploy.py` | 7 TestClient tests with the fake backend |

## Step-by-step build

1. **Schema.** Pydantic `ChatRequest` validates the OpenAI chat-completions body (non-empty messages, `max_tokens ≥ 1`,
   `temperature` 0–2). Extra limits: `P7_MAX_TOKENS_LIMIT`, `P7_MAX_PROMPT_CHARS`.
2. **Backend interface.** Each backend yields `{"type":"delta","text"}` events and one `{"type":"done",...}` with token
   counts. The HTTP layer builds both the JSON and the SSE response from the same events.
3. **Streaming.** SSE chunks `data: {"object":"chat.completion.chunk",...}\n\n`, first chunk carries the role, a usage chunk
   if `stream_options.include_usage`, then `data: [DONE]`. Errors after headers are sent go in-band.
4. **Policy.** 401 for bad keys; 429 + `Retry-After` from a per-key token bucket; 503 + `Retry-After` when the queue is
   full or a request waits longer than `P7_QUEUE_TIMEOUT_S`; 503 for backend unavailable / CUDA OOM.
5. **Observability.** `p7_time_to_first_token_seconds`, `p7_decode_tokens_per_second`, `p7_queue_depth`,
   `p7_in_flight_requests`, `p7_requests_total{status}`, `p7_gpu_memory_used_bytes` (nvidia-smi, cached 5 s). One JSON
   log line per request with a hashed key id; prompt text only if `P7_LOG_PROMPTS=1`.
6. **Lifecycle.** Lifespan loads (Transformers backend: loads + warm-up generate), `/ready` turns 200 only then; on
   shutdown uvicorn stops accepting connections and in-flight streams get `P7_DRAIN_TIMEOUT_S` to finish; the
   `draining` flag (503 on `/ready` and on any late request) is a safety net behind that.
   The Transformers backend serialises generations (`max_parallel=1`) and stops generating when the client
   disconnects (a `StoppingCriteria` checks a cancel event).

## How to run

```bash
# 1. upstream: llama-server with the course GGUF (4 slots, continuous batching, metrics)
~/llm-lab/llama.cpp/llama-server -m ~/llm-lab/models/gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf \
    -ngl 99 -c 8192 -np 4 --host 127.0.0.1 --port 8081 --metrics
# 2. gateway
P7_API_KEYS=dev-key-1 python projects/p7-local-llm-api/server.py --port 8000
#    alternative in-process backend: P7_BACKEND=transformers ... (loads Qwen/Qwen2.5-0.5B-Instruct)
# 3. client
python projects/p7-local-llm-api/client.py --key dev-key-1
python projects/p7-local-llm-api/client.py --key dev-key-1 --concurrency 8 --requests 16 --max-tokens 64
curl -s localhost:8000/metrics | grep p7_
# tests (no model)
python -m pytest tests/test_deploy.py -q
```

On the reference machine run steps 1–3 through `tools/gpu_lock_run.py` when other jobs share the GPU.
Docker (🔒 requires Docker with NVIDIA Container Toolkit / WSL2 GPU): `P7_API_KEYS=... docker compose up -d`.

## Expected output on the reference machine

Unit tests (run):

```
$ python -m pytest tests/test_deploy.py -q
.......                                                                  [100%]
7 passed in 1.04s
```

The end-to-end run against llama-server, the streaming client and the concurrency test have **not yet been run on
the reference machine**, and the Docker stack has not been run (Docker Desktop is stopped). Record your own
numbers: TTFT p50/p95, aggregate tok/s and status-code counts at concurrency 1, 4, 8.

## Extension ideas

- Prompt-prefix-aware routing across several llama-server replicas; per-key token (not request) budgets.
- OpenTelemetry tracing; a Grafana dashboard over the Prometheus metrics.
- `/v1/completions` and `/v1/embeddings`; model hot-swap with a versioned `P7_MODEL_NAME`.
- A slot reaper for the stream-disconnect edge case noted in `server.py`.

## Evaluation rubric

| Criterion | Points |
|---|---|
| OpenAI-compatible stream and non-stream responses (an OpenAI SDK client works unchanged) | 20 |
| Auth, rate limiting, bounded queue with correct 401/429/503 + Retry-After | 20 |
| Metrics and logs that answer "why is it slow?" (TTFT, queue depth, tok/s) without leaking prompts | 15 |
| Health vs readiness, warm-up, graceful drain, OOM recovery | 15 |
| Tests pass; load test numbers recorded with hardware and config | 15 |
| Reproducible deployment (pinned versions/digests, model volume, restart policy) | 15 |

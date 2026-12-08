# Module 15 — Production deployment

Effort: 10–12 h · Level 4 · Depends on: M09, M13

Turn a local model into a service other programs and people can rely on: an OpenAI-compatible streaming API,
admission control, auth and rate limits, metrics and probes, containers, graceful shutdown, recovery, and
capacity planning. The working code is Project 7 (`projects/p7-local-llm-api/`).

## Objectives

- Serve chat completions as JSON and SSE streams; measure TTFT and decode speed.
- Bound concurrency with slots + a bounded queue; return 401/429/503 with `Retry-After` correctly.
- Expose Prometheus metrics, structured logs without prompts, liveness vs readiness.
- Deploy with Docker/Compose (GPU, model volumes, pinned versions), drain on shutdown, survive CUDA OOM.
- Size hardware for N users with Little's law and `llmlab.vram`.

## Lessons

| # | Lesson |
|---|---|
| 15.1 | [Inference APIs & streaming](01-inference-apis-streaming.md) |
| 15.2 | [Concurrency, queues, limits, auth](02-concurrency-queues-limits-auth.md) |
| 15.3 | [Observability & health](03-observability-health.md) |
| 15.4 | [Docker, lifecycle & recovery](04-docker-lifecycle-recovery.md) |
| 15.5 | [Capacity planning](05-capacity-planning.md) |

## Prerequisites & track notes

M09 (llama.cpp server), M13 (benchmarking). The API code runs on every track; Docker GPU deployment needs Linux +
NVIDIA Container Toolkit or Windows Docker Desktop with WSL2 (🔒 not run on the reference machine).

## How to run

```bash
python -m pytest tests/test_deploy.py -q                         # 7 tests, fake backend, ~1 s
python modules/15-deployment/code/capacity_planner.py --users 50
# live service: see projects/p7-local-llm-api/README.md (not yet run end-to-end on the reference machine)
```

## Checkpoint

Given a model, a GPU and a user count: estimate concurrent sequences, KV per session, max batch and replicas; launch
llama-server + the P7 gateway with matching slots; prove it with a streaming load test and read TTFT p95, queue depth
and tok/s from `/metrics`.

## References

- llama.cpp server README. https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- vLLM OpenAI-compatible server. https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html
- Prometheus histograms. https://prometheus.io/docs/practices/histograms/
- NVIDIA Container Toolkit. https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html

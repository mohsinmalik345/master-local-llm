# Lesson 15.3 — Observability & health

> **Track notes:** All tracks; GPU memory metrics need `nvidia-smi` (NVIDIA). **Prerequisites:** 15.2, 13.2.
> **Effort:** 1.5 h.

## 1. Learning objectives

1. Pick the metrics that explain serving latency: TTFT, decode tok/s, queue depth/wait, in-flight, status codes, GPU memory.
2. Expose them in Prometheus format and read histograms as percentiles.
3. Write structured logs without prompt leakage; separate liveness from readiness.

## 2. Conceptual explanation

Each cause of "it's slow" has a metric. High **queue wait** → too few slots/replicas. High **TTFT** with low queue
wait → long prompts or slow prefill. Low **decode tok/s** → too many concurrent sequences on a bandwidth-bound GPU, or
partial CPU offload. Rising **503s** → overload or backend failure. **GPU memory** near total → OOM risk.

**Liveness** (`/health`): is the process alive? If not, restart. **Readiness** (`/ready`): can it serve now? A loading
or draining server is alive but not ready — stop routing to it, do not restart it. llama-server's `/health` already
returns 503 while the model loads.

## 3. Internal mechanics

P7 metrics (`prometheus_client`, one `CollectorRegistry` per app):

| Metric | Type | Meaning |
|---|---|---|
| `p7_requests_total{status}` | counter | 200/400/401/429/499/500/503 |
| `p7_time_to_first_token_seconds` | histogram | arrival → first token (includes queue) |
| `p7_queue_wait_seconds` | histogram | arrival → slot |
| `p7_decode_tokens_per_second` | histogram | per request (n−1)/(t_end − t_first) |
| `p7_request_duration_seconds` | histogram | whole request |
| `p7_prompt_tokens_total`, `p7_completion_tokens_total` | counter | token volume |
| `p7_queue_depth`, `p7_in_flight_requests`, `p7_ready` | gauge | current state |
| `p7_gpu_memory_used_bytes{gpu}`, `…_total_bytes` | gauge | `llmlab.hardware.nvidia_smi()`, cached 5 s |

llama-server exposes its own metrics with `--metrics` (b12952 help); scrape both (`prometheus.yml` in P7). NVML
(`nvidia-ml-py`) is the in-process alternative to the `nvidia-smi` subprocess.

Logs: one JSON line per request — `rid`, hashed key id, status, token counts, `ttft_s`, `duration_s`. Message text only
with `P7_LOG_PROMPTS=1`: prompts may hold personal or confidential data.

## 4. Mathematics

Prometheus estimates quantiles by linear interpolation inside a bucket:
`histogram_quantile(0.95, rate(p7_time_to_first_token_seconds_bucket[5m]))`; error ≤ bucket width.

**Worked example.** Buckets ≤0.5 s: 900, ≤1 s: 980, total 1,000. Rank 950 is 50/80 into (0.5, 1] → p95 ≈ 0.81 s.
Aggregate decode rate = `rate(p7_completion_tokens_total[1m])`.

## 5. Practical implementation

```bash
curl -s localhost:8000/ready     # {"ready": true, "draining": false, "backend": "llama"}
curl -s localhost:8000/metrics | grep -E "p7_(time_to_first|queue_depth|requests_total)"
```

Output on the reference machine: `test_rate_limit_and_metrics` asserts `p7_requests_total{status="429"} 1.0` and
`p7_in_flight_requests 0.0` (slots released); suite `7 passed in 1.04s`. Live scrape: not yet run on the reference
machine.

## 6. Performance implications

Metric updates cost microseconds. `nvidia-smi` is a subprocess (tens–hundreds of ms), hence the 5 s cache. Logging
counts and hashes is cheap; logging prompts costs I/O and creates a sensitive data store.

## 7. Experiments

1. Run the P7 concurrency test while scraping `/metrics`; watch queue depth and queue-wait p95 rise.
2. Write PromQL for the 499 (client cancelled) ratio; what does a rising value suggest?

## 8. Common mistakes

- Liveness = readiness: the orchestrator kills a server still loading a large model.
- Averages instead of percentiles.
- Measuring TTFT from slot acquisition (hides queueing).
- Logging prompts or keys.

## 9. Best practices

- Alert on symptoms (TTFT p95, 5xx rate); dashboard causes (queue, tok/s, GPU memory).
- Expose model name, quant and revision (labels or a build-info metric) to tie regressions to deployments.

## 10. Knowledge checks

1. TTFT high, queue wait near zero: likely cause?
2. Why does a loading model return 503 on `/ready` but 200 on `/health`?

<details><summary>Answers</summary>

1. Prefill: long prompts or slow prefill (offload, small batch), not lack of slots.
2. Healthy process (don't restart) that cannot serve yet (don't route).

</details>

## References

- Prometheus, Histograms and summaries. https://prometheus.io/docs/practices/histograms/
- prometheus_client. https://github.com/prometheus/client_python
- Kubernetes, liveness/readiness/startup probes. https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/
- NVIDIA NVML API. https://docs.nvidia.com/deploy/nvml-api/
- llama.cpp server README. https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md

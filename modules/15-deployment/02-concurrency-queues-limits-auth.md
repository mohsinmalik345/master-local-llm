# Lesson 15.2 — Concurrency, queues, limits, auth

> **Track notes:** All tracks (pure Python). **Prerequisites:** 15.1, 8.2 (continuous batching). **Effort:** 2 h.

## 1. Learning objectives

1. Explain why an LLM server must bound concurrency, and how continuous batching sets the bound.
2. Implement admission control: backend slots + a bounded queue with backpressure (503 + `Retry-After`).
3. Implement per-key token-bucket rate limiting and API-key auth with constant-time comparison.

## 2. Conceptual explanation

A GPU serves a fixed number of sequences efficiently at once: llama-server has `-np/--parallel` **slots** with
continuous batching (`-cb`, default on); vLLM has `--max-num-seqs`. Beyond that, requests wait. An unbounded queue
makes everyone slower until clients time out and retry — a retry storm. **Admission control** fixes it: a fixed number
of in-flight generations, a short bounded queue, and fast rejection when full (**backpressure**: 503 with
`Retry-After`). **Rate limiting** keeps one key from monopolising the server; **authentication** decides who may call.
Both run before the queue, so rejections cost microseconds, not GPU time.

## 3. Internal mechanics

P7 request path (`server.py`):

```
auth (401) → per-key token bucket (429) → draining? (503) → size checks (400)
  → queue full? (503) → wait ≤ P7_QUEUE_TIMEOUT_S for a slot (else 503) → generate → release slot
```

- **Slots:** `asyncio.Semaphore(min(P7_MAX_CONCURRENCY, backend.max_parallel))`. Match llama-server `-np` so work never
  queues invisibly upstream. The Transformers backend reports `max_parallel = 1`.
- **Release exactly once:** streams end normally, by error, or by disconnect; an idempotent `release()` is called on
  every path so slots never leak.
- **Auth:** `Authorization: Bearer <key>` compared with `hmac.compare_digest` against **every** key, so timing does not
  reveal matching prefixes. Logs carry `sha256(key)[:8]`, never the key.

## 4. Mathematics

Token bucket: `tokens(t) = min(burst, tokens(t0) + rate·(t − t0))`; allow if ≥ 1, else wait `(1 − tokens)/rate`.

**Worked example.** `P7_RATE_PER_MIN=60, P7_BURST=10`: 10 instant requests, then 1/s; the 11th immediate one gets 429
with `Retry-After: 2` (≈1 s, rounded up).

Queue sizing: 4 slots × 8 s per request → 0.5 req/s served. A 16-deep queue means the last waiter waits ≈ 32 s, longer
than users tolerate — size `P7_MAX_QUEUE` and `P7_QUEUE_TIMEOUT_S` (default 30 s) together.

## 5. Practical implementation

```python
wait = limiter.take(key)
if wait:
    return openai_error(429, "rate limit exceeded", "rate_limit_error", {"Retry-After": str(int(wait) + 1)})
if state["waiting"] >= s.max_queue:
    return openai_error(503, "server busy: queue full", "overloaded", {"Retry-After": "2"})
state["waiting"] += 1
try:
    await asyncio.wait_for(slots.acquire(), timeout=s.queue_timeout_s)
finally:
    state["waiting"] -= 1
```

Output on the reference machine: `test_rate_limit_and_metrics` (burst 2) gives `[200, 200, 429]` and a second key
still gets 200; `test_backend_unavailable_maps_to_503` proves the slot is released after an error; suite
`7 passed in 1.04s`. Live load test (not yet run on the reference machine):

```bash
python projects/p7-local-llm-api/client.py --key dev-key-1 --concurrency 8 --requests 16 --max-tokens 64
```

## 6. Performance implications

More slots raise aggregate throughput (weights read once per step for all sequences) but lower per-user tok/s and
need KV memory per slot (llama-server shares `-c` across `-np` slots). Early rejection keeps p95 bounded for admitted
users; an unbounded queue converts overload into timeouts for everyone.

## 7. Experiments

1. `P7_BACKEND=fake P7_MAX_CONCURRENCY=2 P7_MAX_QUEUE=2`, 10 concurrent requests: count 200 vs 503.
2. llama-server `-np 1` vs `-np 4` at client concurrency 4: compare TTFT p95 and aggregate tok/s.

## 8. Common mistakes

- `==` for key comparison; logging keys or prompts.
- Gateway concurrency above upstream slots.
- 500 for overload instead of 503/429 + `Retry-After`.
- Leaking slots on disconnect.

## 9. Best practices

- Keys from environment/secret files, rotated; TLS via a reverse proxy when traffic leaves localhost.
- Bind to 127.0.0.1 unless exposure is intended (llama-server's default `--host`).
- Consider token-based (not just request-based) budgets per key.

## 10. Knowledge checks

1. Why `hmac.compare_digest`?
2. 4 slots, 6 s per request: what queue length keeps worst wait under 15 s?
3. What should a client do on 429 with `Retry-After: 3`?

<details><summary>Answers</summary>

1. Its run time does not depend on where the strings differ, so keys cannot be recovered byte by byte.
2. 0.67 req/s × 15 s = 10.
3. Wait ≥ 3 s, then retry with backoff and jitter.

</details>

## References

- Python `hmac.compare_digest`. https://docs.python.org/3/library/hmac.html#hmac.compare_digest
- RFC 9110 (503, Retry-After). https://www.rfc-editor.org/rfc/rfc9110
- RFC 6585 (429). https://www.rfc-editor.org/rfc/rfc6585
- llama.cpp server README. https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- Kwon et al., PagedAttention/vLLM, 2023. https://arxiv.org/abs/2309.06180

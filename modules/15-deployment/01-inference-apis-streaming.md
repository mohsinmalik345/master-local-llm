# Lesson 15.1 — Inference APIs & streaming

> **Track notes:** All tracks. Code is the P7 gateway (`projects/p7-local-llm-api/`), pure Python + FastAPI; the
> upstream llama-server runs on NVIDIA (Windows/Linux), Apple and CPU. **Prerequisites:** 9.1–9.3. **Effort:** 2 h.

## 1. Learning objectives

1. Describe the OpenAI chat-completions schema that llama-server, Ollama, vLLM and SGLang expose.
2. Explain Server-Sent Events (SSE) byte by byte and why streaming changes perceived latency.
3. Serve both JSON and SSE from one backend interface in FastAPI.

## 2. Conceptual explanation

A **local inference API** turns a loaded model into a network service shared by many programs. The de-facto standard
is the **OpenAI-compatible** API: `POST /v1/chat/completions` with a list of `messages`. llama-server, Ollama (its
`/v1` compatibility layer), vLLM and SGLang all implement it, so a client works against any of them by changing the
base URL.

**Streaming.** Decode produces one token at a time (Module 3.4). Without streaming the client waits for the whole
answer; with it the user sees text after the **time to first token (TTFT)** — queue wait + prefill + one decode step.
Total time is unchanged; perceived latency drops from "total" to "TTFT".

## 3. Internal mechanics

Request (all optional except `messages`):

```json
{"model": "qwen2.5-0.5b-instruct-q4_k_m",
 "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is a KV cache?"}],
 "stream": true, "max_tokens": 128, "temperature": 0.7, "top_p": 1.0, "stop": ["\n\n"], "seed": 1,
 "stream_options": {"include_usage": true}}
```

Non-stream response:

```json
{"id": "chatcmpl-…", "object": "chat.completion", "created": 1765000000, "model": "…",
 "choices": [{"index": 0, "message": {"role": "assistant", "content": "…"}, "finish_reason": "stop"}],
 "usage": {"prompt_tokens": 21, "completion_tokens": 54, "total_tokens": 75}}
```

`finish_reason` is `"stop"` (EOS/stop string) or `"length"` (hit `max_tokens`).

**SSE wire format.** Header `Content-Type: text/event-stream`; each event is `data: <payload>` followed by a **blank
line**:

```
data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}

data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"A KV"},"finish_reason":null}]}

data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: {"object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":21,"completion_tokens":54,"total_tokens":75}}

data: [DONE]
```

Lines starting with `:` are comments, used as keep-alive pings (llama-server b12952: `--sse-ping-interval`, default
30 s). Proxies must not buffer: P7 sends `Cache-Control: no-cache` and `X-Accel-Buffering: no` (nginx convention).

## 4. Mathematics

```
TTFT  ≈ queue_wait + prompt_tokens / prefill_rate + 1 / decode_rate
total ≈ TTFT + (completion_tokens − 1) / decode_rate
```

**Worked example.** 2,000-token prompt, prefill 4,000 tok/s, decode 40 tok/s, 300 output tokens, no queue:
TTFT = 0.5 + 0.025 = 0.53 s; total = 0.53 + 299/40 = 8.0 s. Non-streaming users wait 8 s for anything; streaming
users 0.53 s. SSE overhead: ~150 bytes of JSON per token chunk → ~45 KB for 300 tokens, negligible.

## 5. Practical implementation

P7 backends (`backends.py`) yield `{"type":"delta","text"}` events and one `{"type":"done",…}`; `server.py` builds
either response from them:

```python
async def sse():
    yield chunk({"role": "assistant", "content": ""})
    async for ev in events():                  # wraps backend.stream() + metrics + logging
        if ev["type"] == "delta":
            yield chunk({"content": ev["text"]})
        else:
            yield chunk({}, ev.get("finish_reason", "stop"))
    yield "data: [DONE]\n\n"
```

The llama backend proxies upstream SSE (`async for line in r.aiter_lines()`); the Transformers backend runs
`model.generate(streamer=AsyncTextIteratorStreamer(...))` in a thread (class verified in the installed transformers
5.25.1). `client.py` consumes the stream with `httpx` and measures TTFT.

Output on the reference machine (schema + SSE tests, fake backend):

```
$ python -m pytest tests/test_deploy.py -q
.......                                                                  [100%]
7 passed in 1.04s
```

The live run against llama-server: not yet run on the reference machine.

## 6. Performance implications

Streaming changes neither throughput nor VRAM. It changes perceived latency and enables early cancel — which frees
GPU time only if the server propagates the disconnect (P7's Transformers backend stops via a `StoppingCriteria`).
Each open stream holds a connection and a backend slot for its whole duration: plan capacity in concurrent streams
(lesson 15.5).

## 7. Experiments

1. With llama-server running, compare TTFT for 20- and 2,000-token prompts using `client.py`; predict first.
2. Point the official `openai` SDK at `http://127.0.0.1:8000/v1` to prove compatibility.
3. Put a buffering proxy in front without `X-Accel-Buffering: no`; observe tokens arriving in bursts.

## 8. Common mistakes

- Missing the blank line after each event; parsing `[DONE]` as JSON.
- Ignoring client disconnects — the GPU keeps generating for nobody.
- Assuming streams include `usage`; request it with `stream_options.include_usage`.

## 9. Best practices

- Keep the OpenAI schema at the edge even when the backend changes.
- Report mid-stream errors in-band (status 200 is already sent).
- Enforce server-side `max_tokens` limits.

## 10. Knowledge checks

1. What separates two SSE events?
2. Why does streaming cut perceived but not total latency?
3. TTFT for a 1,000-token prompt at 2,000 tok/s prefill and 25 tok/s decode?

<details><summary>Answers</summary>

1. A blank line.
2. The model does the same work; tokens are shown as produced rather than after the last.
3. 0.5 + 0.04 = 0.54 s (plus queue wait).

</details>

## References

- OpenAI API reference, Chat Completions. https://platform.openai.com/docs/api-reference/chat
- WHATWG HTML Standard, Server-sent events. https://html.spec.whatwg.org/multipage/server-sent-events.html
- llama.cpp server README. https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- FastAPI, Custom responses. https://fastapi.tiangolo.com/advanced/custom-response/
- vLLM, OpenAI-compatible server. https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html

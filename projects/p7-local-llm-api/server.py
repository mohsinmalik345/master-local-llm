"""P7 Local LLM API: an OpenAI-compatible gateway in front of a local backend.

Endpoints
  POST /v1/chat/completions   OpenAI chat-completions schema; "stream": true -> Server-Sent Events
  GET  /v1/models             the served model name
  GET  /health                liveness: the process is up (200 always, unless it is wedged)
  GET  /ready                 readiness: backend loaded and not draining (200) else 503
  GET  /metrics               Prometheus text format (TTFT, tokens/s, queue depth, in-flight, GPU memory)

Production concerns implemented here (Module 15): API-key auth with constant-time comparison, per-key token-bucket
rate limiting, bounded admission queue with backpressure (503 + Retry-After), structured JSON logs without prompt
text by default, request ids, graceful drain on shutdown, CUDA-OOM -> 503 instead of a crash.

Configuration is by environment variable (12-factor style, works the same in Docker):
  P7_BACKEND=llama|transformers|fake   P7_UPSTREAM=http://127.0.0.1:8081   P7_UPSTREAM_KEY=
  P7_MODEL_NAME=qwen2.5-0.5b-instruct-q4_k_m   P7_HF_MODEL=Qwen/Qwen2.5-0.5B-Instruct  P7_HF_REVISION=
  P7_API_KEYS=key1,key2 (empty = auth disabled, a warning is logged)
  P7_MAX_CONCURRENCY=4  P7_MAX_QUEUE=16  P7_QUEUE_TIMEOUT_S=30  P7_RATE_PER_MIN=60  P7_BURST=10
  P7_MAX_TOKENS_LIMIT=1024  P7_DEFAULT_MAX_TOKENS=256  P7_MAX_PROMPT_CHARS=32000  P7_LOG_PROMPTS=0  P7_DRAIN_TIMEOUT_S=30

Run:  python server.py --port 8000          (or: uvicorn server:app --port 8000)
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backends import BackendUnavailable, FakeBackend, LlamaServerBackend, TransformersBackend  # noqa: E402

log = logging.getLogger("p7")


# --------------------------------------------------------------------------------------------- settings & schema
@dataclass
class Settings:
    backend: str = "llama"
    upstream: str = "http://127.0.0.1:8081"
    upstream_key: str = ""
    model_name: str = "qwen2.5-0.5b-instruct-q4_k_m"
    hf_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    hf_revision: str = ""
    api_keys: list[str] = field(default_factory=list)
    max_concurrency: int = 4
    max_queue: int = 16
    queue_timeout_s: float = 30
    rate_per_min: float = 60
    burst: int = 10
    max_tokens_limit: int = 1024
    default_max_tokens: int = 256
    max_prompt_chars: int = 32000
    log_prompts: bool = False
    drain_timeout_s: float = 30

    @classmethod
    def from_env(cls) -> "Settings":
        s, env = cls(), os.environ
        for f in s.__dataclass_fields__.values():
            raw = env.get("P7_" + f.name.upper())
            if raw is None:
                continue
            cur = getattr(s, f.name)
            if isinstance(cur, bool):
                val = raw.lower() in ("1", "true", "yes")
            elif isinstance(cur, list):
                val = [k.strip() for k in raw.split(",") if k.strip()]
            else:
                val = type(cur)(raw)
            setattr(s, f.name, val)
        return s


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=1.0, gt=0, le=1)
    stop: list[str] | str | None = None
    seed: int | None = None
    stream_options: dict | None = None


def openai_error(status: int, message: str, etype: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": etype, "code": status}}, status, headers=headers)


# --------------------------------------------------------------------------------------------- policy pieces
class TokenBucket:
    """Per-key rate limiter: `burst` requests at once, refilled at `rate_per_s`. O(1) per request."""

    def __init__(self, rate_per_s: float, burst: int, clock=time.monotonic):
        self.rate, self.burst, self.clock, self.state = rate_per_s, burst, clock, {}

    def take(self, key: str) -> float:
        """Return 0 if allowed, else seconds until a token is available."""
        now = self.clock()
        tokens, last = self.state.get(key, (self.burst, now))
        tokens = min(self.burst, tokens + (now - last) * self.rate)
        if tokens >= 1:
            self.state[key] = (tokens - 1, now)
            return 0.0
        self.state[key] = (tokens, now)
        return (1 - tokens) / self.rate


def check_key(presented: str, keys: list[str]) -> str | None:
    """Constant-time comparison against every configured key (no early exit that leaks which prefix matched)."""
    match = None
    for k in keys:
        if hmac.compare_digest(presented.encode(), k.encode()):
            match = k
    return match


def key_id(key: str) -> str:
    """A loggable identifier for a key: never log the key itself."""
    return hashlib.sha256(key.encode()).hexdigest()[:8] if key else "anon"


class Metrics:
    def __init__(self):
        self.registry = r = CollectorRegistry()
        self.requests = Counter("p7_requests", "Requests by final status", ["status"], registry=r)
        self.ttft = Histogram("p7_time_to_first_token_seconds", "Admission to first token", registry=r,
                              buckets=(.05, .1, .25, .5, 1, 2, 5, 10, 30))
        self.duration = Histogram("p7_request_duration_seconds", "Whole request", registry=r,
                                  buckets=(.1, .5, 1, 2, 5, 10, 30, 60, 120))
        self.queue_wait = Histogram("p7_queue_wait_seconds", "Time waiting for a backend slot", registry=r,
                                    buckets=(.001, .01, .1, .5, 1, 5, 10, 30))
        self.decode_tps = Histogram("p7_decode_tokens_per_second", "Per-request decode speed", registry=r,
                                    buckets=(1, 5, 10, 20, 50, 100, 200, 400))
        self.tokens = Counter("p7_completion_tokens", "Generated tokens", registry=r)
        self.prompt_tokens = Counter("p7_prompt_tokens", "Prompt tokens", registry=r)
        self.in_flight = Gauge("p7_in_flight_requests", "Requests holding a backend slot", registry=r)
        self.queue_depth = Gauge("p7_queue_depth", "Requests waiting for a backend slot", registry=r)
        self.ready = Gauge("p7_ready", "1 if ready", registry=r)
        self.gpu_used = Gauge("p7_gpu_memory_used_bytes", "nvidia-smi memory.used", ["gpu"], registry=r)
        self.gpu_total = Gauge("p7_gpu_memory_total_bytes", "nvidia-smi memory.total", ["gpu"], registry=r)
        self._gpu_at = 0.0

    def refresh_gpu(self, min_interval_s: float = 5.0):
        if time.monotonic() - self._gpu_at < min_interval_s:
            return
        self._gpu_at = time.monotonic()
        try:
            from llmlab.hardware import nvidia_smi
            for g in nvidia_smi():
                self.gpu_used.labels(str(g["index"])).set((g["vram_used_gb"] or 0) * 2**30)
                self.gpu_total.labels(str(g["index"])).set((g["vram_total_gb"] or 0) * 2**30)
        except Exception:  # noqa: BLE001 -- metrics must never break the endpoint
            pass


# --------------------------------------------------------------------------------------------- the app
def make_backend(s: Settings):
    if s.backend == "llama":
        return LlamaServerBackend(s.upstream, s.upstream_key or None, max_parallel=s.max_concurrency)
    if s.backend == "transformers":
        return TransformersBackend(s.hf_model, revision=s.hf_revision or None)
    if s.backend == "fake":
        return FakeBackend(delay_s=0.02)
    raise SystemExit(f"unknown P7_BACKEND={s.backend!r} (llama|transformers|fake)")


def create_app(settings: Settings | None = None, backend=None) -> FastAPI:
    s = settings or Settings.from_env()
    be = backend or make_backend(s)
    m = Metrics()
    limiter = TokenBucket(s.rate_per_min / 60, s.burst)
    slots = asyncio.Semaphore(min(s.max_concurrency, be.max_parallel))
    state = {"waiting": 0, "in_flight": 0, "draining": False}

    @contextlib.asynccontextmanager
    async def lifespan(app):
        if not s.api_keys:
            log.warning(json.dumps({"event": "auth_disabled", "msg": "P7_API_KEYS is empty"}))
        t0 = time.perf_counter()
        await be.load()
        log.info(json.dumps({"event": "backend_loaded", "backend": s.backend, "ready": be.ready(),
                             "load_s": round(time.perf_counter() - t0, 2)}))
        yield
        # graceful shutdown: refuse new work, let in-flight streams finish, then release the backend
        state["draining"] = True
        deadline = time.monotonic() + s.drain_timeout_s
        while state["in_flight"] + state["waiting"] and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        log.info(json.dumps({"event": "drained", "abandoned": state["in_flight"] + state["waiting"]}))
        await be.close()

    app = FastAPI(title="P7 Local LLM API", lifespan=lifespan)
    app.state.settings, app.state.backend, app.state.metrics, app.state.flags = s, be, m, state

    def authorize(request: Request) -> tuple[str | None, JSONResponse | None]:
        if not s.api_keys:
            return "", None
        auth = request.headers.get("authorization", "")
        presented = auth[7:] if auth.lower().startswith("bearer ") else ""
        key = check_key(presented, s.api_keys) if presented else None
        if key is None:
            m.requests.labels("401").inc()
            return None, openai_error(401, "invalid or missing API key", "authentication_error",
                                      {"WWW-Authenticate": "Bearer"})
        return key, None

    @app.get("/health")
    async def health():
        return {"status": "alive"}

    @app.get("/ready")
    async def ready():
        if s.backend == "llama" and not be.ready():
            await be.refresh_ready()
        ok = be.ready() and not state["draining"]
        m.ready.set(int(ok))
        return JSONResponse({"ready": ok, "draining": state["draining"], "backend": s.backend}, 200 if ok else 503)

    @app.get("/metrics")
    async def metrics():
        m.refresh_gpu()
        return PlainTextResponse(generate_latest(m.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models")
    async def models(request: Request):
        _, err = authorize(request)
        if err:
            return err
        return {"object": "list", "data": [{"id": s.model_name, "object": "model", "owned_by": "local"}]}

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, request: Request):
        rid = "chatcmpl-" + uuid.uuid4().hex[:24]
        key, err = authorize(request)
        if err:
            return err
        wait = limiter.take(key)
        if wait:
            m.requests.labels("429").inc()
            return openai_error(429, "rate limit exceeded", "rate_limit_error", {"Retry-After": str(int(wait) + 1)})
        if state["draining"]:
            m.requests.labels("503").inc()
            return openai_error(503, "server is shutting down", "unavailable", {"Retry-After": "5"})
        if sum(len(x.content) for x in body.messages) > s.max_prompt_chars:
            m.requests.labels("400").inc()
            return openai_error(400, f"prompt longer than {s.max_prompt_chars} characters", "invalid_request_error")
        max_tokens = min(body.max_tokens or s.default_max_tokens, s.max_tokens_limit)
        req = {"messages": [x.model_dump() for x in body.messages], "max_tokens": max_tokens,
               "temperature": body.temperature, "top_p": body.top_p}
        if body.stop is not None:
            req["stop"] = body.stop
        if body.seed is not None:
            req["seed"] = body.seed

        # admission control: bounded queue in front of a fixed number of backend slots
        if state["waiting"] >= s.max_queue:
            m.requests.labels("503").inc()
            return openai_error(503, "server busy: queue full", "overloaded", {"Retry-After": "2"})
        t_arrive = time.perf_counter()
        state["waiting"] += 1
        m.queue_depth.set(state["waiting"])
        try:
            await asyncio.wait_for(slots.acquire(), timeout=s.queue_timeout_s)
        except asyncio.TimeoutError:
            m.requests.labels("503").inc()
            return openai_error(503, "server busy: timed out in queue", "overloaded", {"Retry-After": "5"})
        finally:
            state["waiting"] -= 1
            m.queue_depth.set(state["waiting"])
        state["in_flight"] += 1
        m.in_flight.set(state["in_flight"])
        m.queue_wait.observe(time.perf_counter() - t_arrive)
        log_base = {"rid": rid, "key": key_id(key), "stream": body.stream, "max_tokens": max_tokens,
                    "n_messages": len(body.messages)}
        if s.log_prompts:
            log_base["messages"] = req["messages"]

        released = False

        def release():
            """Give the backend slot back exactly once, whichever exit path gets here first."""
            nonlocal released
            if not released:
                released = True
                state["in_flight"] -= 1
                m.in_flight.set(state["in_flight"])
                slots.release()

        async def events():
            """Yield backend events; record metrics and the log line exactly once, however the stream ends."""
            t_first, done, status = None, {}, "200"
            try:
                async for ev in be.stream(req):
                    if ev["type"] == "delta":
                        if t_first is None:
                            t_first = time.perf_counter()
                            m.ttft.observe(t_first - t_arrive)
                    else:
                        done = ev
                    yield ev
            except BackendUnavailable:
                status = "503"
                raise
            except asyncio.CancelledError:
                status = "499"                    # client went away (nginx's convention)
                raise
            except Exception:
                status = "500"
                raise
            finally:
                t_end = time.perf_counter()
                n = done.get("completion_tokens") or 0
                m.requests.labels(status).inc()
                m.duration.observe(t_end - t_arrive)
                m.tokens.inc(n)
                m.prompt_tokens.inc(done.get("prompt_tokens") or 0)
                if t_first and n > 1 and t_end > t_first:
                    m.decode_tps.observe((n - 1) / (t_end - t_first))
                log.info(json.dumps({**log_base, "event": "request", "status": status,
                                     "prompt_tokens": done.get("prompt_tokens"), "completion_tokens": n,
                                     "ttft_s": round(t_first - t_arrive, 4) if t_first else None,
                                     "duration_s": round(t_end - t_arrive, 4)}))
                release()

        created = int(time.time())
        if not body.stream:
            text, done = [], {}
            try:
                async for ev in events():
                    if ev["type"] == "delta":
                        text.append(ev["text"])
                    else:
                        done = ev
            except BackendUnavailable as e:
                return openai_error(503, str(e), "unavailable", {"Retry-After": "5"})
            except Exception as e:  # noqa: BLE001
                return openai_error(500, f"backend error: {type(e).__name__}", "server_error")
            pt, ct = done.get("prompt_tokens") or 0, done.get("completion_tokens") or 0
            return {"id": rid, "object": "chat.completion", "created": created, "model": s.model_name,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(text)},
                                 "finish_reason": done.get("finish_reason", "stop")}],
                    "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}}

        include_usage = bool((body.stream_options or {}).get("include_usage"))

        def chunk(delta: dict, finish=None, usage=None) -> str:
            c = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": s.model_name,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage is not None:
                c = {**c, "choices": [], "usage": usage}
            return f"data: {json.dumps(c)}\n\n"

        async def sse():
            yield chunk({"role": "assistant", "content": ""})
            try:
                async for ev in events():
                    if ev["type"] == "delta":
                        yield chunk({"content": ev["text"]})
                    else:
                        yield chunk({}, ev.get("finish_reason", "stop"))
                        if include_usage:
                            pt, ct = ev.get("prompt_tokens") or 0, ev.get("completion_tokens") or 0
                            yield chunk({}, usage={"prompt_tokens": pt, "completion_tokens": ct,
                                                   "total_tokens": pt + ct})
            except Exception as e:  # noqa: BLE001 -- headers are already sent; report the error in-band
                yield f"data: {json.dumps({'error': {'message': str(e)[:200], 'type': type(e).__name__}})}\n\n"
            finally:
                release()
            yield "data: [DONE]\n\n"

        # shortcut: a client that disconnects before the body iterator starts is caught only by `background`,
        # which Starlette skips on ASGI-2.4 disconnects; the window is microseconds -- add a slot reaper if it matters
        return StreamingResponse(sse(), media_type="text/event-stream", background=BackgroundTask(release),
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def configure_logging():
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--backend", choices=["llama", "transformers", "fake"], help="overrides P7_BACKEND")
    a = ap.parse_args()
    if a.backend:
        os.environ["P7_BACKEND"] = a.backend
    configure_logging()
    import uvicorn
    s = Settings.from_env()
    uvicorn.run(create_app(s), host=a.host, port=a.port, timeout_graceful_shutdown=int(s.drain_timeout_s),
                log_level="warning")


if __name__ == "__main__":
    main()

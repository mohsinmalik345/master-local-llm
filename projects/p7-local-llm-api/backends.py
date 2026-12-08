"""Inference backends for the P7 API.

Every backend exposes the same small async interface so the HTTP layer never cares where tokens come from:

    await backend.load()          # lifecycle: load weights / connect, then warm up
    backend.ready() -> bool       # readiness probe
    async for ev in backend.stream(req): ...   # ev = {"type": "delta", "text": str}
                                               #   or {"type": "done", "finish_reason", "prompt_tokens", "completion_tokens"}
    await backend.close()
    backend.max_parallel          # how many generations the backend can run at once

Backends:
  LlamaServerBackend   proxies to llama-server's OpenAI-compatible /v1/chat/completions (primary)
  TransformersBackend  runs Hugging Face Transformers in-process: generate() in a worker thread + AsyncTextIteratorStreamer
  FakeBackend          deterministic word stream for tests and load-testing the HTTP layer
"""
from __future__ import annotations

import asyncio
import json
import threading
from typing import AsyncIterator

import httpx


class BackendUnavailable(RuntimeError):
    """The backend cannot take the request right now (loading, upstream down, out of memory). Maps to HTTP 503."""


class LlamaServerBackend:
    def __init__(self, upstream: str = "http://127.0.0.1:8081", api_key: str | None = None, max_parallel: int = 4,
                 timeout_s: float = 300):
        self.upstream, self.max_parallel = upstream.rstrip("/"), max_parallel
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.AsyncClient(base_url=self.upstream, headers=headers,
                                        timeout=httpx.Timeout(timeout_s, connect=5))
        self._ready = False

    async def load(self):
        await self.refresh_ready()

    async def refresh_ready(self) -> bool:
        try:  # llama-server answers /health with 503 while the model loads, 200 when ready
            self._ready = (await self.client.get("/health", timeout=2)).status_code == 200
        except httpx.HTTPError:
            self._ready = False
        return self._ready

    def ready(self) -> bool:
        return self._ready

    async def stream(self, req: dict) -> AsyncIterator[dict]:
        body = {**req, "stream": True, "stream_options": {"include_usage": True}}
        try:
            async with self.client.stream("POST", "/v1/chat/completions", json=body) as r:
                if r.status_code != 200:
                    detail = (await r.aread()).decode(errors="replace")[:300]
                    if r.status_code in (429, 503):
                        raise BackendUnavailable(f"upstream {r.status_code}: {detail}")
                    raise RuntimeError(f"upstream {r.status_code}: {detail}")
                finish, usage = None, {}
                async for line in r.aiter_lines():
                    if not line.startswith("data: "):
                        continue                       # blank separators, SSE comments/pings
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    usage = chunk.get("usage") or usage
                    for ch in chunk.get("choices", []):
                        text = (ch.get("delta") or {}).get("content")
                        if text:
                            yield {"type": "delta", "text": text}
                        finish = ch.get("finish_reason") or finish
        except httpx.ConnectError as e:
            self._ready = False
            raise BackendUnavailable(f"cannot reach llama-server at {self.upstream}: {e}") from e
        yield {"type": "done", "finish_reason": finish or "stop",
               "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}

    async def close(self):
        await self.client.aclose()


class TransformersBackend:
    """In-process generation. One model instance, so generations are serialised (max_parallel=1): a second
    concurrent generate() on the same model would just compete for the same GPU and double both latencies."""

    max_parallel = 1

    def __init__(self, model_id: str, device: str | None = None, dtype: str = "auto", revision: str | None = None):
        self.model_id, self.device, self.dtype, self.revision = model_id, device, dtype, revision
        self.model = self.tok = None

    async def load(self):
        await asyncio.to_thread(self._load_sync)

    def _load_sync(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, revision=self.revision,
                                                          dtype=self.dtype).to(self.device).eval()
        # warm-up: the first generate() pays CUDA context/kernel selection costs; do it before reporting ready
        ids = self.tok("warm-up", return_tensors="pt").to(self.device)
        self.model.generate(**ids, max_new_tokens=2, do_sample=False)

    def ready(self) -> bool:
        return self.model is not None

    async def stream(self, req: dict) -> AsyncIterator[dict]:
        import torch
        from transformers import AsyncTextIteratorStreamer, StoppingCriteria, StoppingCriteriaList
        if self.model is None:
            raise BackendUnavailable("model not loaded")
        prompt = self.tok.apply_chat_template(req["messages"], add_generation_prompt=True, tokenize=False)
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        cancel = threading.Event()

        class Cancel(StoppingCriteria):  # lets a disconnected client stop GPU work at the next token
            def __call__(self, input_ids, scores, **kw):
                return torch.full((input_ids.shape[0],), cancel.is_set(), dtype=torch.bool, device=input_ids.device)

        streamer = AsyncTextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        temp = req.get("temperature", 0.7)
        gen = dict(**inputs, streamer=streamer, max_new_tokens=req.get("max_tokens", 256),
                   do_sample=temp > 0, stopping_criteria=StoppingCriteriaList([Cancel()]))
        if temp > 0:
            gen.update(temperature=temp, top_p=req.get("top_p", 1.0))
        result: dict = {}

        def run():
            try:
                result["out"] = self.model.generate(**gen)
            except torch.cuda.OutOfMemoryError as e:   # recover instead of killing the process
                result["error"] = BackendUnavailable(f"CUDA out of memory: {e}")
                torch.cuda.empty_cache()
                streamer.end()
            except Exception as e:  # noqa: BLE001 -- re-raised in the request coroutine below
                result["error"] = e
                streamer.end()

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        try:
            async for text in streamer:
                if text:
                    yield {"type": "delta", "text": text}
        finally:
            cancel.set()                      # no-op if finished; stops generation if the client went away
            await asyncio.to_thread(worker.join)
        if "error" in result:
            raise result["error"]
        n_prompt = inputs["input_ids"].shape[1]
        n_new = result["out"].shape[1] - n_prompt
        finish = "length" if n_new >= gen["max_new_tokens"] else "stop"
        yield {"type": "done", "finish_reason": finish, "prompt_tokens": n_prompt, "completion_tokens": n_new}

    async def close(self):
        self.model = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


class FakeBackend:
    """Streams the words of a fixed reply with a delay; used by tests and to load-test the HTTP layer alone."""

    def __init__(self, reply: str = "Hello from the fake backend .", delay_s: float = 0.0, max_parallel: int = 4,
                 fail_with: Exception | None = None):
        self.words, self.delay_s, self.max_parallel, self.fail_with = reply.split(), delay_s, max_parallel, fail_with
        self._ready = False

    async def load(self):
        self._ready = True

    def ready(self) -> bool:
        return self._ready

    async def stream(self, req: dict) -> AsyncIterator[dict]:
        if self.fail_with:
            raise self.fail_with
        n = min(len(self.words), req.get("max_tokens", 256))
        for i, w in enumerate(self.words[:n]):
            await asyncio.sleep(self.delay_s)
            yield {"type": "delta", "text": (" " if i else "") + w}
        prompt_tokens = sum(len(m["content"].split()) for m in req["messages"])
        yield {"type": "done", "finish_reason": "length" if n < len(self.words) else "stop",
               "prompt_tokens": prompt_tokens, "completion_tokens": n}

    async def close(self):
        self._ready = False

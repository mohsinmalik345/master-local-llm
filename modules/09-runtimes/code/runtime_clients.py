"""Streaming clients for the runtimes of Module 9.

One function per runtime, all returning the same `GenResult`, so Lesson 9.6, Lesson 10.4 and Project P5 can compare
llama.cpp (llama-server), Ollama, vLLM and Transformers with the SAME measurement code:

  ttft_s        time from sending the request to receiving the first generated text (client-side clock)
  decode_tok_s  (new_tokens - 1) / (time of last token - time of first token)   -> steady-state decode speed
  total_s       request sent -> response complete

All network clients use plain HTTP (httpx) so you can see exactly what goes over the wire.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from llmlab import DEFAULT_MODEL  # noqa: E402
from llmlab.paths import llama_cpp_bin  # noqa: E402

SYSTEM = "You are a concise assistant."
PROMPTS = [
    "Explain in two sentences what a KV cache is.",
    "List three differences between a CPU and a GPU.",
    "Write a haiku about memory bandwidth.",
    "What is quantization in machine learning? Answer briefly.",
]


def messages_for(prompt: str, system: str = SYSTEM) -> list[dict]:
    # An explicit system message makes every runtime render the identical chat prompt
    # (otherwise Qwen's template, Ollama's SYSTEM line and your own code may each inject a different default).
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


@dataclass
class GenResult:
    backend: str
    text: str
    prompt_tokens: int | None
    new_tokens: int
    ttft_s: float
    decode_tok_s: float | None
    total_s: float
    extra: dict = field(default_factory=dict)


_CLIENT: httpx.Client | None = None


def http() -> httpx.Client:
    """One shared, thread-safe client. Creating an httpx.Client builds an SSL context (even for http:// URLs),
    which took 370-590 ms on the reference Windows machine -- inside a TTFT measurement that is a 6x error."""
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = httpx.Client(timeout=httpx.Timeout(300.0), limits=httpx.Limits(max_connections=64))
    return _CLIENT


def _decode_rate(new_tokens: int, t_first: float | None, t_last: float | None) -> float | None:
    if new_tokens < 2 or t_first is None or t_last is None or t_last <= t_first:
        return None
    return (new_tokens - 1) / (t_last - t_first)


def parse_sse_line(line: str) -> dict | None:
    """One line of an OpenAI-style Server-Sent-Events stream -> JSON dict, or None (keep-alive, [DONE], blank)."""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    return json.loads(payload)


def openai_chat_stream(base_url: str, model: str, messages: list[dict], max_tokens: int = 64,
                       temperature: float = 0.0, seed: int = 0, backend: str = "openai",
                       timeout: float = 300, t_submit: float | None = None, **extra_body) -> GenResult:
    """POST /v1/chat/completions with stream=true. Works for llama-server, vLLM, Ollama's /v1 and LM Studio."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "seed": seed, "stream": True, "stream_options": {"include_usage": True}, **extra_body}
    t0 = t_submit or time.perf_counter()
    t_first = t_last = None
    chunks, text, usage, timings = 0, [], None, None
    with http().stream("POST", base_url.rstrip("/") + "/v1/chat/completions", json=body, timeout=timeout) as r:
        if r.status_code != 200:
            r.read()
            raise RuntimeError(f"{backend}: HTTP {r.status_code}: {r.text[:300]}")
        for line in r.iter_lines():
            obj = parse_sse_line(line)
            if obj is None:
                continue
            usage = obj.get("usage") or usage
            timings = obj.get("timings") or timings  # llama-server extension
            for choice in obj.get("choices", []):
                piece = (choice.get("delta") or {}).get("content")
                if piece:
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    chunks += 1
                    text.append(piece)
    total = time.perf_counter() - t0
    new = (usage or {}).get("completion_tokens") or chunks  # a chunk can carry >1 token; prefer the usage count
    return GenResult(backend, "".join(text), (usage or {}).get("prompt_tokens"), new,
                     (t_first or time.perf_counter()) - t0, _decode_rate(new, t_first, t_last), total,
                     {"chunks": chunks, "server_timings": timings})


def ollama_chat_stream(base_url: str, model: str, messages: list[dict], max_tokens: int = 64,
                       temperature: float = 0.0, seed: int = 0, num_ctx: int | None = None,
                       keep_alive: str | int | None = None, timeout: float = 300,
                       t_submit: float | None = None) -> GenResult:
    """POST /api/chat (native Ollama API, newline-delimited JSON). The final object carries server-side counters
    in NANOSECONDS: load_duration, prompt_eval_count/_duration, eval_count/_duration."""
    options = {"temperature": temperature, "seed": seed, "num_predict": max_tokens}
    if num_ctx:
        options["num_ctx"] = num_ctx
    body = {"model": model, "messages": messages, "stream": True, "options": options}
    if keep_alive is not None:
        body["keep_alive"] = keep_alive
    t0 = t_submit or time.perf_counter()
    t_first = t_last = None
    text, final = [], {}
    with http().stream("POST", base_url.rstrip("/") + "/api/chat", json=body, timeout=timeout) as r:
        if r.status_code != 200:
            r.read()
            raise RuntimeError(f"ollama: HTTP {r.status_code}: {r.text[:300]}")
        for line in r.iter_lines():
            if not line.strip():
                continue
            obj = json.loads(line)
            piece = (obj.get("message") or {}).get("content")
            if piece:
                now = time.perf_counter()
                t_first = t_first or now
                t_last = now
                text.append(piece)
            if obj.get("done"):
                final = obj
    total = time.perf_counter() - t0
    new = final.get("eval_count") or len(text)
    ns = 1e-9
    server = {k: final.get(k) for k in ("load_duration", "prompt_eval_count", "prompt_eval_duration",
                                         "eval_count", "eval_duration", "total_duration", "done_reason")}
    if final.get("eval_duration"):
        server["server_decode_tok_s"] = final["eval_count"] / (final["eval_duration"] * ns)
    return GenResult("ollama", "".join(text), final.get("prompt_eval_count"), new,
                     (t_first or time.perf_counter()) - t0, _decode_rate(new, t_first, t_last), total, server)


class TransformersBackend:
    """In-process Hugging Face generation with greedy decoding. Thread-safe by serialising calls with a lock,
    which is exactly what a naive Python service does -- concurrent users queue (see Project P5)."""

    def __init__(self, model: str = DEFAULT_MODEL, device: str | None = None, dtype: str = "auto",
                 attn_implementation: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        torch_dtype = {"auto": "auto", "fp16": torch.float16, "bf16": torch.bfloat16,
                       "fp32": torch.float32}[dtype]
        t = time.perf_counter()
        self.tok = AutoTokenizer.from_pretrained(model)
        kw = {"dtype": torch_dtype}
        if attn_implementation:
            kw["attn_implementation"] = attn_implementation
        self.model = AutoModelForCausalLM.from_pretrained(model, **kw).to(self.device).eval()
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.load_s = time.perf_counter() - t
        self.name = model
        self.lock = threading.Lock()

    def generate(self, messages: list[dict], max_tokens: int = 64, t_submit: float | None = None) -> GenResult:
        from llmlab.measure import time_generate
        t0 = t_submit or time.perf_counter()
        with self.lock:
            waited = time.perf_counter() - t0
            enc = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                               return_dict=True).to(self.device)
            # do_sample=False overrides generation_config.json (Qwen ships do_sample=True, T=0.7, top_p=0.8,
            # top_k=20, repetition_penalty=1.1). We also reset repetition_penalty so all runtimes are pure greedy.
            r = time_generate(self.model, enc["input_ids"], enc["attention_mask"], max_new_tokens=max_tokens,
                              do_sample=False, repetition_penalty=1.0, top_p=None, top_k=None, temperature=None)
        n_prompt = enc["input_ids"].shape[1]
        text = self.tok.decode(r["output_ids"][0, n_prompt:], skip_special_tokens=True)
        return GenResult("transformers", text, n_prompt, r["new_tokens"], waited + r["ttft_s"],
                         r["decode_tok_s"], waited + r["total_s"], {"queue_wait_s": waited})


# ---------------------------------------------------------------- process / server helpers

def server_up(url: str, path: str = "/health", timeout: float = 2.0) -> bool:
    try:
        return http().get(url.rstrip("/") + path, timeout=timeout).status_code == 200
    except httpx.HTTPError:
        return False


def gpu_used_mib() -> float | None:
    """Whole-GPU memory in use, as the driver reports it (nvidia-smi). None without an NVIDIA GPU."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return float(out.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


@contextlib.contextmanager
def llama_server(model_path: str | Path, port: int = 8089, args: list[str] | None = None,
                 log_path: str | Path | None = None, ready_timeout: float = 180):
    """Start llama-server, wait until GET /health returns 200, yield its base URL, and ALWAYS stop it."""
    exe = llama_cpp_bin("llama-server")
    if exe is None:
        raise SystemExit("llama-server not found. Put the llama.cpp binaries in ~/llm-lab/llama.cpp "
                         "(or set LLAMA_CPP_DIR) -- see ENVIRONMENT_SETUP.md.")
    if not Path(model_path).exists():
        raise SystemExit(f"GGUF file not found: {model_path}")
    url = f"http://127.0.0.1:{port}"
    if server_up(url):
        raise SystemExit(f"Something is already listening on {url}; choose another --port.")
    cmd = [str(exe), "-m", str(model_path), "--host", "127.0.0.1", "--port", str(port), *(args or [])]
    log = open(log_path or os.devnull, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + ready_timeout
        while not server_up(url):
            if proc.poll() is not None:
                tail = Path(log_path).read_text(errors="replace")[-2000:] if log_path else ""
                raise RuntimeError(f"llama-server exited with code {proc.returncode}.\n{tail}")
            if time.time() > deadline:
                raise TimeoutError(f"llama-server not healthy after {ready_timeout}s")
            time.sleep(0.25)
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()

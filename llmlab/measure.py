"""Measurement helpers used by every benchmark in the course.

Rules these helpers enforce (explained in Module 13):
1. GPU work is asynchronous: always torch.cuda.synchronize() before reading a clock.
2. Separate prefill (time to first token) from decode (tokens per second after the first token).
3. Record the configuration and the hardware next to every number.
"""
from __future__ import annotations

import contextlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path


def sync() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


@contextlib.contextmanager
def timer():
    """with timer() as t: ...  ->  t['s'] holds elapsed seconds (GPU-synchronized)."""
    t = {}
    sync()
    start = time.perf_counter()
    try:
        yield t
    finally:
        sync()
        t["s"] = time.perf_counter() - start


@contextlib.contextmanager
def cuda_memory(device: int = 0):
    """Track PyTorch-allocator memory for the enclosed block.

    Yields a dict filled on exit with:
      start_gb      memory allocated by tensors before the block
      end_gb        memory allocated by tensors after the block
      peak_gb       highest tensor allocation during the block
      reserved_gb   memory the caching allocator holds (allocated + cached free blocks)
      device_used_gb what the driver reports as used on the whole GPU (includes the CUDA context,
                     other processes, and the allocator cache) -- this is what nvidia-smi shows.
    """
    import torch
    m: dict = {}
    if not torch.cuda.is_available():
        yield m
        return
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    m["start_gb"] = torch.cuda.memory_allocated(device) / 2**30
    try:
        yield m
    finally:
        torch.cuda.synchronize(device)
        free, total = torch.cuda.mem_get_info(device)
        m.update(end_gb=torch.cuda.memory_allocated(device) / 2**30,
                 peak_gb=torch.cuda.max_memory_allocated(device) / 2**30,
                 reserved_gb=torch.cuda.memory_reserved(device) / 2**30,
                 device_used_gb=(total - free) / 2**30)


class _TokenClock:
    """Minimal streamer: generate() calls put() once with the prompt, then once per new token.
    Timestamps are accurate because generate() copies each token to the CPU before calling put()."""

    def __init__(self):
        self.times: list[float] = []

    def put(self, value):
        self.times.append(time.perf_counter())

    def end(self):
        pass


def time_generate(model, input_ids, attention_mask=None, max_new_tokens: int = 128, **gen_kwargs) -> dict:
    """Run model.generate (batch size 1) and split latency into prefill and decode.

    Returns: prompt_tokens, new_tokens, ttft_s, prefill_tok_s, decode_tok_s, total_s, output_ids.
    ttft_s (time to first token) = prompt processing + first sampled token.
    decode_tok_s excludes the first token, so it measures steady-state generation speed.
    """
    clock = _TokenClock()
    sync()
    t0 = time.perf_counter()
    out = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=max_new_tokens,
                         streamer=clock, **gen_kwargs)
    sync()
    total = time.perf_counter() - t0
    token_times = clock.times[1:]  # first put() carries the prompt
    prompt_len = input_ids.shape[1]
    new = out.shape[1] - prompt_len
    ttft = token_times[0] - t0 if token_times else total
    decode_window = token_times[-1] - token_times[0] if len(token_times) > 1 else 0.0
    return {"prompt_tokens": prompt_len, "new_tokens": new, "ttft_s": ttft,
            "prefill_tok_s": prompt_len / ttft if ttft > 0 else None,
            "decode_tok_s": (new - 1) / decode_window if decode_window > 0 else None,
            "total_s": total, "output_ids": out}


def save_result(name: str, result: dict, config: dict, out_dir: str | Path | None = None,
                include_hardware: bool = True) -> Path:
    """Append one experiment record to <results_dir>/<name>.jsonl (one JSON object per line)."""
    from .paths import results_dir
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), "config": config,
              "result": {k: v for k, v in result.items() if k != "output_ids"}}
    if include_hardware:
        from .hardware import collect
        record["hardware"] = collect()
    path = Path(out_dir or results_dir()) / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")
    return path


def load_results(name: str, out_dir: str | Path | None = None) -> list[dict]:
    from .paths import results_dir
    path = Path(out_dir or results_dir()) / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

"""Shared pieces for Project 6: the budget, the evaluation text, the perplexity protocol, llama.cpp log parsing.

Budget definition used throughout the project (state it in every report):
    BUDGET_GIB = GPU memory the *inference engine* may allocate for weights + KV cache + activations/compute buffers.
    The CUDA context itself (~0.3-0.5 GiB, driver-owned) is outside the budget and reported separately.
  - Transformers: enforced with torch.cuda.set_per_process_memory_fraction(BUDGET / total VRAM); the PyTorch caching
    allocator raises OutOfMemoryError beyond it.
  - llama.cpp: checked from its own log ("CUDA0 model/KV/compute buffer size"), which is what it allocates on the GPU.
"""
from __future__ import annotations

import re
from pathlib import Path

from llmlab.paths import gguf_dir, lab_home

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
GGUF_Q4KM = gguf_dir() / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
BUDGET_GIB = 1.5
PPL_CTX = 512        # tokens per evaluation window (llama-perplexity -c)
PPL_CHUNKS = 40      # windows evaluated (llama-perplexity --chunks) -> 40 x 256 scored tokens = 10,240 tokens


def eval_text_path() -> Path:
    """WikiText-2 (raw) test split as one text file, downloaded once (~0.7 MB) into ~/llm-lab/data."""
    out = lab_home() / "data" / "wikitext2_test.txt"
    if out.exists():
        return out
    try:
        import pandas as pd
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise SystemExit(f"Need pandas + huggingface_hub to fetch the evaluation text: {e}")
    p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    text = "".join(pd.read_parquet(p)["text"].tolist())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def ppl_windows(n_tokens: int, ctx: int = PPL_CTX, chunks: int = PPL_CHUNKS) -> list[tuple[int, int]]:
    """llama-perplexity's protocol: non-overlapping windows of `ctx` tokens; only the second half of each window is
    scored (the first half is context). Returns [(start, end)] token ranges."""
    n = min(chunks, n_tokens // ctx)
    return [(i * ctx, (i + 1) * ctx) for i in range(n)]


_BUF = re.compile(r"(CUDA0|CPU_Mapped|CPU|CUDA_Host)\s+(model|KV|compute|RS)\s+buffer size\s*=\s*([\d.]+)\s*MiB", re.I)


def parse_llama_buffers(log: str) -> dict:
    """llama.cpp buffer allocations per device/kind from its log (needs -v in recent builds), in MiB.
    Example line: 'load_tensors:        CUDA0 model buffer size =   934.70 MiB'.
    Recent builds first do a dry 'fit' pass (sizes 0.00 or repeated), so the LAST value per key wins."""
    out: dict[str, float] = {}
    for dev, kind, mib in _BUF.findall(log):
        out[f"{dev}_{kind}".replace("CUDA_Host", "host").lower()] = float(mib)
    out["gpu_total_mib"] = sum(v for k, v in out.items() if k.startswith("cuda0"))
    return out


def parse_llama_ppl(log: str) -> float | None:
    """'Final estimate: PPL = 9.1234 +/- 0.12345' -> 9.1234"""
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)", log)
    return float(m.group(1)) if m else None

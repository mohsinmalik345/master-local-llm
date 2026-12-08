"""Data layer for the P8 accuracy-vs-performance dashboard (no Streamlit import: unit-testable).

Every course experiment logs records with llmlab.measure.save_result:
    {"timestamp": ..., "config": {...}, "result": {...}, "hardware": {...}}
but each project names its fields differently (P5: ttft_s_mean, P4: decode_tok_s, M12: accuracy...). This module
  1. loads the JSONL files by experiment name (missing file -> no rows; malformed line -> skipped and counted),
  2. flattens config/result into one row per record,
  3. maps known aliases onto canonical columns (model, quant, runtime, quality, ppl, vram_gib, tok_s, ttft_s,
     latency_s), leaving unknown keys untouched so nothing is lost,
  4. computes Pareto frontiers (best quality for a given cost).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

SOURCES = ["quant_lab", "eval_framework", "inference_benchmark", "kv_cache_experiment"]

# canonical column -> candidate flattened keys, first non-null wins (order = preference)
ALIASES: dict[str, list[str]] = {
    "model": ["config.model", "config.model_id", "config.gguf", "config.model_name"],
    "quant": ["config.quant", "config.weight_format", "config.precision", "config.dtype", "config.format"],
    "runtime": ["config.runtime", "config.backend", "config.framework", "config.engine"],
    "kv_cache": ["config.kv_cache_type", "config.kv_dtype", "config.ctk", "config.cache_type_k"],
    "context": ["config.context", "config.ctx", "config.n_ctx", "config.context_length", "config.max_context"],
    "quality": ["result.quality", "result.accuracy", "result.mmlu_acc", "result.acc", "result.score",
                "result.strict_em"],
    "ppl": ["result.ppl", "result.perplexity", "result.wikitext_ppl"],
    "kl": ["result.kl", "result.mean_kl", "result.mean_kl_vs_bf16", "result.kld"],
    "vram_gib": ["result.vram_gib", "result.peak_vram_gib", "result.device_used_gib", "result.peak_alloc_gib",
                 "result.peak_gb", "result.vram_gb", "result.memory_gib"],
    "tok_s": ["result.decode_tok_s", "result.decode_tok_s_mean", "result.tok_s", "result.tokens_per_s",
              "result.aggregate_tok_s_mean"],
    "ttft_s": ["result.ttft_s", "result.ttft_s_mean", "result.ttft_s_median"],
    "latency_s": ["result.latency_s", "result.latency_s_mean", "result.total_gen_s", "result.total_s"],
    "load_s": ["result.load_s", "result.load_time_s"],
}
MS_ALIASES = {"ttft_s": ["result.ttft_ms", "result.ttft_ms_mean"], "latency_s": ["result.latency_ms"]}
NUMERIC = ["quality", "ppl", "kl", "vram_gib", "tok_s", "ttft_s", "latency_s", "load_s", "context"]
LOWER_IS_BETTER = {"ppl", "kl", "vram_gib", "ttft_s", "latency_s", "load_s"}


def read_jsonl(path: Path) -> tuple[list[dict], int]:
    """Return (records, number of malformed lines). A partially written last line is just skipped."""
    records, bad = [], 0
    if not path.exists():
        return records, bad
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        if isinstance(rec, dict):
            records.append(rec)
        else:
            bad += 1
    return records, bad


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (list, tuple)):
            out[key] = json.dumps(v)  # keep lists displayable in a table
        else:
            out[key] = v
    return out


def normalize(records: list[dict], source: str) -> pd.DataFrame:
    rows = []
    for rec in records:
        flat = flatten({k: v for k, v in rec.items() if k != "hardware"})
        hw = rec.get("hardware") if isinstance(rec.get("hardware"), dict) else {}
        devs = hw.get("devices") or hw.get("nvidia_smi") or []  # llmlab.hardware.collect() layout
        gpu = devs[0].get("name") if isinstance(devs, list) and devs and isinstance(devs[0], dict) else None
        row = {"source": source, "gpu": gpu or "cpu/unknown", **flat}
        for canon, keys in ALIASES.items():
            row[canon] = next((flat[k] for k in keys if flat.get(k) not in (None, "")), None)
        if row["quant"] is None:  # fall back to the quant type in a GGUF file name, e.g. qwen2.5-0.5b-q4_k_m.gguf
            m = re.search(r"[-_.]((?:i?q\d\w*?)|fp16|f16|bf16|f32)\.gguf$", str(flat.get("config.gguf") or flat.get("config.model") or ""), re.I)
            row["quant"] = m.group(1).lower() if m else None
        for canon, keys in MS_ALIASES.items():
            if row.get(canon) is None:
                ms = next((flat[k] for k in keys if flat.get(k) is not None), None)
                row[canon] = None if ms is None else _num(ms) / 1000 if _num(ms) is not None else None
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in NUMERIC:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("model", "quant", "runtime", "kv_cache"):
        if c in df:
            df[c] = df[c].astype("string").fillna("?")
    return df


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_all(results_dir: str | Path, sources: list[str] = SOURCES) -> tuple[pd.DataFrame, dict]:
    """Load and normalise every source. Returns (combined frame, status per source)."""
    results_dir = Path(results_dir)
    frames, status = [], {}
    for s in sources:
        recs, bad = read_jsonl(results_dir / f"{s}.jsonl")
        status[s] = {"records": len(recs), "malformed_lines": bad, "found": (results_dir / f"{s}.jsonl").exists()}
        if recs:
            frames.append(normalize(recs, s))
    df = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    return df, status


def pareto_front(df: pd.DataFrame, cost: str, quality: str) -> pd.DataFrame:
    """Rows not dominated by any other row: no other row has <= cost AND >= quality with one strictly better.
    'Quality' columns listed in LOWER_IS_BETTER (ppl, kl) are treated as lower-is-better automatically,
    and so is the cost unless it is a speed (tok_s), where higher is better."""
    d = df.dropna(subset=[cost, quality])
    if d.empty:
        return d
    c = -d[cost] if cost == "tok_s" else d[cost]
    q = -d[quality] if quality in LOWER_IS_BETTER else d[quality]
    order = sorted(range(len(d)), key=lambda i: (c.iloc[i], -q.iloc[i]))
    keep, best_q = [], float("-inf")
    for i in order:  # sweep by increasing cost; keep a point only if it beats every cheaper point's quality
        if q.iloc[i] > best_q:
            keep.append(i)
            best_q = q.iloc[i]
    return d.iloc[keep]

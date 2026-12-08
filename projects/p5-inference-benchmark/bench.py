"""Project P5 -- local inference benchmark: llama.cpp vs Ollama vs Transformers (vs vLLM when reachable).

Identical prompts, greedy decoding and max_tokens for every backend; streaming clients measure, per request,
TTFT, decode tok/s and end-to-end latency; each concurrency level (default 1, 2, 4 simultaneous requests) is
repeated and reported as mean +- stdev; aggregate throughput = all generated tokens / wall time of the burst.
Every (backend, concurrency) cell is appended to results/inference_benchmark.jsonl via llmlab.measure.save_result.

Run (from the course root; the llama-server it starts is stopped before the locked command ends):
  ~/llm-lab/venv/Scripts/python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python \
      projects/p5-inference-benchmark/bench.py
  ... --backends llama.cpp ollama --concurrency 1 4 --repeats 5
  ... --backends vllm --vllm-url http://localhost:8000        (🔒 vLLM server running in WSL2/Linux)
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "09-runtimes" / "code"))  # the clients built in Lesson 9.6
from runtime_clients import (PROMPTS, GenResult, TransformersBackend, llama_server, messages_for,  # noqa: E402
                             ollama_chat_stream, openai_chat_stream)
from llmlab.measure import save_result  # noqa: E402
from llmlab.paths import gguf_dir, lab_home  # noqa: E402


def mean_sd(xs: list[float]) -> tuple[float | None, float | None]:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def burst(call, n: int) -> tuple[list[GenResult], float]:
    """Fire n requests at the same instant (prompt i uses PROMPTS[i % 4]); return results and wall time."""
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures = [pool.submit(call, PROMPTS[i % len(PROMPTS)], t0) for i in range(n)]
        results = [f.result() for f in futures]
    return results, time.perf_counter() - t0


def summarize(reps: list[tuple[list[GenResult], float]]) -> dict:
    """reps: one (results, wall_s) per repetition -> per-cell statistics across repetitions."""
    per_rep = {"ttft_s": [], "decode_tok_s": [], "latency_s": [], "aggregate_tok_s": []}
    for results, wall in reps:
        per_rep["ttft_s"].append(statistics.mean(r.ttft_s for r in results))
        dec = [r.decode_tok_s for r in results if r.decode_tok_s]
        per_rep["decode_tok_s"].append(statistics.mean(dec) if dec else None)
        per_rep["latency_s"].append(statistics.mean(r.total_s for r in results))
        per_rep["aggregate_tok_s"].append(sum(r.new_tokens for r in results) / wall)
    out = {}
    for k, xs in per_rep.items():
        out[k + "_mean"], out[k + "_sd"] = mean_sd(xs)
    out["new_tokens_mean"] = statistics.mean(r.new_tokens for results, _ in reps for r in results)
    return out


@contextlib.contextmanager
def backend(name: str, cfg: dict, max_conc: int, args):
    """Yield call(prompt, t_submit) -> GenResult, plus a metadata dict; None if the backend is unavailable."""
    ctx = cfg["context_per_request"]
    if name == "llama.cpp":
        c = cfg["llama_cpp"]
        server_args = [*c["extra_args"], "-c", str(ctx * max_conc), "-np", str(max_conc), "--no-webui"]
        log = lab_home() / "logs" / "p5_llama_server.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with llama_server(gguf_dir() / c["gguf"], c["port"], server_args, log) as url:
            yield (lambda p, t0: openai_chat_stream(url, "qwen", messages_for(p), cfg["max_tokens"],
                                                    backend="llama.cpp", t_submit=t0)), \
                {"gguf": c["gguf"], "server_args": server_args}
    elif name == "ollama":
        c = cfg["ollama"]
        try:
            httpx.get(c["url"] + "/api/version", timeout=3)
        except httpx.HTTPError:
            yield None, {"skipped": f"Ollama not reachable at {c['url']}"}
            return
        try:
            yield (lambda p, t0: ollama_chat_stream(c["url"], c["model"], messages_for(p), cfg["max_tokens"],
                                                    num_ctx=ctx, t_submit=t0)), \
                {"model": c["model"], "num_ctx": ctx,
                 "note": "server-side parallelism = OLLAMA_NUM_PARALLEL (not changed by this script)"}
        finally:
            httpx.post(c["url"] + "/api/generate", json={"model": c["model"], "keep_alive": 0}, timeout=60)
    elif name == "transformers":
        c = cfg["transformers"]
        hf = TransformersBackend(c["model"], dtype=c["dtype"])
        try:
            yield (lambda p, t0: hf.generate(messages_for(p), cfg["max_tokens"], t_submit=t0)), \
                {"model": c["model"], "dtype": c["dtype"], "load_s": hf.load_s,
                 "note": "in-process, requests serialised by a lock (naive service)"}
        finally:
            del hf
            gc.collect()
            with contextlib.suppress(ImportError):
                import torch
                torch.cuda.empty_cache()
    elif name == "vllm":
        c = cfg["vllm"]
        try:
            httpx.get(c["url"] + "/v1/models", timeout=3).raise_for_status()
        except httpx.HTTPError:
            yield None, {"skipped": f"vLLM not reachable at {c['url']} (🔒 needs Linux/WSL2; see Lesson 9.3)"}
            return
        yield (lambda p, t0: openai_chat_stream(c["url"], c["model"], messages_for(p), cfg["max_tokens"],
                                                backend="vllm", t_submit=t0)), {"model": c["model"]}
    else:
        raise ValueError(f"unknown backend {name}")


def fmt(m, s, scale=1.0, digits=1):
    return "n/a" if m is None else f"{m * scale:.{digits}f} ± {s * scale:.{digits}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    ap.add_argument("--backends", nargs="*")
    ap.add_argument("--concurrency", nargs="*", type=int)
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--vllm-url")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    for key in ("backends", "concurrency", "repeats", "max_tokens"):
        if getattr(args, key):
            cfg[key] = getattr(args, key)
    if args.vllm_url:
        cfg["vllm"]["url"] = args.vllm_url

    rows = []
    for name in cfg["backends"]:
        with backend(name, cfg, max(cfg["concurrency"]), args) as (call, meta):
            if call is None:
                print(f"[{name}] skipped: {meta['skipped']}")
                continue
            print(f"[{name}] warming up ...", flush=True)
            call(PROMPTS[0], None)
            for n in cfg["concurrency"]:
                reps = [burst(call, n) for _ in range(cfg["repeats"])]
                stats = summarize(reps)
                rows.append((name, n, stats))
                print(f"[{name}] concurrency {n}: TTFT {fmt(stats['ttft_s_mean'], stats['ttft_s_sd'], 1e3, 0)} ms,"
                      f" aggregate {fmt(stats['aggregate_tok_s_mean'], stats['aggregate_tok_s_sd'])} tok/s", flush=True)
                save_result("inference_benchmark", stats, {
                    "backend": name, "concurrency": n, "repeats": cfg["repeats"], "max_tokens": cfg["max_tokens"],
                    "prompts": PROMPTS, "decoding": "greedy", "context_per_request": cfg["context_per_request"],
                    "model": "Qwen2.5-0.5B-Instruct", **meta})

    print(f"\nmax_tokens={cfg['max_tokens']}, greedy, repeats={cfg['repeats']} (mean ± stdev across repeats)\n")
    hdr = f"{'backend':<13}{'conc':>5}{'TTFT ms':>18}{'decode tok/s/req':>20}{'latency s':>16}{'aggregate tok/s':>20}"
    print(hdr)
    print("-" * len(hdr))
    for name, n, s in rows:
        print(f"{name:<13}{n:>5}{fmt(s['ttft_s_mean'], s['ttft_s_sd'], 1e3, 0):>18}"
              f"{fmt(s['decode_tok_s_mean'], s['decode_tok_s_sd']):>20}"
              f"{fmt(s['latency_s_mean'], s['latency_s_sd'], 1, 2):>16}"
              f"{fmt(s['aggregate_tok_s_mean'], s['aggregate_tok_s_sd']):>20}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # model text on a cp1252 console
    main()

"""Project 6, llama.cpp track -- GGUF Q4_K_M with KV-cache quantization, micro-batch size and -ngl offload sweeps.

For each configuration:
  quality  llama-perplexity -c 512 --chunks 40 on WikiText-2 test (same windows as hf_steps.py)
  memory   GPU buffers llama.cpp allocates (model + KV + compute) at the deployment context (--ctx, default 4096),
           read from its log -- this is what must fit the budget
  speed    llama-bench: pp512 (prefill tok/s) and tg128 (decode tok/s)

Configs (name: flags):
  q4km          -ngl 99                                   (all layers on GPU, fp16 KV, -ub 512)
  q4km-ub128    -ngl 99 -ub 128                           (smaller compute buffer: logits for 128 tokens, not 512)
  q4km-kv8      -ngl 99 -ub 128 -ctk q8_0 -ctv q8_0 -fa on
  q4km-kv4      -ngl 99 -ub 128 -ctk q4_0 -ctv q4_0 -fa on
  q4km-k8v4     -ngl 99 -ub 128 -ctk q8_0 -ctv q4_0 -fa on   (keys are the outlier-sensitive half)
  ngl-N         -ngl N  -ub 128 (N of 28 layers on GPU, rest on CPU) for N in --ngl-sweep

Run (via the lock; each config is short):
    python tools/gpu_lock_run.py python projects/p6-limited-gpu-optimization/llamacpp_steps.py --configs q4km q4km-ub128
    python tools/gpu_lock_run.py python projects/p6-limited-gpu-optimization/llamacpp_steps.py --configs ngl --ngl-sweep 0 14 28
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BUDGET_GIB, GGUF_Q4KM, PPL_CHUNKS, PPL_CTX, eval_text_path, parse_llama_buffers,  # noqa: E402
                    parse_llama_ppl)

from llmlab.measure import save_result  # noqa: E402
from llmlab.paths import llama_cpp_bin  # noqa: E402

CONFIGS = {
    "q4km": ["-ngl", "99"],
    "q4km-ub128": ["-ngl", "99", "-ub", "128"],
    "q4km-kv8": ["-ngl", "99", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on"],
    "q4km-kv4": ["-ngl", "99", "-ub", "128", "-ctk", "q4_0", "-ctv", "q4_0", "-fa", "on"],
    "q4km-k8v4": ["-ngl", "99", "-ub", "128", "-ctk", "q8_0", "-ctv", "q4_0", "-fa", "on"],
}


def exe(name: str) -> str:
    p = llama_cpp_bin(name)
    if p is None:
        sys.exit(f"{name} not found (set LLAMA_CPP_DIR or put llama.cpp in ~/llm-lab/llama.cpp)")
    return str(p)


def run(cmd: list[str], timeout=600) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")


def measure(name: str, flags: list[str], model: str, ctx: int) -> dict:
    text = str(eval_text_path())
    ppl_log = run([exe("llama-perplexity"), "-m", model, "-f", text, "-c", str(PPL_CTX), "--chunks", str(PPL_CHUNKS),
                   *flags])
    mem_log = run([exe("llama-perplexity"), "-v", "-m", model, "-f", text, "-c", str(ctx), "--chunks", "1", *flags])
    bench = run([exe("llama-bench"), "-m", model, "-p", "512", "-n", "128", "-r", "3", "-o", "json", *flags])
    rec = {"ppl": parse_llama_ppl(ppl_log.stderr + ppl_log.stdout)}
    rec.update(parse_llama_buffers(mem_log.stderr + mem_log.stdout))
    try:
        for r in json.loads(bench.stdout):
            key = "prefill_tok_s" if r["n_prompt"] > 0 else "decode_tok_s"
            rec[key] = r["avg_ts"]
    except (json.JSONDecodeError, KeyError):
        rec["bench_error"] = (bench.stderr or bench.stdout)[-300:]
    if rec["ppl"] is None:
        rec["ppl_error"] = (ppl_log.stderr or ppl_log.stdout)[-300:]
    rec["fits_budget"] = rec["gpu_total_mib"] / 1024 <= BUDGET_GIB if rec.get("gpu_total_mib") else None
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(GGUF_Q4KM))
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS) + ["ngl"])
    ap.add_argument("--ngl-sweep", type=int, nargs="+", default=[0, 7, 14, 21, 28])
    ap.add_argument("--ctx", type=int, default=4096, help="deployment context used for the memory measurement")
    args = ap.parse_args()
    if not Path(args.model).exists():
        sys.exit(f"Missing {args.model}. Download: huggingface_hub.hf_hub_download('Qwen/Qwen2.5-1.5B-Instruct-GGUF', "
                 "'qwen2.5-1.5b-instruct-q4_k_m.gguf', local_dir=<gguf dir>)")
    todo = []
    for c in args.configs:
        if c == "ngl":
            todo += [(f"ngl-{n}", ["-ngl", str(n), "-ub", "128"]) for n in args.ngl_sweep]
        else:
            todo.append((c, CONFIGS[c]))
    print(f"model={Path(args.model).name} budget={BUDGET_GIB} GiB, memory at ctx={args.ctx}, ppl {PPL_CHUNKS}x{PPL_CTX}")
    print(f"{'config':<12}{'PPL':>8}{'GPU MiB':>9}{'model':>8}{'KV':>7}{'compute':>9}{'fits':>6}{'pp512':>8}{'tg128':>8}")
    for name, flags in todo:
        r = measure(name, flags, args.model, args.ctx)
        print(f"{name:<12}{r['ppl'] or float('nan'):8.3f}{r.get('gpu_total_mib', 0):9.0f}{r.get('cuda0_model', 0):8.0f}"
              f"{r.get('cuda0_kv', 0):7.0f}{r.get('cuda0_compute', 0):9.0f}{str(r['fits_budget']):>6}"
              f"{r.get('prefill_tok_s', float('nan')):8.0f}{r.get('decode_tok_s', float('nan')):8.1f}")
        for k in ("ppl_error", "bench_error"):
            if k in r:
                print(f"   {k}: {r[k]}")
        save_result("p6_steps", {"status": "ok", **r},
                    {"model": Path(args.model).name, "step": name, "flags": " ".join(flags), "framework": "llama.cpp",
                     "budget_gib": BUDGET_GIB, "ctx_for_memory": args.ctx,
                     "ppl": f"wikitext2-test {PPL_CHUNKS}x{PPL_CTX} second-half", "batch": 1})


if __name__ == "__main__":
    main()

"""Lesson 13.2 -- Concurrent inference workloads: two processes sharing a GPU vs one process batching.

Measures decode tokens/s of llama.cpp's llama-bench (text generation test, -p 0 -n N):
  1. one process alone
  2. two identical processes started at the same moment (the GPU time-slices between CUDA contexts)
  3. one process decoding 2 sequences in a batch (llama-batched-bench -npl 2)
Shows why "run another copy of the model" is the worst way to serve two users.

Run (the whole script is ONE locked job; it starts the concurrent processes itself):
    python tools/gpu_lock_run.py python modules/13-performance-engineering/code/concurrent_workloads.py
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys

from llmlab.measure import save_result
from llmlab.paths import gguf_dir, llama_cpp_bin


def bench_cmd(model: str, n: int) -> list[str]:
    exe = llama_cpp_bin("llama-bench")
    if exe is None:
        sys.exit("llama-bench not found: set LLAMA_CPP_DIR or install llama.cpp into ~/llm-lab/llama.cpp")
    return [str(exe), "-m", model, "-p", "0", "-n", str(n), "-ngl", "99", "-r", "3", "-o", "json"]


def tg_tok_s(stdout: str) -> float:
    return json.loads(stdout)[0]["avg_ts"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(gguf_dir() / "qwen2.5-0.5b-instruct-q4_k_m.gguf"))
    ap.add_argument("--n", type=int, default=128)
    args = ap.parse_args()
    alone = tg_tok_s(subprocess.run(bench_cmd(args.model, args.n), capture_output=True, text=True, check=True).stdout)
    procs = [subprocess.Popen(bench_cmd(args.model, args.n), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
             for _ in range(2)]
    pair = [tg_tok_s(p.communicate()[0]) for p in procs]
    bb = llama_cpp_bin("llama-batched-bench")
    out = subprocess.run([str(bb), "-m", args.model, "-c", "4096", "-npp", "16", "-ntg", str(args.n), "-npl", "1,2",
                          "-ngl", "99"], capture_output=True, text=True, check=True).stdout
    rows = [l for l in out.splitlines() if re.match(r"\|\s+\d+\s+\|", l)]
    # columns: PP | TG | B | N_KV | T_PP s | S_PP t/s | T_TG s | S_TG t/s | T s | S t/s
    s_tg = {int(r.split("|")[3]): float(r.split("|")[8]) for r in rows}
    print(f"model={args.model} decode {args.n} tokens, all layers on GPU")
    print(f"1 process alone                : {alone:7.1f} tok/s")
    print(f"2 processes concurrently       : {pair[0]:7.1f} + {pair[1]:7.1f} = {sum(pair):7.1f} tok/s total")
    print(f"1 process, batch of 2 sequences: {s_tg.get(2, float('nan')):7.1f} tok/s total "
          f"(batch 1 in the same tool: {s_tg.get(1, float('nan')):.1f})")
    save_result("m13_concurrency", {"alone": alone, "pair": pair, "batched_1": s_tg.get(1), "batched_2": s_tg.get(2)},
                {"model": args.model, "n": args.n, "runtime": "llama.cpp b12952", "ngl": 99}, include_hardware=False)


if __name__ == "__main__":
    main()

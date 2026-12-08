"""Lesson 3.5: partial GPU offload in llama.cpp: decode/prefill speed vs number of layers in VRAM (-ngl).

llama.cpp keeps `-ngl N` transformer layers in VRAM and computes the rest ON THE CPU from system RAM (it does not
stream those weights over PCIe every token, unlike Accelerate's offload in offload_demo.py). Expected decode time
per token ~ bytes_on_gpu / B_gpu + bytes_on_cpu / B_cpu_effective.

Run:  python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/offload_llamacpp.py
"""
import argparse
import json
import subprocess
import sys

from llmlab.measure import save_result
from llmlab.paths import gguf_dir, llama_cpp_bin


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", default=str(gguf_dir() / "qwen2.5-1.5b-instruct-q4_k_m.gguf"))
    ap.add_argument("--ngl", default="0,7,14,21,28,99", help="layer counts to test (99 = all, incl. output layer)")
    ap.add_argument("--n-prompt", type=int, default=256)
    ap.add_argument("--n-gen", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    exe = llama_cpp_bin("llama-bench")
    if exe is None:
        sys.exit("llama-bench not found: set LLAMA_CPP_DIR or install llama.cpp into ~/llm-lab/llama.cpp (Module 9).")
    cmd = [str(exe), "-m", args.gguf, "-ngl", args.ngl, "-p", str(args.n_prompt), "-n", str(args.n_gen),
           "-r", "2", "-t", str(args.threads), "-o", "json"]
    print("running:", " ".join(cmd), flush=True)
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except FileNotFoundError:
        sys.exit(f"cannot run {exe}")
    if out.returncode != 0:
        sys.exit(f"llama-bench failed:\n{out.stderr[-2000:]}")
    rows = json.loads(out.stdout)
    print(f"\nmodel: {rows[0]['model_type']}, {rows[0]['model_size'] / 1e9:.2f} GB, "
          f"{rows[0]['model_n_params'] / 1e9:.2f} B params, backend {rows[0].get('backends')}, build {rows[0].get('build_commit')}")
    print(f"{'-ngl':>5} {'test':>8} {'tok/s':>10}")
    res = {}
    for r in rows:
        test = f"pp{r['n_prompt']}" if r["n_prompt"] else f"tg{r['n_gen']}"
        res[f"ngl{r['n_gpu_layers']}_{test}"] = r["avg_ts"]
        print(f"{r['n_gpu_layers']:5d} {test:>8} {r['avg_ts']:10.1f}")
    save_result("m03_offload_llamacpp", res, {"gguf": args.gguf, "ngl": args.ngl, "n_prompt": args.n_prompt,
                                              "n_gen": args.n_gen, "threads": args.threads,
                                              "build": rows[0].get("build_commit")})


if __name__ == "__main__":
    main()

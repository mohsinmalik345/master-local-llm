"""Measure prefill and decode speed of the same model at 16, 8 and ~4.85 bits with llama-bench, next to the
memory-bandwidth bound computed from the real file size. Grounds lesson 16.1's bit-width comparison.

Run through the lab lock (it uses the GPU):
    python tools/gpu_lock_run.py python modules/16-selection/code/bench_quants.py
Options: --quants fp16 q8_0 q4_k_m   --prompt 128 --gen 32 --reps 2 --ngl 99 (0 = CPU only)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from llmlab.measure import save_result
from llmlab.paths import gguf_dir, llama_cpp_bin

GiB = 2**30


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quants", nargs="+", default=["fp16", "q8_0", "q4_k_m"])
    p.add_argument("--stem", default="qwen2.5-0.5b-instruct", help="GGUF file prefix in llmlab.paths.gguf_dir()")
    p.add_argument("--prompt", type=int, default=128)
    p.add_argument("--gen", type=int, default=32)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--ngl", type=int, default=99, help="layers on the GPU (0 = CPU only)")
    p.add_argument("--bandwidth", type=float, default=134.0,
                   help="GB/s for the bound column (reference machine measured copy bandwidth)")
    a = p.parse_args()

    bench = llama_cpp_bin("llama-bench")
    if bench is None:
        sys.exit("llama-bench not found: set LLAMA_CPP_DIR or install llama.cpp into ~/llm-lab/llama.cpp")
    rows = []
    for q in a.quants:
        path = gguf_dir() / f"{a.stem}-{q}.gguf"
        if not path.exists():
            sys.exit(f"missing {path} -- download it or create it with llama-quantize (Module 5, lesson 5.5)")
        cmd = [str(bench), "-m", str(path), "-p", str(a.prompt), "-n", str(a.gen), "-r", str(a.reps),
               "-ngl", str(a.ngl), "-o", "json"]
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode != 0:
            sys.exit(f"llama-bench failed for {q}:\n{out.stderr[-2000:]}")
        tests = json.loads(out.stdout)
        pp = next(t for t in tests if t["n_prompt"] > 0 and t["n_gen"] == 0)
        tg = next(t for t in tests if t["n_gen"] > 0 and t["n_prompt"] == 0)
        size = tg["model_size"]
        row = {"quant": q, "file_gib": size / GiB, "bits_per_weight": size * 8 / tg["model_n_params"],
               "pp_tok_s": pp["avg_ts"], "pp_std": pp["stddev_ts"], "tg_tok_s": tg["avg_ts"], "tg_std": tg["stddev_ts"],
               "tg_bound_tok_s": a.bandwidth * 1e9 / size}
        row["tg_fraction_of_bound"] = row["tg_tok_s"] / row["tg_bound_tok_s"]
        rows.append(row)
        save_result("selection_quant_bench", row, {
            "model": f"{a.stem} (Qwen/Qwen2.5-0.5B-Instruct GGUF)", "quant": q, "framework": "llama.cpp llama-bench",
            "build": tg.get("build_number"), "backend": tg.get("backends"), "ngl": a.ngl, "n_prompt": a.prompt,
            "n_gen": a.gen, "reps": a.reps, "batch": 1, "kv_dtype": tg.get("type_k"), "flash_attn": tg.get("flash_attn")})

    print(f"llama-bench build {tg.get('build_number')}, backend {tg.get('backends')}, -ngl {a.ngl}, "
          f"pp{a.prompt} / tg{a.gen}, {a.reps} reps\n")
    print("| quant | file GiB | bits/weight | prefill tok/s | decode tok/s | decode bound @ "
          f"{a.bandwidth:g} GB/s | % of bound |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['quant']} | {r['file_gib']:.3f} | {r['bits_per_weight']:.2f} | {r['pp_tok_s']:,.0f} +/- {r['pp_std']:.0f}"
              f" | {r['tg_tok_s']:.1f} +/- {r['tg_std']:.1f} | {r['tg_bound_tok_s']:.0f} | {100 * r['tg_fraction_of_bound']:.0f}% |")


if __name__ == "__main__":
    main()

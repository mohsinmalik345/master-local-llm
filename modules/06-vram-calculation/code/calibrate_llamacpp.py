"""Lesson 6.3: read llama.cpp's own memory accounting (model / KV / compute buffers) at several context sizes and
compare it with llmlab.vram.estimate.

llama.cpp allocates the WHOLE KV cache for -c tokens up front, so the buffers printed at start-up are the real
footprint, independent of how long the prompt is. With `-lv 4` (verbose) it prints lines like:

    load_tensors:        CUDA0 model buffer size =   942.43 MiB
    llama_kv_cache:      CUDA0 KV buffer size =    48.00 MiB
    sched_reserve:      CUDA0 compute buffer size =   307.77 MiB
    common_memory_breakdown_print: |   - CUDA0 (...) |  6140 = 3771 + (1298 =   942 +  48 +  307) +  1071 |

The functions parse_llama_log() and run_llama() are reused by Project 4.

    python tools/gpu_lock_run.py python modules/06-vram-calculation/code/calibrate_llamacpp.py
    python tools/gpu_lock_run.py python modules/06-vram-calculation/code/calibrate_llamacpp.py --gguf q4_k_m --ctk q8_0 --ctv q8_0
"""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

from llmlab import vram
from llmlab.measure import save_result
from llmlab.paths import gguf_dir, llama_cpp_bin

_NUM = r"([\d.]+)"
_PATTERNS = {
    "model": re.compile(rf"load_tensors:\s+(\S+) model buffer size =\s+{_NUM} MiB"),
    "kv": re.compile(rf"llama_kv_cache:\s+(\S+) KV buffer size =\s+{_NUM} MiB"),
    "compute": re.compile(rf"sched_reserve:\s+(\S+) compute buffer size =\s+{_NUM} MiB"),
    "output": re.compile(rf"llama_context:\s+(\S+)\s+output buffer size =\s+{_NUM} MiB"),
}
_KV_SUMMARY = re.compile(rf"llama_kv_cache: size =\s+{_NUM} MiB \(\s*(\d+) cells,\s+(\d+) layers,\s+(\d+)/(\d+) seqs\), "
                         rf"K \((\w+)\):\s+{_NUM} MiB, V \((\w+)\):\s+{_NUM} MiB")
_BREAKDOWN = re.compile(r"\|\s+-\s+(\S+) \(.*?\)\s+\|\s+(\d+) = (\d+) \+ \((\d+) =\s+(\d+) \+\s+(\d+) \+\s+(\d+)\) \+\s+(\d+)")
_SPEED = re.compile(rf"(prompt eval|\s eval) time =\s+{_NUM} ms /\s+(\d+) (?:tokens|runs).*?{_NUM} tokens per second")


def parse_llama_log(text: str) -> dict:
    """Extract buffer sizes (MiB, per device) and speeds from a llama.cpp log. Pure function (unit-tested)."""
    r: dict = {k: {} for k in _PATTERNS}
    for key, pat in _PATTERNS.items():
        for dev, mib in pat.findall(text):
            r[key][dev] = r[key].get(dev, 0.0) + float(mib)  # several lines per device are possible (e.g. SWA)
    kvs = _KV_SUMMARY.findall(text)
    if kvs:
        size, cells, layers, _, seqs, kt, kmib, vt, vmib = kvs[0]
        r["kv_summary"] = {"size_mib": float(size), "cells": int(cells), "layers": int(layers), "seqs": int(seqs),
                           "k_type": kt, "k_mib": float(kmib), "v_type": vt, "v_mib": float(vmib)}
    m = _BREAKDOWN.search(text)
    if m:
        dev, total, free, self_, model, context, compute, unacc = m.groups()
        r["breakdown"] = {"device": dev, "total": int(total), "free": int(free), "self": int(self_), "model": int(model),
                          "context": int(context), "compute": int(compute), "unaccounted": int(unacc)}
    for kind, ms, n, tps in _SPEED.findall(text):
        r["prompt_tok_s" if kind.startswith("prompt") else "eval_tok_s"] = float(tps)
    return r


def gguf_path(name: str) -> Path:
    """'q4_k_m' -> ~/llm-lab/models/gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf; a path is returned unchanged."""
    p = Path(name)
    return p if p.suffix == ".gguf" else gguf_dir() / f"qwen2.5-0.5b-instruct-{name}.gguf"


def run_llama(model: Path, ctx: int, ctk: str = "f16", ctv: str = "f16", n_predict: int = 16, prompt: str = "Hello",
              prompt_file: Path | None = None, flash_attn: str = "on", ngl: int = 99, extra: list[str] | None = None,
              timeout: int = 240) -> dict:
    """Run llama-completion once (non-interactive) and return parse_llama_log() of its log plus the exit code."""
    exe = llama_cpp_bin("llama-completion")
    if exe is None:
        raise SystemExit("llama-completion not found: put llama.cpp binaries in ~/llm-lab/llama.cpp or set LLAMA_CPP_DIR")
    if not Path(model).exists():
        raise SystemExit(f"GGUF file not found: {model}")
    cmd = [str(exe), "-m", str(model), "-c", str(ctx), "-n", str(n_predict), "-ngl", str(ngl), "-ctk", ctk, "-ctv", ctv,
           "-fa", flash_attn, "--fit", "off", "-no-cnv", "-lv", "4", "--temp", "0", "--seed", "0"]
    cmd += ["-f", str(prompt_file)] if prompt_file else ["-p", prompt]
    cmd += extra or []
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    log = proc.stdout + proc.stderr
    r = parse_llama_log(log)
    r["returncode"] = proc.returncode
    if proc.returncode != 0:
        r["error_tail"] = log[-600:]
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gguf", default="fp16", help="fp16 | q8_0 | q4_k_m | path/to/model.gguf")
    p.add_argument("--contexts", nargs="+", type=int, default=[1024, 4096, 8192, 16384, 32768])
    p.add_argument("--ctk", default="f16")
    p.add_argument("--ctv", default="f16")
    p.add_argument("--no-save", action="store_true")
    a = p.parse_args()

    model = gguf_path(a.gguf)
    spec = vram.EXAMPLES["Qwen2.5-0.5B"]
    fmt = {"fp16": "fp16", "q8_0": "q8_0", "q4_k_m": "q4_k_m"}.get(a.gguf, "fp16")
    kvmap = {"f16": "fp16", "q8_0": "q8_0", "q4_0": "q4_0", "f32": "fp32", "bf16": "bf16"}
    file_mib = model.stat().st_size / 2**20 if model.exists() else float("nan")
    print(f"model {model.name}: file {file_mib:.1f} MiB, llmlab predicts weights "
          f"{vram.weight_bytes(spec, fmt) / 2**20:.1f} MiB ({fmt})\n")
    hdr = (f"{'ctx':>6} | {'GPU model':>9} {'CPU model':>9} | {'KV':>7} {'KV pred':>7} | {'compute':>7} {'act pred':>8} | "
           f"{'self':>5} {'unacc.':>6} | {'pred tot':>8}")
    print(hdr + "\n" + "-" * len(hdr))
    for ctx in a.contexts:
        r = run_llama(model, ctx, a.ctk, a.ctv)
        if r["returncode"] != 0:
            print(f"{ctx:>6} | FAILED: {r.get('error_tail', '')[-300:]}")
            continue
        gpu_model = r["model"].get("CUDA0", 0.0)
        cpu_model = sum(v for k, v in r["model"].items() if k != "CUDA0")
        kv = r["kv"].get("CUDA0", 0.0)
        compute = r["compute"].get("CUDA0", 0.0)
        kv_pred = vram.kv_cache_bytes(spec, ctx, kvmap.get(a.ctk, "fp16")) / 2**20
        act_pred = vram.activation_bytes(spec, 512) / 2**20  # llama.cpp micro-batch (-ub) default is 512
        est = vram.estimate(spec, fmt, context=ctx, kv_dtype=kvmap.get(a.ctk, "fp16"), prefill_chunk=512)
        b = r.get("breakdown", {})
        print(f"{ctx:>6} | {gpu_model:9.1f} {cpu_model:9.1f} | {kv:7.1f} {kv_pred:7.1f} | {compute:7.1f} {act_pred:8.1f} | "
              f"{b.get('self', 0):5d} {b.get('unaccounted', 0):6d} | {est.total_gib * 1024:8.0f}")
        if not a.no_save:
            save_result("vram_calibration", {**r, "kv_pred_mib": kv_pred, "act_pred_mib": act_pred,
                                             "pred_total_mib": est.total_gib * 1024},
                        {"framework": "llama.cpp", "binary": "llama-completion", "model": model.name, "context": ctx,
                         "batch": 1, "ctk": a.ctk, "ctv": a.ctv, "flash_attn": "on", "ubatch": 512})


if __name__ == "__main__":
    main()

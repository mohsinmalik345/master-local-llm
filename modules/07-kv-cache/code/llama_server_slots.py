"""Lesson 7.4: how llama-server splits one KV buffer across parallel slots (-np) -- read from its own log and from
the /slots endpoint. Starts llama-server, waits until it listens, records, then stops it.

    python tools/gpu_lock_run.py python modules/07-kv-cache/code/llama_server_slots.py
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from llmlab.paths import gguf_dir, llama_cpp_bin

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "06-vram-calculation" / "code"))
from calibrate_llamacpp import parse_llama_log  # noqa: E402

CASES = [["-np", "1", "-c", "8192"],
         ["-np", "4", "-c", "8192"],
         ["-np", "4", "-c", "8192", "-kvu"],
         ["-np", "4", "-c", "8192", "-ctk", "q8_0", "-ctv", "q8_0"]]


def run_case(model: Path, args: list[str], port: int, timeout: float = 90) -> dict:
    exe = llama_cpp_bin("llama-server")
    if exe is None:
        raise SystemExit("llama-server not found (put llama.cpp in ~/llm-lab/llama.cpp or set LLAMA_CPP_DIR)")
    cmd = [str(exe), "-m", str(model), "-ngl", "99", "-fa", "on", "--fit", "off", "-lv", "4", "--port", str(port), *args]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace")
    lines, slots = [], None
    t0 = time.time()
    try:
        for line in proc.stdout:  # blocks per line; the server logs continuously during start-up
            lines.append(line)
            if "server is listening" in line or "listening on" in line:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=10) as r:
                    slots = json.loads(r.read())
                break
            if time.time() - t0 > timeout:
                break
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    log = "".join(lines)
    r = parse_llama_log(log)
    m = re.search(r"n_ctx_seq\s+=\s+(\d+)", log)
    r["n_ctx_seq"] = int(m.group(1)) if m else None
    m = re.search(r"kv_unified\s+=\s+(\w+)", log)
    r["kv_unified"] = m.group(1) if m else None
    r["slot_n_ctx"] = [s.get("n_ctx") for s in slots] if slots else None
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", default=str(gguf_dir() / "qwen2.5-0.5b-instruct-fp16.gguf"))
    ap.add_argument("--port", type=int, default=8137)
    a = ap.parse_args()
    if not Path(a.gguf).exists():
        raise SystemExit(f"missing {a.gguf}")
    print(f"{'arguments':42s} | {'kv_unified':>10} | {'n_ctx_seq':>9} | {'KV MiB':>7} | slots n_ctx")
    for case in CASES:
        r = run_case(Path(a.gguf), case, a.port)
        print(f"{' '.join(case):42s} | {str(r['kv_unified']):>10} | {str(r['n_ctx_seq']):>9} | "
              f"{r['kv'].get('CUDA0', 0):7.1f} | {r['slot_n_ctx']}")


if __name__ == "__main__":
    main()

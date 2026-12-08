"""Lesson 8.4 -- Speculative decoding in llama.cpp's server: none vs draft model vs n-gram lookup.

Starts llama-server once per mode, sends the same greedy completion request, reads the server's own timings
(predicted tokens/s, and draft tokens proposed/accepted when speculation is on), then stops the server.

Modes (flags verified with `llama-server --help`, build b12952):
  none       target only
  draft      --spec-type draft-simple -md <draft.gguf> --spec-draft-n-max N  (without --spec-type nothing is drafted)  (Qwen2.5-0.5B Q4_K_M drafting for Qwen2.5-1.5B Q4_K_M)
  ngram      --spec-type ngram-simple                (no draft model: copy candidates from earlier context)

Run (via the lock):
    python tools/gpu_lock_run.py python modules/08-inference-optimization/code/llamacpp_speculative.py
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from llmlab.measure import save_result
from llmlab.paths import gguf_dir, llama_cpp_bin

sys.path.insert(0, str(Path(__file__).resolve().parent))
from speculative import TASKS  # noqa: E402  (same prompts as the Transformers experiment)


def post(url: str, payload: dict, timeout=300) -> dict:
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(port: int, proc, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited during startup (exit {proc.returncode}); see its log")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise TimeoutError("llama-server did not become ready")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default=str(gguf_dir() / "qwen2.5-1.5b-instruct-q4_k_m.gguf"))
    ap.add_argument("--draft", default=str(gguf_dir() / "qwen2.5-0.5b-instruct-q4_k_m.gguf"))
    ap.add_argument("--n-max", type=int, default=4)
    ap.add_argument("--n-predict", type=int, default=160)
    ap.add_argument("--port", type=int, default=8093)
    args = ap.parse_args()
    exe = llama_cpp_bin("llama-server")
    if exe is None:
        sys.exit("llama-server not found (set LLAMA_CPP_DIR or install llama.cpp into ~/llm-lab/llama.cpp)")
    modes = {"none": [], "draft": ["--spec-type", "draft-simple", "-md", args.draft, "-ngld", "99", "--spec-draft-n-max", str(args.n_max)],
             "ngram": ["--spec-type", "ngram-simple"]}
    print(f"target={args.target.rsplit(chr(92), 1)[-1]} draft={args.draft.rsplit(chr(92), 1)[-1]} n_max={args.n_max} "
          f"n_predict={args.n_predict} greedy")
    print(f"{'task':<14}{'mode':<7}{'tok/s':>8}{'drafted':>9}{'accepted':>9}{'accept %':>9}")
    for mode, extra in modes.items():
        cmd = [str(exe), "-m", args.target, "-ngl", "99", "-c", "4096", "-np", "1", "--port", str(args.port), *extra]
        log = tempfile.TemporaryFile()                      # a file, not a pipe: a full pipe would block the server
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log)
        try:
            wait_ready(args.port, proc)
            for task, text in TASKS.items():
                msgs = [{"role": "user", "content": text}]
                body = {"messages": msgs, "max_tokens": args.n_predict, "temperature": 0.0, "cache_prompt": False}
                post(f"http://127.0.0.1:{args.port}/v1/chat/completions", {**body, "max_tokens": 8})  # warm-up
                r = post(f"http://127.0.0.1:{args.port}/v1/chat/completions", body)
                t = r.get("timings", {})
                dn, da = t.get("draft_n"), t.get("draft_n_accepted")
                acc = 100 * da / dn if dn else float("nan")
                print(f"{task:<14}{mode:<7}{t.get('predicted_per_second', float('nan')):8.1f}{dn or 0:9}{da or 0:9}{acc:9.1f}")
                save_result("m08_llamacpp_speculative", {"tok_s": t.get("predicted_per_second"), "draft_n": dn,
                                                         "draft_accepted": da, "predicted_n": t.get("predicted_n")},
                            {"target": args.target, "mode": mode, "task": task, "n_max": args.n_max,
                             "runtime": "llama.cpp b12952", "greedy": True}, include_hardware=False)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()


if __name__ == "__main__":
    main()

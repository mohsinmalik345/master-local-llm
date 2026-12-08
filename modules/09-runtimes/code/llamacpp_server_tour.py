"""Lesson 9.1 -- start llama-server, walk its HTTP endpoints, then stop it.

Run (from the course root, through the lab lock):
  ~/llm-lab/venv/Scripts/python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python \
      modules/09-runtimes/code/llamacpp_server_tour.py --ngl all --ctx 4096 --parallel 2

Endpoints visited: GET /health, GET /props, GET /v1/models, POST /v1/chat/completions (non-streaming, prints the
server's own `timings`), GET /slots, GET /metrics (Prometheus text; needs --metrics).
"""
import argparse
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from runtime_clients import gpu_used_mib, llama_server, messages_for  # noqa: E402
from llmlab.paths import gguf_dir, lab_home  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", default=str(gguf_dir() / "qwen2.5-0.5b-instruct-q4_k_m.gguf"))
    ap.add_argument("--ngl", default="all", help="-ngl: layers on GPU (number, 'auto' or 'all'); 0 = CPU only")
    ap.add_argument("--ctx", type=int, default=4096, help="-c: TOTAL KV-cache tokens, shared by all slots")
    ap.add_argument("--parallel", type=int, default=2, help="-np: number of slots (concurrent sequences)")
    ap.add_argument("--ctk", default="f16", help="-ctk K-cache type (f16, q8_0, q4_0, ...)")
    ap.add_argument("--ctv", default="f16", help="-ctv V-cache type (quantized V needs flash attention)")
    ap.add_argument("--fa", default="auto", choices=["on", "off", "auto"])
    ap.add_argument("--port", type=int, default=8089)
    args = ap.parse_args()

    before = gpu_used_mib()
    log = lab_home() / "logs" / "llamacpp_server_tour.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    server_args = ["-ngl", args.ngl, "-c", str(args.ctx), "-np", str(args.parallel), "-ctk", args.ctk,
                   "-ctv", args.ctv, "-fa", args.fa, "--metrics", "--no-webui"]
    print("llama-server", " ".join(server_args))
    with llama_server(args.gguf, args.port, server_args, log) as url:
        get = lambda p: httpx.get(url + p, timeout=30)  # noqa: E731
        print("\nGET /health ->", get("/health").json())
        props = get("/props").json()
        gen = props.get("default_generation_settings", {})
        print("GET /props  -> total_slots:", props.get("total_slots"), "| n_ctx per slot:", gen.get("n_ctx"),
              "| model:", Path(props.get("model_path", "")).name)
        print("               server default sampling: temperature", gen.get("params", {}).get("temperature"),
              "top_k", gen.get("params", {}).get("top_k"), "top_p", gen.get("params", {}).get("top_p"),
              "min_p", gen.get("params", {}).get("min_p"))
        print("GET /v1/models ->", [m["id"] for m in get("/v1/models").json()["data"]])

        body = {"messages": messages_for("Explain in two sentences what a KV cache is."),
                "max_tokens": 64, "temperature": 0, "seed": 0}
        r = httpx.post(url + "/v1/chat/completions", json=body, timeout=120).json()
        print("\nPOST /v1/chat/completions ->", repr(r["choices"][0]["message"]["content"][:200]))
        print("  usage  :", r["usage"])
        t = r.get("timings", {})
        print(f"  timings: prompt {t.get('prompt_n')} tok in {t.get('prompt_ms', 0):.1f} ms "
              f"({t.get('prompt_per_second', 0):.0f} tok/s) | generated {t.get('predicted_n')} tok in "
              f"{t.get('predicted_ms', 0):.1f} ms ({t.get('predicted_per_second', 0):.1f} tok/s)")

        slots = get("/slots").json()
        print("\nGET /slots ->", [{"id": s["id"], "n_ctx": s["n_ctx"], "is_processing": s["is_processing"]}
                                  for s in slots])
        metrics = get("/metrics").text
        print("GET /metrics (selected lines):")
        for line in metrics.splitlines():
            if line.startswith("llamacpp:") and any(k in line for k in (
                    "prompt_tokens_total", "tokens_predicted_total", "prompt_tokens_seconds",
                    "predicted_tokens_seconds", "requests_processing", "requests_deferred", "n_tokens_max")):
                print("  ", line)
        during = gpu_used_mib()
    print(f"\nGPU memory used (nvidia-smi): before {before} MiB, with server {during} MiB, "
          f"delta {during - before if None not in (before, during) else 'n/a'} MiB")
    print(f"server log: {log}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # model text on a cp1252 console
    main()

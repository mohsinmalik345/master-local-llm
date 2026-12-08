"""Lesson 10.4 lab -- load the same model four ways and compare what "loading" costs in each.

  1. Transformers  : safetensors from the HF cache -> PyTorch module on the GPU (bf16)
  2. llama.cpp     : a GGUF file -> llama-server process (Q8_0 by default)
  3. Ollama        : registry blob -> Ollama-managed llama-server runner (Q4_K_M)
  4. vLLM          : an already-running OpenAI endpoint (🔒 Linux/WSL2); skipped if not reachable

For each: time until the first answer can be served (load), GPU memory, prompt tokens, and one greedy answer.

Run (through the lab lock):
  ~/llm-lab/venv/Scripts/python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python \
      modules/10-loading-models/code/four_ways.py
"""
import argparse
import gc
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "modules" / "09-runtimes" / "code"))
from runtime_clients import (TransformersBackend, gpu_used_mib, http, llama_server, messages_for,  # noqa: E402
                             ollama_chat_stream, openai_chat_stream, server_up)
from llmlab import DEFAULT_MODEL  # noqa: E402
from llmlab.measure import save_result  # noqa: E402
from llmlab.paths import gguf_dir, lab_home  # noqa: E402

PROMPT = "Name the capital of France and one fact about it."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", default=str(gguf_dir() / "qwen2.5-0.5b-instruct-q8_0.gguf"))
    ap.add_argument("--ollama-model", default="qwen2.5:0.5b")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    ap.add_argument("--max-tokens", type=int, default=40)
    args = ap.parse_args()
    msgs = messages_for(PROMPT)
    rows = []

    # 1. Transformers
    import torch
    base = gpu_used_mib()
    hf = TransformersBackend(DEFAULT_MODEL, dtype="bf16")
    r = hf.generate(msgs, args.max_tokens)
    rows.append(("transformers (bf16 safetensors)", hf.load_s, gpu_used_mib() - base, r))
    del hf
    gc.collect()
    torch.cuda.empty_cache()

    # 2. llama.cpp
    base = gpu_used_mib()
    t = time.perf_counter()
    with llama_server(args.gguf, 8092, ["-ngl", "all", "-c", "4096", "-np", "1", "--no-webui"],
                      lab_home() / "logs" / "four_ways_llama.log") as url:
        load_s = time.perf_counter() - t
        r = openai_chat_stream(url, "qwen", msgs, args.max_tokens, backend="llama.cpp")
        rows.append((f"llama.cpp ({Path(args.gguf).name})", load_s, gpu_used_mib() - base, r))

    # 3. Ollama: make sure it is unloaded, then the first request includes the load
    if server_up(args.ollama_url, "/api/version"):
        http().post(args.ollama_url + "/api/generate", json={"model": args.ollama_model, "keep_alive": 0})
        time.sleep(1)
        r = ollama_chat_stream(args.ollama_url, args.ollama_model, msgs, args.max_tokens, num_ctx=4096)
        ps = [m for m in http().get(args.ollama_url + "/api/ps").json()["models"]
              if m["name"].startswith(args.ollama_model)]
        rows.append((f"ollama ({args.ollama_model})", (r.extra.get("load_duration") or 0) * 1e-9,
                     ps[0]["size_vram"] / 2**20 if ps else None, r))
        http().post(args.ollama_url + "/api/generate", json={"model": args.ollama_model, "keep_alive": 0})
    else:
        print("skip ollama: not reachable")

    # 4. vLLM
    if server_up(args.vllm_url, "/v1/models"):
        model_id = http().get(args.vllm_url + "/v1/models").json()["data"][0]["id"]
        r = openai_chat_stream(args.vllm_url, model_id, msgs, args.max_tokens, backend="vllm")
        rows.append(("vllm (running server)", None, None, r))
    else:
        print(f"skip vllm: nothing at {args.vllm_url} (🔒 start it in WSL2 -- Lesson 9.3)")

    print(f"\n{'way':<44}{'load s':>8}{'GPU MiB':>9}{'prompt tok':>11}{'TTFT ms':>9}  answer")
    for name, load_s, mem, r in rows:
        print(f"{name:<44}{(f'{load_s:.2f}' if load_s is not None else 'n/a'):>8}"
              f"{(f'{mem:.0f}' if mem is not None else 'n/a'):>9}{str(r.prompt_tokens):>11}{r.ttft_s * 1e3:>9.0f}"
              f"  {r.text[:60]!r}")
        save_result("four_ways", {"load_s": load_s, "gpu_mib": mem, **{k: v for k, v in vars(r).items()}},
                    {"way": name, "model": DEFAULT_MODEL, "decoding": "greedy", "max_tokens": args.max_tokens})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()

"""Lesson 9.2 -- walk the Ollama REST API and look at what the server actually runs.

Run (through the lab lock, because it loads a model onto the GPU):
  ~/llm-lab/venv/Scripts/python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python \
      modules/09-runtimes/code/ollama_tour.py --model qwen2.5:0.5b

It does NOT change the server configuration. It loads the model with a per-request num_ctx, prints the server's
nanosecond counters, `ollama ps`-style placement, the runner process Ollama spawned, the OpenAI-compatible /v1
endpoint, and finally unloads the model it loaded (keep_alive=0 on a request, which is a per-request option).
"""
import argparse
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from runtime_clients import messages_for, openai_chat_stream  # noqa: E402


def runner_processes():
    """Child processes of the Ollama server: these are the inference runners."""
    try:
        import psutil
    except ImportError:
        return ["(pip install psutil to list runner processes)"]
    out = []
    for p in psutil.process_iter(["name", "cmdline", "memory_info"]):
        name = (p.info["name"] or "").lower()
        if "ollama" in name or "llama-server" in name:
            try:
                parent = p.parent().name() if p.parent() else ""
            except psutil.Error:
                parent = ""
            if "ollama" in parent.lower() or "llama-server" in name:
                cmd = " ".join(p.info["cmdline"] or [])
                out.append(f"{p.info['name']} (parent {parent}, RSS {p.info['memory_info'].rss / 2**20:.0f} MiB): "
                           f"{cmd[:900]}")
    return out or ["(no runner child process found)"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--model", default="qwen2.5:0.5b")
    ap.add_argument("--num-ctx", type=int, default=2048, help="per-request context (options.num_ctx)")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--keep-loaded", action="store_true", help="do not unload the model at the end")
    args = ap.parse_args()
    h = args.host
    try:
        print("GET /api/version ->", httpx.get(h + "/api/version", timeout=5).json())
    except httpx.HTTPError:
        sys.exit(f"Ollama is not reachable at {h}. Start the Ollama app (or `ollama serve`).")
    tags = httpx.get(h + "/api/tags").json()["models"]
    print("GET /api/tags    ->", [(m["name"], m["details"]["quantization_level"], f"{m['size'] / 1e6:.0f} MB")
                                  for m in tags])
    if not any(m["name"] in (args.model, args.model + ":latest") for m in tags):
        sys.exit(f"Model {args.model} not found. Run: ollama pull {args.model}")

    show = httpx.post(h + "/api/show", json={"model": args.model}).json()
    mi = show.get("model_info", {})
    arch = mi.get("general.architecture")
    print("POST /api/show   ->", show["details"], "| capabilities:", show.get("capabilities"))
    print(f"                    {arch}.context_length={mi.get(f'{arch}.context_length')}, "
          f"block_count={mi.get(f'{arch}.block_count')}, head_count_kv={mi.get(f'{arch}.attention.head_count_kv')}")
    print("                    parameters (Modelfile PARAMETER lines):", (show.get("parameters") or "").split("\n"))

    body = {"model": args.model, "messages": messages_for("Explain in two sentences what a KV cache is."),
            "stream": False, "options": {"temperature": 0, "seed": 0, "num_predict": args.max_tokens,
                                         "num_ctx": args.num_ctx}}
    for label in ("cold (includes load)", "warm"):
        r = httpx.post(h + "/api/chat", json=body, timeout=300).json()
        ns = 1e-9
        print(f"\nPOST /api/chat [{label}] -> {r['message']['content'][:160]!r}")
        print(f"  load {r['load_duration'] * ns * 1e3:.0f} ms | prompt {r['prompt_eval_count']} tok in "
              f"{r['prompt_eval_duration'] * ns * 1e3:.1f} ms | generated {r['eval_count']} tok in "
              f"{r['eval_duration'] * ns * 1e3:.1f} ms = {r['eval_count'] / (r['eval_duration'] * ns):.1f} tok/s"
              f" | total {r['total_duration'] * ns * 1e3:.0f} ms | done_reason={r.get('done_reason')}")

    for m in httpx.get(h + "/api/ps").json()["models"]:
        print(f"\nGET /api/ps -> {m['name']}: size {m['size'] / 2**20:.0f} MiB, size_vram {m['size_vram'] / 2**20:.0f}"
              f" MiB ({100 * m['size_vram'] / m['size']:.0f}% GPU), context_length {m.get('context_length')}, "
              f"expires {m.get('expires_at')}")
    print("\nRunner processes:")
    for line in runner_processes():
        print("  ", line)

    r = openai_chat_stream(h, args.model, messages_for("Write a haiku about memory bandwidth."),
                           max_tokens=args.max_tokens, backend="ollama-/v1")
    print(f"\nPOST /v1/chat/completions (OpenAI-compatible, streamed) -> {r.text!r}")
    print(f"  client-side: TTFT {r.ttft_s * 1e3:.0f} ms, decode {r.decode_tok_s or 0:.1f} tok/s, "
          f"{r.new_tokens} tokens")

    if not args.keep_loaded:
        httpx.post(h + "/api/generate", json={"model": args.model, "keep_alive": 0}, timeout=60)
        print(f"\nunloaded {args.model} (request with keep_alive=0); /api/ps now:",
              [m["name"] for m in httpx.get(h + "/api/ps").json()["models"]])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # model text on a cp1252 console
    main()

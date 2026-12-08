"""Deploy a fine-tune with llama.cpp (Lesson 11.4): two routes, both evaluated on the held-out test set.

Route 1  merged model  -> convert_hf_to_gguf.py (f16) -> llama-quantize (Q8_0, Q4_K_M) -> llama-server -m
Route 2  adapter only  -> convert_lora_to_gguf.py      -> llama-server -m <base GGUF> --lora <adapter GGUF>

The conversion scripts are NOT in the prebuilt llama.cpp release zips (those contain only binaries) and NOT in the
`gguf` pip package (it contains gguf-py, the reader/writer library, but not the converters). You need the llama.cpp
*source tree* at the same build tag as your binaries. A sparse clone is ~45 MB:

  git clone --depth 1 --branch b12952 --filter=blob:none --sparse https://github.com/ggml-org/llama.cpp ~/llm-lab/llama.cpp-src
  cd ~/llm-lab/llama.cpp-src && git sparse-checkout set --no-cone /convert_hf_to_gguf.py /convert_lora_to_gguf.py /gguf-py/ /conversion/ /requirements/

(On Git Bash for Windows prefix the second command with MSYS_NO_PATHCONV=1, or the leading slashes get rewritten.)
The scripts import the bundled ./gguf-py first, so its version always matches the converter.

Run:  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/export_gguf.py
"""
from __future__ import annotations

import argparse
import contextlib
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

from llmlab import DEFAULT_MODEL
from llmlab.measure import save_result
from llmlab.paths import gguf_dir, lab_home, llama_cpp_bin
from sft import load_rows, score


def run(cmd: list) -> None:
    print("$", " ".join(str(c) for c in cmd))
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise SystemExit(f"command failed ({p.returncode}):\n{p.stderr[-3000:]}")


@contextlib.contextmanager
def llama_server(model: Path, lora: Path | None = None, port: int = 8093, ctx: int = 2048):
    exe = llama_cpp_bin("llama-server")
    if exe is None:
        raise SystemExit("llama-server not found: set LLAMA_CPP_DIR or unpack llama.cpp into ~/llm-lab/llama.cpp")
    cmd = [exe, "-m", model, "-ngl", "99", "-c", ctx, "--port", port, "-np", "1", "--no-webui"]
    if lora:
        cmd += ["--lora", lora]
    proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            if proc.poll() is not None:
                raise SystemExit(f"llama-server exited with code {proc.returncode}; run it by hand to see the error")
            with contextlib.suppress(httpx.HTTPError):
                if httpx.get(url + "/health", timeout=1).status_code == 200:
                    break
            time.sleep(0.5)
        else:
            raise SystemExit("llama-server did not become healthy in 60 s")
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def chat_eval(url: str, rows: list[dict]) -> tuple[dict, float]:
    preds, t0 = [], time.perf_counter()
    for r in rows:
        resp = httpx.post(url + "/v1/chat/completions", timeout=60, json={
            "messages": r["messages"][:-1], "temperature": 0, "max_tokens": 40, "seed": 0})
        resp.raise_for_status()
        preds.append(resp.json()["choices"][0]["message"]["content"])
    return score(preds, rows), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="base model id (for the adapter's config)")
    ap.add_argument("--merged", default=str(lab_home() / "finetune" / "lora-merged"))
    ap.add_argument("--adapter", default=str(lab_home() / "finetune" / "lora"))
    ap.add_argument("--base-gguf", default=str(gguf_dir() / "qwen2.5-0.5b-instruct-fp16.gguf"))
    ap.add_argument("--src", default=os.environ.get("LLAMA_CPP_SRC", str(lab_home() / "llama.cpp-src")))
    ap.add_argument("--quants", nargs="+", default=["Q8_0", "Q4_K_M"])
    ap.add_argument("--eval-n", type=int, default=80)
    args = ap.parse_args()

    src, merged, adapter = Path(args.src), Path(args.merged), Path(args.adapter)
    if not (src / "convert_hf_to_gguf.py").exists():
        raise SystemExit(f"{src}/convert_hf_to_gguf.py not found -- clone the llama.cpp source (see this file's docstring)")
    for p, hint in [(merged / "config.json", "run merge_adapter.py"), (adapter / "adapter_config.json", "run sft.py"),
                    (Path(args.base_gguf), "download the base GGUF (Module 9)")]:
        if not p.exists():
            raise SystemExit(f"missing {p} -- {hint}")
    quantize = llama_cpp_bin("llama-quantize")
    if quantize is None:
        raise SystemExit("llama-quantize not found (LLAMA_CPP_DIR / ~/llm-lab/llama.cpp)")
    from huggingface_hub import snapshot_download
    base_dir = snapshot_download(args.model, local_files_only=True)  # config + tokenizer for the LoRA converter

    out = lab_home() / "finetune" / "gguf"
    out.mkdir(parents=True, exist_ok=True)
    f16 = out / "triage-merged-f16.gguf"
    t0 = time.perf_counter()
    run([sys.executable, src / "convert_hf_to_gguf.py", merged, "--outfile", f16, "--outtype", "f16"])
    convert_s = time.perf_counter() - t0
    files = {"merged f16": f16}
    for q in args.quants:
        files[f"merged {q}"] = out / f"triage-merged-{q.lower()}.gguf"
        run([quantize, f16, files[f"merged {q}"], q])
    lora = out / "triage-lora-f16.gguf"
    run([sys.executable, src / "convert_lora_to_gguf.py", adapter, "--base", base_dir, "--outfile", lora,
         "--outtype", "f16"])
    for k, v in {**files, "LoRA adapter": lora}.items():
        print(f"  {k:<16} {v.stat().st_size / 2**20:8.1f} MiB  {v.name}")
    print(f"HF -> GGUF f16 conversion took {convert_s:.1f}s")

    rows = load_rows("test")[: args.eval_n]
    setups = [("base f16 (no fine-tune)", Path(args.base_gguf), None),
              *[(k, v, None) for k, v in files.items()],
              ("base f16 + --lora adapter", Path(args.base_gguf), lora)]
    base_q4 = gguf_dir() / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
    if base_q4.exists():
        setups.append(("base Q4_K_M + --lora adapter", base_q4, lora))
    results = {}
    for name, model, lo in setups:
        with llama_server(model, lo) as url:
            s, secs = chat_eval(url, rows)
        results[name] = {**s, "eval_s": secs}
        print(f"{name:<32} strict_em={s['strict_em']:.3f} json_valid={s['json_valid']:.3f} "
              f"category={s['acc_category']:.3f} urgency={s['acc_urgency']:.3f}  ({secs:.1f}s for {len(rows)})")
    save_result("finetune_gguf", results, {"model": args.model, "runtime": "llama.cpp llama-server",
                                           "binary": str(llama_cpp_bin("llama-server")), "temperature": 0,
                                           "eval_n": len(rows)})


if __name__ == "__main__":
    main()

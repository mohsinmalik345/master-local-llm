"""Lesson 9.5 -- which inference runtimes exist on THIS machine, and which are reachable right now?

Run (no model is loaded, no lock needed):
  ~/llm-lab/venv/Scripts/python modules/09-runtimes/code/ecosystem_probe.py
"""
import importlib.metadata as md
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from llmlab.paths import llama_cpp_bin  # noqa: E402

PY_PACKAGES = {  # distribution name -> runtime
    "transformers": "Hugging Face Transformers", "vllm": "vLLM", "sglang": "SGLang",
    "tensorrt_llm": "TensorRT-LLM", "exllamav2": "ExLlamaV2", "exllamav3": "ExLlamaV3", "mlx-lm": "MLX-LM",
    "mlc-llm": "MLC LLM", "llama_cpp_python": "llama-cpp-python", "text-generation": "TGI client",
}
ENDPOINTS = {  # name -> health/listing URL on the runtime's default port
    "Ollama (:11434)": "http://127.0.0.1:11434/api/version",
    "LM Studio server (:1234)": "http://127.0.0.1:1234/v1/models",
    "vLLM / SGLang-style server (:8000)": "http://127.0.0.1:8000/v1/models",
    "SGLang default (:30000)": "http://127.0.0.1:30000/v1/models",
    "llama-server b12952 default (:9931)": "http://127.0.0.1:9931/health",
}


def version_of(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        text = (out.stdout + out.stderr).strip().splitlines()
        return next((l for l in text if "version" in l.lower()), text[0] if text else "?")[:90]
    except (OSError, subprocess.SubprocessError):
        return "not runnable"


def main():
    print(f"OS: {platform.system()} {platform.release()} | Python {platform.python_version()}\n")
    print("Native binaries")
    exe = llama_cpp_bin("llama-server")
    print(f"  llama.cpp      : {exe or 'not found'}" + (f"  [{version_of([str(exe), '--version'])}]" if exe else ""))
    ollama = shutil.which("ollama")
    print(f"  ollama CLI     : {ollama or 'not found'}" + (f"  [{version_of([ollama, '--version'])}]" if ollama else ""))
    lms = shutil.which("lms") or next((str(p) for p in [Path.home() / ".lmstudio/bin/lms.exe",
                                                        Path.home() / ".lmstudio/bin/lms"] if p.exists()), None)
    print(f"  LM Studio lms  : {lms or 'not found'}")
    for tool in ("docker", "wsl", "nvidia-smi"):
        print(f"  {tool:<14} : {shutil.which(tool) or 'not found'}")

    print("\nPython packages in this interpreter")
    for dist, name in PY_PACKAGES.items():
        try:
            print(f"  {name:<26} {md.version(dist)}")
        except md.PackageNotFoundError:
            print(f"  {name:<26} -")

    print("\nServers listening on their default ports")
    for name, url in ENDPOINTS.items():
        try:
            code = httpx.get(url, timeout=1.5).status_code
            print(f"  {name:<36} HTTP {code}")
        except httpx.HTTPError:
            print(f"  {name:<36} not running")


if __name__ == "__main__":
    main()

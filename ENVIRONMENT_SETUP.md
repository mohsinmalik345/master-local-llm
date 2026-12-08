# Environment setup

This guide prepares a machine for every module. Do it once, then run the hardware diagnostic
([HARDWARE_PROFILING.md](HARDWARE_PROFILING.md)) to learn which track you are on.

## 0. Layout: course folder vs lab folder

| Folder | Contents | Size |
|---|---|---|
| `local-llm-engineering-course/` (this repo) | lessons, code, tests | a few MB |
| `~/llm-lab/` (override with `LLM_LAB_HOME`) | Python venv, llama.cpp binaries, GGUF files, results JSONL | 5–50 GB |
| `~/.cache/huggingface/` (override with `HF_HOME`) | Hugging Face downloads | grows with every model |

Large files live **outside** the course folder on purpose. If the course sits in OneDrive/iCloud/Dropbox, a
multi-GB model inside it would be uploaded, and sync can lock files while a model loads.

Disk budget: ~10 GB for the core labs (0.5B and 1.5B models, a dozen GGUF variants, llama.cpp), more if you
follow the "try a 7B/8B model" extensions (~5–16 GB per model).

## 1. Pick your track

| Track | GPU runtime | What works natively | What needs extra steps |
|---|---|---|---|
| **A. NVIDIA + Linux** | CUDA | everything: Transformers, bitsandbytes, llama.cpp, Ollama, vLLM, SGLang, TensorRT-LLM | — |
| **B. NVIDIA + Windows** | CUDA | Transformers, bitsandbytes, llama.cpp, Ollama, LM Studio | vLLM / SGLang → use track C; `torch.compile` needs Triton (`triton-windows`) |
| **C. Windows + WSL2** | CUDA through the Windows driver | same as Linux | install the GPU driver **on Windows only**; never install a Linux NVIDIA driver inside WSL |
| **D. Apple Silicon** | Metal / MLX | llama.cpp (Metal), Ollama, LM Studio, MLX / mlx-lm, Transformers on `mps` | bitsandbytes, vLLM (CUDA), FlashAttention are unavailable; use GGUF or MLX quantization |
| **E. CPU-only** | none | llama.cpp, Ollama, Transformers (small models, fp32/bf16) | GPU labs: read them, run the CPU alternative given in each lesson |

## 2. NVIDIA driver and CUDA

You need a **driver**, not a full CUDA Toolkit. PyTorch wheels and llama.cpp releases bundle the CUDA runtime
they need. The driver only has to be new enough:

```bash
nvidia-smi        # top-right shows "CUDA Version: X.Y" = newest CUDA runtime this driver supports
```

Rule: the driver's CUDA version must be ≥ the CUDA version of the build you install (e.g. a `cu128` PyTorch wheel
needs a driver showing ≥ 12.8). Install the CUDA Toolkit (nvcc) only if you compile kernels or build llama.cpp
from source.

## 3. Python environment

Python 3.10–3.12 is the safest range for the ML stack (3.11 is used on the reference machine).

### Tracks A, C (Linux / WSL2)
```bash
python3 -m venv ~/llm-lab/venv
source ~/llm-lab/venv/bin/activate
pip install --upgrade pip
# PyTorch with CUDA 12.8 -- check https://pytorch.org/get-started/locally/ for the current command
pip install torch --index-url https://download.pytorch.org/whl/cu128
cd local-llm-engineering-course
pip install -r requirements.txt
pip install -e .          # the shared `llmlab` helper package
```

### Track B (Windows, PowerShell)
```powershell
py -3.11 -m venv $HOME\llm-lab\venv
& $HOME\llm-lab\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
cd local-llm-engineering-course
pip install -r requirements.txt
pip install -e .
```
If `Activate.ps1` is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

> **Reference machine note.** There, the venv was created with `--system-site-packages` to reuse an already
> installed `torch 2.8.0+cu128` instead of downloading 2.5 GB again. That is fine as long as you remember that
> packages you install inside the venv shadow the system ones.

### Track D (Apple Silicon)
```bash
python3 -m venv ~/llm-lab/venv && source ~/llm-lab/venv/bin/activate
pip install torch                       # macOS wheels include MPS support
pip install -r requirements.txt         # bitsandbytes is skipped automatically on macOS
pip install -e .
pip install mlx mlx-lm                  # Apple's array framework + LLM tooling
```

### Track E (CPU-only)
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt && pip install -e .
```

### Verify
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python tools/hardware_diagnostic.py
python -m pytest tests -q
```
`torch.cuda.is_available()` printing `False` on an NVIDIA machine almost always means a CPU wheel was installed:
`pip uninstall torch` and reinstall with the `--index-url` for your CUDA version.

## 4. llama.cpp

**Prebuilt (recommended).** Download from <https://github.com/ggml-org/llama.cpp/releases>:

| Platform | Asset |
|---|---|
| Windows + NVIDIA | `llama-<build>-bin-win-cuda-12.4-x64.zip` **and** `cudart-llama-bin-win-cuda-12.4-x64.zip` (the CUDA runtime DLLs), unzipped into the same folder. A `cuda-13.x` build also exists; it needs a driver reporting CUDA ≥ 13.x. |
| Windows, any GPU | `...-win-vulkan-x64.zip` (slower than CUDA on NVIDIA, but vendor-neutral) |
| Linux + NVIDIA | `...-bin-ubuntu-cuda-12.8-x64.tar.gz` (or build from source) |
| macOS (Apple Silicon) | `...-bin-macos-arm64.tar.gz` (Metal enabled) or `brew install llama.cpp` |
| CPU | `...-win-cpu-x64.zip` / `...-ubuntu-x64.tar.gz` |

Unpack to `~/llm-lab/llama.cpp/` (course scripts look there, then `$LLAMA_CPP_DIR`, then `PATH`) and check:
```bash
~/llm-lab/llama.cpp/llama-cli --version
```
The reference machine uses build **b12952** (`win-cuda-12.4-x64`).

**From source** (needed for `convert_hf_to_gguf.py`, which converts Hugging Face checkpoints to GGUF):
```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_CUDA=ON        # -DGGML_METAL=ON is default on macOS; omit for CPU
cmake --build build --config Release -j
pip install -r requirements.txt      # for the Python conversion scripts
```

## 5. Ollama

Install from <https://ollama.com/download>. Then:
```bash
ollama pull qwen2.5:0.5b       # ~400 MB, used throughout the course
ollama run qwen2.5:0.5b "Hello"
```
The server listens on `http://localhost:11434`. On Windows it runs as a tray app; on Linux as a systemd service.

## 6. The lab model and data

The default model is `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0, no login needed). Download it and its GGUF files:
```bash
python - <<'EOF'
from huggingface_hub import snapshot_download, hf_hub_download
from llmlab.paths import gguf_dir
snapshot_download("Qwen/Qwen2.5-0.5B-Instruct")
for q in ["fp16", "q8_0", "q4_k_m"]:
    hf_hub_download("Qwen/Qwen2.5-0.5B-Instruct-GGUF", f"qwen2.5-0.5b-instruct-{q}.gguf", local_dir=gguf_dir())
EOF
```
Gated models (Llama, Gemma) need `hf auth login` and accepting the licence on the model page. Every lab uses
ungated models by default.

## 7. Optional components (install when a lesson asks)

| Component | Used in | Install | Notes |
|---|---|---|---|
| vLLM | M09, M14, M15, P5 | `pip install vllm` (Linux/WSL2, NVIDIA) | own venv recommended: it pins its own torch |
| trl | M11 | `pip install trl` | SFT trainer |
| lm-eval | M12 | `pip install lm-eval` | EleutherAI evaluation harness |
| GPTQModel / llm-compressor | M05 | see lesson 5.3 | GPTQ / AWQ-style quantization |
| optimum-quanto, hqq | M05, M07 | `pip install optimum-quanto hqq` | quantized KV cache backends |
| Nsight Systems / Compute | M13 | NVIDIA developer site | profilers; Nsight Compute counters may need admin rights |
| Docker + NVIDIA Container Toolkit | M15, P7 | Docker docs | WSL2 backend on Windows |
| MLX / mlx-lm | Apple track | `pip install mlx mlx-lm` | Apple Silicon only |

## 8. Environment variables used by the course

| Variable | Default | Meaning |
|---|---|---|
| `LLM_LAB_HOME` | `~/llm-lab` | venv, binaries, GGUF files, results |
| `LLAMA_CPP_DIR` | — | folder containing `llama-server` etc. if not in `~/llm-lab/llama.cpp` |
| `HF_HOME` | `~/.cache/huggingface` | Hugging Face cache location |
| `HF_HUB_OFFLINE` | `0` | `1` = never contact the Hub (reproducible offline runs) |
| `PYTORCH_CUDA_ALLOC_CONF` | — | allocator tuning, e.g. `expandable_segments:True` (Module 3) |

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `torch.cuda.is_available()` is False | CPU wheel or driver too old | reinstall torch with the CUDA index URL; update the driver |
| `CUDA error: no kernel image is available` | wheel not built for your GPU's compute capability (very old or very new GPU) | install a newer torch / llama.cpp build |
| llama.cpp: `ggml_cuda_init: failed` / missing `cudart64_12.dll` | CUDA runtime zip not unpacked next to the exe | unzip the `cudart-...zip` into the same folder |
| Windows: model "fits" but runs 10× slower | WDDM spilled VRAM into shared system memory | lower context/batch, quantize further, or disable "CUDA Sysmem Fallback" in NVIDIA Control Panel (Module 3) |
| `bitsandbytes` import error | platform/CUDA mismatch | `pip install -U bitsandbytes`; check `python -m bitsandbytes` |
| Out of memory on load | model larger than VRAM | Module 6: estimate first; quantize or offload |

"""Hardware and software detection.

`collect()` returns a plain dict; every experiment in the course stores it next to its results so that a
number like "41 tok/s" can always be traced back to the GPU, driver, and library versions that produced it.
Every probe is wrapped so a missing tool (no nvidia-smi, no torch, no psutil) degrades to None instead of crashing.
"""
from __future__ import annotations

import importlib.metadata as md
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Compute capability -> architecture. Source: NVIDIA CUDA GPUs list (developer.nvidia.com/cuda-gpus).
ARCH_BY_CC = {
    (6, 0): "Pascal", (6, 1): "Pascal", (7, 0): "Volta", (7, 2): "Volta (Xavier)", (7, 5): "Turing",
    (8, 0): "Ampere (A100)", (8, 6): "Ampere", (8, 7): "Ampere (Orin)", (8, 9): "Ada Lovelace",
    (9, 0): "Hopper", (10, 0): "Blackwell (datacenter)", (10, 3): "Blackwell Ultra (datacenter)",
    (11, 0): "Blackwell (Thor)", (12, 0): "Blackwell (consumer/workstation)", (12, 1): "Blackwell (GB10)",
}

PACKAGES = ["torch", "transformers", "accelerate", "bitsandbytes", "peft", "datasets", "safetensors",
            "huggingface_hub", "tokenizers", "gguf", "llama_cpp_python", "vllm", "mlx", "mlx-lm",
            "optimum-quanto", "hqq", "gptqmodel", "llmcompressor", "flash-attn", "ollama", "fastapi"]


def _run(cmd: list[str], timeout: float = 10) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_name() -> str:
    system = platform.system()
    if system == "Windows":
        name = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"])
    elif system == "Darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    else:
        try:
            text = Path("/proc/cpuinfo").read_text()
            m = re.search(r"model name\s*:\s*(.+)", text)
            name = m.group(1) if m else None
        except OSError:
            name = None
    return (name or platform.processor() or "unknown").strip()


def memory_info() -> dict:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"ram_total_gb": vm.total / 2**30, "ram_available_gb": vm.available / 2**30,
                "cpu_physical_cores": psutil.cpu_count(logical=False), "cpu_logical_cores": psutil.cpu_count()}
    except ImportError:
        return {"ram_total_gb": None, "ram_available_gb": None,
                "cpu_physical_cores": None, "cpu_logical_cores": os.cpu_count()}


def nvidia_smi() -> list[dict]:
    """Driver-level view of NVIDIA GPUs. Works even when PyTorch is CPU-only."""
    if not shutil.which("nvidia-smi"):
        return []
    q = _run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.used,memory.free,"
              "pcie.link.gen.max,pcie.link.width.max,power.limit", "--format=csv,noheader,nounits"])
    header = _run(["nvidia-smi"]) or ""
    m = re.search(r"CUDA Version:\s*([\d.]+)", header)
    gpus = []
    for line in (q or "").splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 9:
            continue

        def num(s):
            try:
                return float(s)
            except ValueError:
                return None
        gpus.append({"index": int(f[0]), "name": f[1], "driver_version": f[2],
                     "driver_max_cuda": m.group(1) if m else None,
                     "vram_total_gb": num(f[3]) / 1024 if num(f[3]) else None,
                     "vram_used_gb": num(f[4]) / 1024 if num(f[4]) else None,
                     "vram_free_gb": num(f[5]) / 1024 if num(f[5]) else None,
                     "pcie_gen_max": f[6], "pcie_width_max": f[7], "power_limit_w": num(f[8])})
    return gpus


def torch_info() -> dict:
    try:
        import torch
    except ImportError:
        return {"torch": None}
    info = {"torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
            "torch_hip_build": getattr(torch.version, "hip", None),
            "cuda_available": torch.cuda.is_available(),
            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
            "devices": []}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            cc = (p.major, p.minor)
            info["devices"].append({
                "index": i, "name": p.name, "compute_capability": f"{p.major}.{p.minor}",
                "architecture": ARCH_BY_CC.get(cc, "unknown"), "sm_count": p.multi_processor_count,
                "vram_total_gb": total / 2**30, "vram_free_gb": free / 2**30,
                # Capability flags follow from the compute capability (CUDA programming guide / PyTorch docs).
                "bf16": cc >= (8, 0), "fp8_tensor_cores": cc >= (8, 9), "int8_tensor_cores": cc >= (7, 5),
                "flash_attn2_capable": cc >= (8, 0),
            })
    return info


def apple_info() -> dict | None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    return {"chip": cpu_name(), "unified_memory_gb": memory_info()["ram_total_gb"],
            "note": "GPU and CPU share this memory; macOS reserves part of it, so plan for roughly 65-75% "
                    "usable by the GPU by default (tunable via the iogpu.wired_limit_mb sysctl)."}


def package_versions() -> dict:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    return out


def collect() -> dict:
    """Everything an experiment log needs to be reproducible."""
    try:
        from .paths import lab_home
        disk = shutil.disk_usage(lab_home() if lab_home().exists() else Path.cwd())
        disk_free = disk.free / 2**30
    except OSError:
        disk_free = None
    return {
        "os": platform.platform(), "is_wsl": "microsoft" in platform.release().lower(),
        "python": sys.version.split()[0], "cpu": cpu_name(), **memory_info(),
        "disk_free_gb": disk_free, "nvidia_smi": nvidia_smi(), **torch_info(),
        "apple": apple_info(), "packages": package_versions(),
    }


def measure_bandwidth_gbs(size_mb: int = 512, iters: int = 20) -> float | None:
    """Device-to-device copy bandwidth (reads + writes). Typically reaches 70-90% of the datasheet peak."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    n = size_mb * 2**20 // 4
    a = torch.empty(n, dtype=torch.float32, device="cuda")
    b = torch.empty_like(a)
    b.copy_(a)  # warm-up
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        b.copy_(a)
    end.record()
    torch.cuda.synchronize()
    seconds = start.elapsed_time(end) / 1000
    del a, b
    torch.cuda.empty_cache()
    return 2 * n * 4 * iters / seconds / 1e9  # every copy reads n*4 bytes and writes n*4 bytes

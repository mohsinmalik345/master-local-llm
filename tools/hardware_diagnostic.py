"""Hardware diagnostic for the Local LLM Engineering Course.

Usage:
    python tools/hardware_diagnostic.py            # human-readable report + recommended learning track
    python tools/hardware_diagnostic.py --bench    # also measure GPU memory bandwidth (~2 s)
    python tools/hardware_diagnostic.py --json out.json

Works without a GPU and without PyTorch (it reports what it cannot detect instead of failing).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow running without `pip install -e .`
from llmlab import hardware  # noqa: E402


def recommend_track(info: dict) -> str:
    if info.get("apple"):
        return "Apple Silicon track (Metal via llama.cpp/Ollama, MLX). Budget ~70% of unified memory for models."
    if info.get("cuda_available") or info.get("nvidia_smi"):
        if info.get("is_wsl"):
            return "NVIDIA + WSL2 track (Linux tooling incl. vLLM, GPU via the Windows driver)."
        if sys.platform == "win32":
            return ("NVIDIA on Windows track (Transformers, bitsandbytes, llama.cpp, Ollama natively; "
                    "vLLM/SGLang via WSL2).")
        return "NVIDIA on Linux track (every runtime in the course is available)."
    if info.get("torch_hip_build"):
        return "AMD ROCm: follow the Linux track; use ROCm builds of PyTorch/llama.cpp/vLLM."
    return "CPU-only track (llama.cpp/Ollama GGUF models, small Transformers models in fp32/bf16)."


def fmt(v, unit=""):
    if v is None:
        return "not detected"
    return f"{v:.2f}{unit}" if isinstance(v, float) else f"{v}{unit}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", action="store_true", help="measure device-to-device memory bandwidth")
    ap.add_argument("--json", metavar="PATH", help="also write the raw report as JSON")
    args = ap.parse_args()

    info = hardware.collect()
    if args.bench:
        info["measured_bandwidth_gbs"] = hardware.measure_bandwidth_gbs()

    print("=" * 70, "\nSYSTEM")
    print(f"  OS              : {info['os']}{'  (WSL2)' if info['is_wsl'] else ''}")
    print(f"  Python          : {info['python']}")
    print(f"  CPU             : {info['cpu']}")
    print(f"  Cores (phys/log): {fmt(info['cpu_physical_cores'])} / {fmt(info['cpu_logical_cores'])}")
    print(f"  RAM total/avail : {fmt(info['ram_total_gb'], ' GiB')} / {fmt(info['ram_available_gb'], ' GiB')}")
    print(f"  Disk free (lab) : {fmt(info['disk_free_gb'], ' GiB')}")

    print("\nNVIDIA DRIVER (nvidia-smi)")
    if not info["nvidia_smi"]:
        print("  nvidia-smi not found (no NVIDIA GPU, driver not installed, or not on PATH)")
    for g in info["nvidia_smi"]:
        print(f"  GPU {g['index']}: {g['name']}")
        print(f"    driver {g['driver_version']}, max CUDA supported by driver {g['driver_max_cuda']}")
        print(f"    VRAM total/used/free: {fmt(g['vram_total_gb'], ' GiB')} / {fmt(g['vram_used_gb'], ' GiB')}"
              f" / {fmt(g['vram_free_gb'], ' GiB')}")
        print(f"    PCIe max: gen {g['pcie_gen_max']} x{g['pcie_width_max']}, power limit {fmt(g['power_limit_w'], ' W')}")

    print("\nPYTORCH")
    if info.get("torch") is None:
        print("  PyTorch not installed")
    else:
        print(f"  torch {info['torch']}  (CUDA build {info['torch_cuda_build']}, cuDNN {info['cudnn']})")
        print(f"  CUDA available: {info['cuda_available']}   MPS (Apple) available: {info['mps_available']}")
        if info["nvidia_smi"] and not info["cuda_available"]:
            print("  WARNING: an NVIDIA GPU exists but torch cannot use it -> you installed a CPU-only wheel. "
                  "See ENVIRONMENT_SETUP.md.")
        for d in info["devices"]:
            print(f"  cuda:{d['index']} {d['name']}  CC {d['compute_capability']} ({d['architecture']}), "
                  f"{d['sm_count']} SMs")
            print(f"    VRAM {d['vram_total_gb']:.2f} GiB total, {d['vram_free_gb']:.2f} GiB free right now")
            print(f"    BF16: {d['bf16']}  FP8 tensor cores: {d['fp8_tensor_cores']}  "
                  f"INT8 tensor cores: {d['int8_tensor_cores']}  FlashAttention-2 capable: {d['flash_attn2_capable']}")
    if info.get("apple"):
        a = info["apple"]
        print(f"\nAPPLE SILICON\n  {a['chip']}, unified memory {a['unified_memory_gb']:.1f} GiB\n  {a['note']}")
    if "measured_bandwidth_gbs" in info:
        print(f"\nMEASURED GPU COPY BANDWIDTH: {fmt(info['measured_bandwidth_gbs'], ' GB/s')}")

    print("\nRELEVANT PACKAGES")
    for k, v in info["packages"].items():
        print(f"  {k:18s} {v}")
    print("\nRECOMMENDED TRACK\n  " + recommend_track(info))
    print("=" * 70)

    if args.json:
        Path(args.json).write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()

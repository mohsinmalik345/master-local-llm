"""Lesson 6.2: where the weight bytes really go. Reads tensor headers only (no model load, no GPU).

For each GGUF file: bytes per quantization type, the effective bits per weight of the whole file, and llmlab's
prediction. For a Hugging Face model: the safetensors header (dtype and shape of every tensor).

    python modules/06-vram-calculation/code/weight_breakdown.py
    python modules/06-vram-calculation/code/weight_breakdown.py --gguf path/to/model.gguf --format q4_k_m
"""
import argparse
import json
import struct
from collections import defaultdict
from pathlib import Path

from llmlab import vram
from llmlab.paths import gguf_dir


def gguf_breakdown(path: Path) -> tuple[dict, int, int]:
    try:
        from gguf import GGUFReader
    except ImportError:
        raise SystemExit("pip install gguf  (the reader that ships with llama.cpp)")
    r = GGUFReader(str(path))
    by_type: dict = defaultdict(lambda: [0, 0, 0])  # n_tensors, n_params, n_bytes
    for t in r.tensors:
        row = by_type[t.tensor_type.name]
        row[0] += 1
        row[1] += int(t.n_elements)
        row[2] += int(t.n_bytes)
    params = sum(v[1] for v in by_type.values())
    nbytes = sum(v[2] for v in by_type.values())
    return dict(by_type), params, nbytes


def safetensors_breakdown(path: Path) -> dict:
    """Parse the JSON header of a .safetensors file: 8-byte little-endian length + JSON."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    size = {"BF16": 2, "F16": 2, "F32": 4, "I8": 1, "U8": 1, "F8_E4M3": 1}
    out: dict = defaultdict(lambda: [0, 0, 0])
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        numel = 1
        for d in meta["shape"]:
            numel *= d
        kind = "embedding" if "embed" in name else "norm/bias" if len(meta["shape"]) == 1 else "linear"
        row = out[f"{meta['dtype']} {kind}"]
        row[0] += 1
        row[1] += numel
        row[2] += numel * size.get(meta["dtype"], 0)
    return dict(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gguf", nargs="+", help="GGUF files (default: the lab's Qwen2.5-0.5B fp16/q8_0/q4_k_m)")
    p.add_argument("--format", help="llmlab weight format to compare with (default: guessed from the file name)")
    p.add_argument("--hf", default="Qwen/Qwen2.5-0.5B-Instruct", help="HF repo whose cached safetensors to inspect")
    a = p.parse_args()
    files = [Path(f) for f in a.gguf] if a.gguf else \
        [gguf_dir() / f"qwen2.5-0.5b-instruct-{q}.gguf" for q in ("fp16", "q8_0", "q4_k_m")]
    spec = vram.EXAMPLES["Qwen2.5-0.5B"]
    for f in files:
        if not f.exists():
            print(f"missing {f} (see ENVIRONMENT_SETUP for downloads)")
            continue
        by_type, params, nbytes = gguf_breakdown(f)
        fmt = a.format or next((k for k in ("q4_k_m", "q8_0", "fp16") if k in f.name), "fp16")
        print(f"== {f.name}: file {f.stat().st_size / 2**20:.1f} MiB, tensors {nbytes / 2**20:.1f} MiB, "
              f"{params / 1e6:.1f}M params -> {8 * nbytes / params:.3f} effective bits/weight")
        for t, (n, pa, by) in sorted(by_type.items(), key=lambda kv: -kv[1][2]):
            print(f"   {t:6s} {n:4d} tensors {pa / 1e6:8.1f}M params {by / 2**20:8.1f} MiB  ({8 * by / pa:.3f} bpw)")
        if fmt in vram.WEIGHT_FORMATS and "qwen2.5-0.5b" in f.name:
            pred = vram.weight_bytes(spec, fmt)
            print(f"   llmlab weight_bytes(Qwen2.5-0.5B, {fmt!r}) = {pred / 2**20:.1f} MiB "
                  f"({100 * (pred - nbytes) / nbytes:+.1f}% vs the real tensors)")
    try:
        from huggingface_hub import hf_hub_download
        st = Path(hf_hub_download(a.hf, "model.safetensors"))
        print(f"\n== {a.hf} model.safetensors header")
        tot = 0
        for k, (n, pa, by) in sorted(safetensors_breakdown(st).items(), key=lambda kv: -kv[1][2]):
            tot += by
            print(f"   {k:20s} {n:4d} tensors {pa / 1e6:8.1f}M params {by / 2**20:8.1f} MiB")
        print(f"   total {tot / 2**20:.1f} MiB")
    except Exception as e:  # sharded repos use model-0000x-of-0000y.safetensors; offline mode
        print(f"(skipping safetensors header: {e})")


if __name__ == "__main__":
    main()

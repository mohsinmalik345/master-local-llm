"""Lesson 10.1 -- look inside a Hugging Face snapshot and a GGUF file WITHOUT loading the model.

  * config.json / generation_config.json / tokenizer_config.json (chat template) of a cached HF repo
  * the safetensors header: an 8-byte little-endian length, then JSON {name: {dtype, shape, data_offsets}}
  * a GGUF file: metadata key/values and the quantization type + byte size of every tensor

Run (reads headers only; no lock needed):
  ~/llm-lab/venv/Scripts/python modules/10-loading-models/code/inspect_model_files.py
  ~/llm-lab/venv/Scripts/python modules/10-loading-models/code/inspect_model_files.py --gguf path/to/model.gguf
"""
import argparse
import json
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from llmlab import DEFAULT_MODEL  # noqa: E402
from llmlab.paths import gguf_dir  # noqa: E402

DTYPE_BYTES = {"F64": 8, "F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "I64": 8, "I32": 4,
               "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


def read_safetensors_header(path: Path) -> dict:
    """The whole safetensors format in two reads: no pickle, no code, just a JSON index + raw bytes."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def snapshot_dir(repo_id: str, revision: str | None) -> Path:
    from huggingface_hub import snapshot_download
    # local_files_only: never touches the network; fails clearly if the repo is not cached
    return Path(snapshot_download(repo_id, revision=revision, local_files_only=True))


def describe_hf(repo_id: str, revision: str | None):
    snap = snapshot_dir(repo_id, revision)
    print(f"HF snapshot: {snap}")
    for f in sorted(snap.iterdir()):
        print(f"  {f.name:<28} {f.stat().st_size / 2**20:>9.2f} MiB")
    cfg = json.loads((snap / "config.json").read_text())
    print("\nconfig.json:", {k: cfg.get(k) for k in ("architectures", "model_type", "hidden_size",
                                                     "num_hidden_layers", "num_attention_heads",
                                                     "num_key_value_heads", "vocab_size", "tie_word_embeddings",
                                                     "max_position_embeddings", "torch_dtype", "dtype")})
    gen = snap / "generation_config.json"
    if gen.exists():
        print("generation_config.json:", json.loads(gen.read_text()))
    tcfg = json.loads((snap / "tokenizer_config.json").read_text())
    tmpl = tcfg.get("chat_template") or ((snap / "chat_template.jinja").read_text()
                                         if (snap / "chat_template.jinja").exists() else None)
    print(f"chat template: {len(tmpl or '')} characters of Jinja; eos_token={tcfg.get('eos_token')!r}, "
          f"pad_token={tcfg.get('pad_token')!r}")

    shards = sorted(snap.glob("*.safetensors"))
    index = snap / "model.safetensors.index.json"
    if index.exists():
        print(f"sharded: {index.name} maps {len(json.loads(index.read_text())['weight_map'])} tensors "
              f"to {len(shards)} files")
    total, by_dtype, n = 0, Counter(), 0
    for s in shards:
        for name, t in read_safetensors_header(s).items():
            numel = 1
            for d in t["shape"]:
                numel *= d
            total += numel
            by_dtype[t["dtype"]] += numel
            n += 1
    print(f"safetensors: {n} tensors, {total:,} parameters, dtypes {dict(by_dtype)}, "
          f"{sum(by_dtype[d] * DTYPE_BYTES[d] for d in by_dtype) / 2**20:.1f} MiB of tensor data")
    first = read_safetensors_header(shards[0])
    for name in list(first)[:4]:
        print(f"  {name}: {first[name]['dtype']} {first[name]['shape']} bytes {first[name]['data_offsets']}")


def describe_gguf(path: Path):
    try:
        from gguf import GGUFReader
    except ImportError:
        sys.exit("pip install gguf  (the reader that ships with llama.cpp)")
    r = GGUFReader(str(path))
    print(f"\nGGUF: {path.name} ({path.stat().st_size / 2**20:.1f} MiB)")
    skip = ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges", "tokenizer.chat_template")
    for key, field in r.fields.items():
        if key.startswith("GGUF.") or key in skip:
            continue
        val = field.contents()
        print(f"  {key:<42} {str(val)[:70]}")
    print(f"  {'tokenizer.chat_template':<42} ({len(r.fields['tokenizer.chat_template'].contents())} chars)"
          if "tokenizer.chat_template" in r.fields else "  (no chat template in metadata)")
    groups = defaultdict(lambda: [0, 0, Counter()])  # group -> [params, bytes, types]
    for t in r.tensors:
        g = "blk.*" if t.name.startswith("blk.") else t.name
        groups[g][0] += int(t.n_elements)
        groups[g][1] += int(t.n_bytes)
        groups[g][2][t.tensor_type.name] += 1
    print(f"\n  {'tensor group':<20}{'params':>14}{'MiB':>9}{'bits/weight':>12}  types")
    tp = tb = 0
    for g, (p, b, types) in groups.items():
        tp, tb = tp + p, tb + b
        print(f"  {g:<20}{p:>14,}{b / 2**20:>9.1f}{8 * b / p:>12.2f}  {dict(types)}")
    print(f"  {'TOTAL':<20}{tp:>14,}{tb / 2**20:>9.1f}{8 * tb / tp:>12.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--gguf", default=str(gguf_dir() / "qwen2.5-0.5b-instruct-q4_k_m.gguf"))
    args = ap.parse_args()
    try:
        describe_hf(args.model, args.revision)
    except Exception as e:  # noqa: BLE001 - report and continue to the GGUF part
        print(f"HF part skipped: {e}")
    if Path(args.gguf).exists():
        describe_gguf(Path(args.gguf))
    else:
        print(f"GGUF not found: {args.gguf}")


if __name__ == "__main__":
    main()

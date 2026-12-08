"""Lesson 5.5 -- open GGUF files with the `gguf` package and look at what is actually stored.

For every file: tensor-type histogram, which tensor roles got which type (the "_M" mix), effective bits per
weight, and a comparison with llmlab.vram.WEIGHT_FORMATS. Then, for one file: decode a Q4_K / Q6_K / Q8_0 block
by hand (quantlib) and check it against gguf.quants.dequantize, and measure the real reconstruction error of
several tensors against the F16 file.

Run (from the course root):
  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/05-quantization/code/gguf_inspect.py
"""
import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantlib as ql  # noqa: E402
from llmlab.paths import gguf_dir  # noqa: E402

try:
    import gguf
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType as T
except ImportError:
    sys.exit("pip install gguf")

ROLES = ["token_embd", "output", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
TRUE_PARAMS = 494_032_768   # Qwen2.5-0.5B (tied embeddings counted once)


def role(name):
    m = re.match(r"(?:blk\.\d+\.)?([a-z_]+)\.weight$", name)
    return m.group(1) if m else None


def summarize(path: Path):
    r = gguf.GGUFReader(path)
    size = path.stat().st_size
    tensor_bytes = sum(int(t.n_bytes) for t in r.tensors)
    n = sum(int(t.n_elements) for t in r.tensors)
    by_type = defaultdict(lambda: [0, 0, 0])
    roles = defaultdict(Counter)
    for t in r.tensors:
        bt = by_type[t.tensor_type.name]
        bt[0] += 1
        bt[1] += int(t.n_elements)
        bt[2] += int(t.n_bytes)
        if role(t.name) in ROLES:
            roles[role(t.name)][t.tensor_type.name] += 1
    ftype = r.fields.get("general.file_type")
    print(f"\n=== {path.name}  ({size / 2**20:.1f} MiB on disk, {len(r.tensors)} tensors,"
          f" general.file_type={int(ftype.parts[ftype.data[0]][0]) if ftype else '?'}) ===")
    print(f"  {'type':6s} {'tensors':>7s} {'params (M)':>10s} {'MiB':>8s} {'bits/w':>7s}   block layout")
    for k, (c, p, b) in sorted(by_type.items(), key=lambda kv: -kv[1][2]):
        bs, ts = GGML_QUANT_SIZES[T[k]]
        print(f"  {k:6s} {c:7d} {p / 1e6:10.2f} {b / 2**20:8.2f} {8 * b / p:7.3f}   {ts} bytes / {bs} weights")
    print("  role mix: " + "; ".join(f"{k}: " + ",".join(f"{t}x{c}" for t, c in roles[k].items()) for k in ROLES
                                     if k in roles))
    linear = [t for t in r.tensors if role(t.name) in ROLES[2:]]
    lin_bits = 8 * sum(int(t.n_bytes) for t in linear) / sum(int(t.n_elements) for t in linear)
    print(f"  stored elements {n / 1e6:.1f} M (true model params {TRUE_PARAMS / 1e6:.1f} M)")
    print(f"  bits/weight: whole file / stored elements = {8 * size / n:.3f};  tensor data / stored elements ="
          f" {8 * tensor_bytes / n:.3f};  file / true params = {8 * size / TRUE_PARAMS:.3f};"
          f"  linear layers only = {lin_bits:.3f}")
    return {"file": path.name, "size": size, "tensor_bytes": tensor_bytes, "elements": n, "linear_bits": lin_bits,
            "bits_file_true": 8 * size / TRUE_PARAMS, "by_type": dict(by_type), "reader": r}


def compare_llmlab(rows):
    from llmlab import vram
    spec = vram.EXAMPLES["Qwen2.5-0.5B"]
    print("\n=== llmlab.vram.WEIGHT_FORMATS vs real files ===")
    print(f"  {'file':38s} {'format':8s} {'table bpw':>9s} {'real linear bpw':>15s} {'estimate MiB':>12s}"
          f" {'real MiB':>9s} {'error':>7s}")
    for r in rows:
        m = re.search(r"-(q\d_k_[sml]|q\d_k|q\d_\d|f16|bf16|iq\w+?)(?:-imat)?\.gguf$", r["file"])
        fmt = {"f16": "fp16"}.get(m.group(1), m.group(1)) if m else None
        if fmt not in vram.WEIGHT_FORMATS:
            continue
        est = vram.weight_bytes(spec, fmt)
        print(f"  {r['file']:38s} {fmt:8s} {vram.WEIGHT_FORMATS[fmt].bits_per_weight:9.3f} {r['linear_bits']:15.3f}"
              f" {est / 2**20:12.1f} {r['tensor_bytes'] / 2**20:9.1f} {100 * (est / r['tensor_bytes'] - 1):+6.0f}%")


def tensor(reader, name):
    for t in reader.tensors:
        if t.name == name:
            return t
    raise KeyError(name)


def decode_checks(rows):
    print("\n=== Byte-level decoding: quantlib (hand-written) vs gguf.quants.dequantize ===")
    done = set()
    for r in rows:
        for t in r["reader"].tensors:
            ty = t.tensor_type
            if ty in (T.Q4_K, T.Q8_0, T.Q4_0) and ty not in done:
                raw = np.asarray(t.data[:4])                 # first 4 rows
                ref = gq_deq(raw, ty)
                mine = {T.Q4_K: ql.q4_k_decode, T.Q8_0: ql.q8_0_decode, T.Q4_0: ql.q4_0_decode}[ty](raw)
                print(f"  {ty.name:5s} {r['file']}:{t.name}  max |mine - gguf| = {np.abs(mine - ref).max():.3e}")
                done.add(ty)
                if ty == T.Q4_K:
                    explain_q4k_block(raw.reshape(-1)[:144], t.name)


def gq_deq(raw, ty):
    from gguf.quants import dequantize
    return dequantize(raw, ty).reshape(-1)


def explain_q4k_block(b, name):
    d = b[0:2].copy().view(np.float16)[0]
    dmin = b[2:4].copy().view(np.float16)[0]
    sc = b[4:16][None, :]
    pairs = [ql.q4_k_scale_min(sc, j) for j in range(8)]
    print(f"\n  First Q4_K super-block of {name} (144 bytes):")
    print(f"    bytes  0-1   d    (fp16) = {float(d):.6g}")
    print(f"    bytes  2-3   dmin (fp16) = {float(dmin):.6g}")
    print(f"    bytes  4-15  12 bytes = 8 x 6-bit scales + 8 x 6-bit mins: {b[4:16].tolist()}")
    print(f"                 scales = {[int(p[0][0]) for p in pairs]}   mins = {[int(p[1][0]) for p in pairs]}")
    print(f"                 sub-block 0 step = d*sc0 = {float(d) * int(pairs[0][0][0]):.6g},"
          f" offset = dmin*m0 = {float(dmin) * int(pairs[0][1][0]):.6g}")
    print(f"    bytes 16-143 128 bytes of 4-bit codes; first 8 bytes = {b[16:24].tolist()}"
          f" -> low nibbles {[int(x) & 15 for x in b[16:24]]} (weights 0-7)")


def real_error(rows, ref_name):
    ref = next((r for r in rows if r["file"] == ref_name), None)
    if ref is None:
        print(f"\n(skip error table: {ref_name} not found)")
        return []
    names = ["token_embd.weight", "blk.12.attn_q.weight", "blk.12.attn_v.weight", "blk.12.ffn_down.weight",
             "output.weight"]
    print(f"\n=== Reconstruction error vs {ref_name}: ||W - W_hat|| / ||W|| (type in brackets) ===")
    print(f"  {'file':38s}" + "".join(f"{n.replace('.weight', ''):>24s}" for n in names))
    out = []
    refs = {n: np.asarray(tensor(ref["reader"], n).data, dtype=np.float32) for n in names}
    for r in rows:
        if r is ref:
            continue
        cells, rec = [], {"file": r["file"]}
        for n in names:
            t = tensor(r["reader"], n)
            w_hat = gq_deq(np.asarray(t.data), t.tensor_type).reshape(refs[n].shape)
            e = float(np.linalg.norm(refs[n] - w_hat) / np.linalg.norm(refs[n]))
            rec[n] = (t.tensor_type.name, e)
            cells.append(f"{e:.4f} [{t.tensor_type.name}]")
        out.append(rec)
        print(f"  {r['file']:38s}" + "".join(f"{c:>24s}" for c in cells))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="GGUF files (default: every qwen2.5-0.5b*.gguf in ~/llm-lab/models/gguf)")
    ap.add_argument("--reference", default="qwen2.5-0.5b-instruct-fp16.gguf")
    ap.add_argument("--no-error-table", action="store_true")
    args = ap.parse_args()
    files = [Path(f) for f in args.files] or sorted(gguf_dir().glob("qwen2.5-0.5b*.gguf"))
    if not files:
        sys.exit(f"no GGUF files found in {gguf_dir()} (see lesson 5.7 / Project 2 to create them)")
    rows = [summarize(f) for f in files]
    compare_llmlab(rows)
    decode_checks(rows)
    if not args.no_error_table:
        real_error(rows, args.reference)


if __name__ == "__main__":
    main()

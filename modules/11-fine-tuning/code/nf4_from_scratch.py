"""NF4 + double quantization from scratch (Lesson 11.3), checked against bitsandbytes.

  1. Builds the 16-value NormalFloat-4 codebook from normal-distribution quantiles (QLoRA paper recipe) and compares
     it with bitsandbytes' table.
  2. Quantizes a real Qwen2.5-0.5B weight matrix (read straight from the safetensors file -- no model is built) in
     blocks of 64 with an absmax scale per block, then double-quantizes the scales (8-bit, blocks of 256).
  3. Reports bits per weight and reconstruction error, vs. bitsandbytes' own NF4 if a CUDA GPU is present,
     and vs. plain symmetric INT4 with the same block size.

Run:  python modules/11-fine-tuning/code/nf4_from_scratch.py      (CPU is fine; uses CUDA only for the bnb check)
"""
from __future__ import annotations

import argparse

import torch

from llmlab import DEFAULT_MODEL


def nf4_codebook() -> torch.Tensor:
    """QLoRA's construction: 8 positive and 7 negative normal quantiles + an exact zero, scaled to [-1, 1]."""
    normal = torch.distributions.Normal(0.0, 1.0)
    offset = 0.9677083  # = (1 - 1/(2*15) + 1 - 1/(2*16)) / 2, keeps the extreme quantiles finite
    pos = normal.icdf(torch.linspace(offset, 0.5, 9, dtype=torch.float64)[:-1])
    neg = -normal.icdf(torch.linspace(offset, 0.5, 8, dtype=torch.float64)[:-1])
    v = torch.cat([pos, torch.zeros(1, dtype=torch.float64), neg]).sort().values
    return (v / v.abs().max()).float()


def quantize_blocks(w: torch.Tensor, code: torch.Tensor, block: int = 64):
    """Return codes (uint8 indices into `code`) and per-block absmax scales."""
    x = w.float().reshape(-1, block)
    absmax = x.abs().amax(1, keepdim=True).clamp_min(1e-12)
    idx = ((x / absmax)[..., None] - code).abs().argmin(-1).to(torch.uint8)  # nearest codebook value
    return idx, absmax.squeeze(1)


def double_quantize(absmax: torch.Tensor, block: int = 256):
    """Quantize the fp32 scales themselves: subtract their mean, then 8-bit symmetric per 256 scales."""
    mean = absmax.mean()
    a = (absmax - mean).reshape(-1, block)
    s2 = a.abs().amax(1, keepdim=True) / 127
    q = torch.round(a / s2).clamp(-127, 127).to(torch.int8)
    return (q.float() * s2).reshape(-1) + mean


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tensor", default="model.layers.12.mlp.down_proj.weight")
    args = ap.parse_args()

    code = nf4_codebook()
    print("NF4 codebook (ours):", " ".join(f"{v:+.4f}" for v in code.tolist()))
    try:
        import bitsandbytes.functional as bnbf
        ref = bnbf.get_4bit_type("nf4", device="cpu").float()
        print(f"max |ours - bitsandbytes| = {(code - ref).abs().max().item():.2e}")
    except Exception as e:  # bitsandbytes missing or no CPU support for this helper
        print(f"(bitsandbytes codebook check skipped: {e})")

    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    path = hf_hub_download(args.model, "model.safetensors", local_files_only=True)
    with safe_open(path, "pt") as f:
        w = f.get_tensor(args.tensor).float()
    print(f"\ntensor {args.tensor} shape={tuple(w.shape)} ({w.numel():,} weights), std={w.std():.4f}")

    rows = []
    idx, absmax = quantize_blocks(w, code)
    deq = (code[idx.long()] * absmax[:, None]).reshape(w.shape)
    rows.append(("NF4, fp32 absmax / 64", deq, 4 + 32 / 64))
    absmax_dq = double_quantize(absmax)
    deq2 = (code[idx.long()] * absmax_dq[:, None]).reshape(w.shape)
    rows.append(("NF4 + double quant", deq2, 4 + 8 / 64 + 32 / (64 * 256)))
    int4 = torch.linspace(-1, 1, 15)  # symmetric INT4 levels -7..7 scaled to [-1, 1]
    i4, am = quantize_blocks(w, int4)
    rows.append(("INT4 symmetric, absmax / 64", (int4[i4.long()] * am[:, None]).reshape(w.shape), 4 + 32 / 64))
    if torch.cuda.is_available():
        try:
            import bitsandbytes.functional as bnbf
            q, st = bnbf.quantize_4bit(w.cuda().to(torch.bfloat16), blocksize=64, quant_type="nf4", compress_statistics=True)
            rows.append(("bitsandbytes NF4 + DQ (GPU)", bnbf.dequantize_4bit(q, st).float().cpu(), None))
        except Exception as e:
            print(f"(bitsandbytes quantize_4bit skipped: {e})")
    print(f"{'method':<30}{'bits/weight':>12}{'rel. RMSE':>11}{'max |err|':>11}")
    for name, d, bits in rows:
        err = d - w
        print(f"{name:<30}{'—' if bits is None else f'{bits:.3f}':>12}"
              f"{(err.pow(2).mean().sqrt() / w.pow(2).mean().sqrt()).item():>11.4f}{err.abs().max().item():>11.4f}")


if __name__ == "__main__":
    main()

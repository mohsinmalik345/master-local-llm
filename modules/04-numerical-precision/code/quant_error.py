"""Lessons 4.2/4.3: quantization error on REAL weight matrices of the lab model, per format and granularity.

Reads a few weight tensors straight from model.safetensors (no model is built), then round-trips them through
int8/int4/int3/int2 (symmetric absmax; per-tensor, per-output-channel, per-group-of-128), fp8 e4m3 (per-tensor
scale), MXFP4 and NVFP4 (emulated), and reports relative error and SQNR.

Run:  python tools/gpu_lock_run.py python modules/04-numerical-precision/code/quant_error.py
"""
import argparse
import sys

try:
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
except ImportError as e:
    sys.exit(f"Missing package ({e.name}): pip install torch safetensors huggingface_hub")

from llmlab import DEFAULT_MODEL
from llmlab.measure import save_result

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def int_absmax(w, bits, group):
    """group: 'tensor', 'channel' (one scale per output row) or an int (scale per `group` consecutive inputs)."""
    qmax = 2 ** (bits - 1) - 1
    if group == "tensor":
        g = w.reshape(1, -1)
    elif group == "channel":
        g = w
    else:
        g = w.reshape(-1, group)
    scale = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
    return (torch.round(g / scale).clamp(-qmax, qmax) * scale).reshape(w.shape)


def fp4_round(x):
    """Round to the nearest E2M1 magnitude (saturating at 6), keeping the sign."""
    mids = (E2M1[1:] + E2M1[:-1]) / 2
    return torch.sign(x) * E2M1[torch.bucketize(x.abs().clamp(max=6.0), mids)]


def micro_fp4(w, block, kind):
    g = w.reshape(-1, block)
    amax = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    if kind == "e8m0":  # OCP MX: power-of-two scale 2^(floor(log2 amax) - 2), 2 = exponent of FP4 max (6 = 1.5*2^2)
        scale = torch.exp2(torch.floor(torch.log2(amax)) - 2)
    else:               # NVFP4: amax/6 stored as FP8 E4M3, plus one FP32 tensor scale keeping it in E4M3 range
        t_scale = w.abs().max() / (448 * 6)
        scale = (amax / 6 / t_scale).to(torch.float8_e4m3fn).float() * t_scale
    return (fp4_round(g / scale) * scale).reshape(w.shape)


def fp8_tensor(w):
    scale = w.abs().max() / 448
    return (w / scale).to(torch.float8_e4m3fn).float() * scale


def stats(w, wq):
    err = (w - wq).norm() / w.norm()
    return float(err), float(-20 * torch.log10(err))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tensors", default="model.layers.0.mlp.down_proj.weight,model.layers.12.self_attn.q_proj.weight,"
                                         "model.layers.23.mlp.down_proj.weight")
    args = ap.parse_args()
    try:
        path = hf_hub_download(args.model, "model.safetensors")
    except Exception as e:
        sys.exit(f"Could not find model.safetensors for {args.model} (sharded models: pass one shard's tensors): {e}")
    results = {}
    with safe_open(path, framework="pt") as f:
        for name in args.tensors.split(","):
            w = f.get_tensor(name).float()
            std = w.std()
            kurt = float(((w - w.mean()) ** 4).mean() / std**4)
            print(f"\n{name}  shape {tuple(w.shape)}  std {std:.4f}  max|w| {w.abs().max():.4f} "
                  f"({w.abs().max() / std:.0f} sigma)  kurtosis {kurt:.1f} (Gaussian = 3)")
            print(f"  {'format':34s} {'bits/weight':>11s} {'rel. error':>10s} {'SQNR dB':>8s}")
            rows = [("bf16 (as stored)", 16, w)]
            rows.append(("fp8 e4m3, per-tensor scale", 8, fp8_tensor(w)))
            for bits in (8, 4, 3, 2):
                rows.append((f"int{bits} per-tensor", bits, int_absmax(w, bits, "tensor")))
                rows.append((f"int{bits} per-channel", bits + 16 / w.shape[1], int_absmax(w, bits, "channel")))
                rows.append((f"int{bits} group 128", bits + 16 / 128, int_absmax(w, bits, 128)))
            rows.append(("MXFP4 (E2M1, E8M0 scale / 32)", 4.25, micro_fp4(w, 32, "e8m0")))
            rows.append(("NVFP4 (E2M1, E4M3 scale / 16)", 4.5, micro_fp4(w, 16, "e4m3")))
            for label, bpw, wq in rows:
                err, sq = stats(w, wq) if label != "bf16 (as stored)" else (0.0, float("inf"))
                results[f"{name}|{label}"] = err
                print(f"  {label:34s} {bpw:11.3f} {err * 100:9.3f}% {sq:8.1f}")
    save_result("m04_quant_error", results, {"model": args.model, "tensors": args.tensors, "torch": torch.__version__})


if __name__ == "__main__":
    main()

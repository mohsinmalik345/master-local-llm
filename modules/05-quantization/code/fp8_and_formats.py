"""Lesson 5.6 -- FP8 (E4M3 / E5M2) vs INT8 on real weights and activations, plus the format/memory comparison table.

Parts:
  A  FP8 format facts from torch.finfo
  B  weight error over all 168 linear layers: INT8 vs FP8-E4M3 vs FP8-E5M2, per-tensor / per-channel / block 128
  C  perplexity: FP8 weight-only, FP8 W8A8 (dynamic per-token and static per-tensor activations), INT8 for contrast
  D  weight memory of an 8B model in every format (llmlab.vram), nominal vs effective bits

Run (from the course root):
  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/05-quantization/code/fp8_and_formats.py
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantlib as ql  # noqa: E402
from llmlab import DEFAULT_MODEL, vram  # noqa: E402
from llmlab.measure import save_result  # noqa: E402

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2


def part_a():
    print("== A. FP8 formats (torch.finfo) ==")
    for name, t in (("E4M3 (float8_e4m3fn)", E4M3), ("E5M2 (float8_e5m2)", E5M2)):
        f = torch.finfo(t)
        print(f"{name:22s} max={f.max:>8g}  min normal={f.tiny:.3g}  eps(1.0 spacing)={f.eps:g}  bits=8")


def fake_fp8_act(x, fmt=E4M3, mode="per_token", static_scale=None):
    fmax = torch.finfo(fmt).max
    xf = x.float()
    if mode == "per_token":
        s = xf.abs().amax(-1, keepdim=True) / fmax
    else:
        s = torch.as_tensor(static_scale, device=x.device)
    s = s.clamp(min=1e-12)
    return ((xf / s).clamp(-fmax, fmax).to(fmt).float() * s).to(x.dtype)


def linears(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "lm_head" not in n}


def part_b(model):
    print("\n== B. Weight rel. error, all linear layers (8 bits each) ==")
    ws = {n: m.weight.data for n, m in linears(model).items()}
    tot = sum(w.float().pow(2).sum().item() for w in ws.values())
    rows = []
    print(f"{'format':12s} {'per-tensor':>11s} {'per-channel':>12s} {'block 128':>10s}")
    for name, f in (("INT8 sym", lambda w, g, gs: ql.fake_quant(w, 8, True, g, gs)),
                    ("FP8 E4M3", lambda w, g, gs: ql.fake_fp8(w, g, gs, E4M3)),
                    ("FP8 E5M2", lambda w, g, gs: ql.fake_fp8(w, g, gs, E5M2))):
        r = {}
        for g in ("tensor", "channel", "group"):
            err = sum((w.float() - f(w, g, 128).float()).pow(2).sum().item() for w in ws.values())
            r[g] = (err / tot) ** 0.5
        rows.append({"format": name, **r})
        print(f"{name:12s} {r['tensor']:11.4f} {r['channel']:12.4f} {r['group']:10.4f}")
    return rows


@torch.no_grad()
def part_c(model, tok, n_tokens):
    print(f"\n== C. Perplexity, WikiText-2 first {n_tokens} tokens ==")
    ids = ql.eval_ids(tok, n_tokens)
    calib = ql.eval_ids(tok, 150_000 + 4096)[:, 150_000:]
    mods = linears(model)
    orig = {n: m.weight.data.clone() for n, m in mods.items()}
    amax = {n: 0.0 for n in mods}                     # static per-tensor activation calibration (min-max)
    hs = [m.register_forward_pre_hook(lambda m, a, n=n: amax.__setitem__(n, max(amax[n], a[0].abs().max().item())))
          for n, m in mods.items()]
    dev = next(model.parameters()).device
    for b in range(0, calib.shape[1], 256):
        model(calib[:, b:b + 256].to(dev))
    for h in hs:
        h.remove()
    rows, base, hooks = [], None, []
    configs = [("BF16", None, None), ("FP8 E4M3 weights per-channel (W8A16)", "fp8", None),
               ("FP8 E4M3 weights per-tensor (W8A16)", "fp8t", None),
               ("FP8 W8A8 dynamic per-token act.", "fp8", "per_token"),
               ("FP8 W8A8 static per-tensor act.", "fp8t", "static"),
               ("INT8 W8A8 static per-tensor act.", "int8", "static_int")]
    for name, wmode, amode in configs:
        for h in hooks:
            h.remove()
        hooks = []
        for n, m in mods.items():
            w = orig[n]
            m.weight.data.copy_(w if wmode is None else ql.fake_fp8(w, "channel") if wmode == "fp8" else
                                ql.fake_fp8(w, "tensor") if wmode == "fp8t" else ql.fake_quant(w, 8, True, "channel"))
            if amode == "per_token":
                hooks.append(m.register_forward_pre_hook(lambda mod, a: (fake_fp8_act(a[0]),)))
            elif amode == "static":
                s = amax[n] / torch.finfo(E4M3).max
                hooks.append(m.register_forward_pre_hook(lambda mod, a, s=s: (fake_fp8_act(a[0], mode="static",
                                                                                          static_scale=s),)))
            elif amode == "static_int":
                s = amax[n] / 127
                hooks.append(m.register_forward_pre_hook(
                    lambda mod, a, s=s: (ql.fake_quant_act(a[0].reshape(-1, a[0].shape[-1]), 8, "static", s)
                                         .reshape(a[0].shape).to(a[0].dtype),)))
        p = ql.perplexity(model, ids)["ppl"]
        base = base or p
        print(f"{name:40s} ppl={p:8.3f} ({100 * (p / base - 1):+.1f}%)")
        rows.append({"config": name, "ppl": p})
    for h in hooks:
        h.remove()
    for n, m in mods.items():
        m.weight.data.copy_(orig[n])
    return rows


def part_d():
    print("\n== D. Weight memory, nominal vs effective (llmlab.vram.weight_bytes) ==")
    fmts = ["fp32", "bf16", "fp8", "int8", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q4_0", "nf4", "gptq-int4-g128",
            "iq4_xs", "q3_k_m", "q2_k"]
    specs = [vram.EXAMPLES[k] for k in ("Qwen2.5-0.5B", "Llama-3.1-8B", "Llama-3.1-70B")]
    print(f"{'format':15s} {'eff. bits':>9s} {'16-bit emb':>10s}" + "".join(f"{s.name:>16s}" for s in specs))
    rows = []
    for f in fmts:
        wf = vram.WEIGHT_FORMATS[f]
        gib = [vram.weight_bytes(s, f) / 2**30 for s in specs]
        rows.append({"format": f, "bits": wf.bits_per_weight, **{s.name: g for s, g in zip(specs, gib)}})
        print(f"{f:15s} {wf.bits_per_weight:9.3f} {'yes' if not wf.quantizes_embeddings else 'no':>10s}"
              + "".join(f"{g:13.2f} GiB" for g in gib))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ppl-tokens", type=int, default=4096)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = ql.pick_device(args.device)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(args.model)
    part_a()
    b = part_b(model)
    c = part_c(model, tok, args.ppl_tokens)
    d = part_d()
    path = save_result("m05_fp8_formats", {"weight_error": b, "perplexity": c, "memory": d},
                       {"model": args.model, "device": dev, "ppl_tokens": args.ppl_tokens})
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()

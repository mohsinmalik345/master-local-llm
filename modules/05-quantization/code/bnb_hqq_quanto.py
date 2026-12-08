"""Lesson 5.4 -- bitsandbytes (NF4 / FP4 / LLM.int8), HQQ and Quanto, opened up on real Qwen2.5-0.5B layers.

Parts:
  A  rebuild the NF4 code book from normal quantiles and compare with bitsandbytes' table; show FP4's levels
  B  what bitsandbytes actually stores for one Linear4bit / Linear8bitLt layer (dtypes, shapes, bytes, bits/weight)
  C  check our from-scratch NF4 against bitsandbytes' CUDA kernel (identical codes?)
  D  weight error and layer-output error on 4 real layers: INT4 RTN, NF4, FP4, NF4+double-quant, HQQ (ours and the
     hqq library), Quanto int4 -- all 4-bit, group/block 64 (Quanto: its default group 128)

Run (from the course root):
  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/05-quantization/code/bnb_hqq_quanto.py
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantlib as ql  # noqa: E402
from llmlab import DEFAULT_MODEL  # noqa: E402
from llmlab.measure import save_result  # noqa: E402

LAYERS = ["model.layers.2.self_attn.q_proj", "model.layers.12.self_attn.v_proj", "model.layers.12.mlp.gate_proj",
          "model.layers.12.mlp.down_proj"]
CALIB_OFFSET = 150_000


def part_a(bnb):
    print("\n== A. NF4 code book: rebuilt from N(0,1) quantiles vs bitsandbytes ==")
    mine = ql.nf4_codebook()
    ref = bnb.functional.get_4bit_type("nf4", device="cpu")
    print("index  ours        bitsandbytes")
    for i in range(16):
        print(f"{i:5d}  {mine[i].item():+.7f}  {ref[i].item():+.7f}")
    print(f"max |difference| = {(mine - ref).abs().max().item():.2e}")
    fp4 = bnb.functional.get_4bit_type("fp4", device="cpu").sort().values
    print("FP4 (E2M1, bnb variant) levels, normalised:", [round(v, 4) for v in fp4.tolist()])
    print("INT4 asymmetric levels, normalised to [-1,1]:", [round(-1 + 2 * k / 15, 4) for k in range(16)])


def part_b(bnb, w):
    print("\n== B. What bitsandbytes stores for model.layers.12.mlp.down_proj (896 x 4864 = 4,358,144 weights) ==")
    n = w.numel()
    rows = []
    for name, kw in (("NF4", dict(quant_type="nf4", compress_statistics=False)),
                     ("NF4 + double quant", dict(quant_type="nf4", compress_statistics=True)),
                     ("FP4", dict(quant_type="fp4", compress_statistics=False))):
        lin = bnb.nn.Linear4bit(w.shape[1], w.shape[0], bias=False, compute_dtype=torch.bfloat16, **kw)
        lin.weight = bnb.nn.Params4bit(w.clone(), requires_grad=False, **kw)
        lin = lin.cuda()
        qs = lin.weight.quant_state
        parts = {"packed codes": lin.weight.data}
        parts["absmax"] = qs.absmax
        if qs.nested:
            parts["absmax2 (fp32, per 256 absmax)"] = qs.state2.absmax
            parts["code2 (8-bit map, 256 fp32)"] = qs.state2.code
        parts["code (16-entry map)"] = qs.code
        total = sum(t.numel() * t.element_size() for t in parts.values())
        print(f"\n-- {name}: blocksize={qs.blocksize}, quant_type={qs.quant_type}, nested={qs.nested}")
        for k, t in parts.items():
            print(f"   {k:32s} shape={str(tuple(t.shape)):14s} dtype={str(t.dtype):14s} bytes={t.numel() * t.element_size():>10,}")
        print(f"   total {total:,} bytes = {8 * total / n:.4f} bits/weight   (bf16: {2 * n:,} bytes)")
        rows.append({"format": name, "bytes": total, "bits_per_weight": 8 * total / n})
    lin8 = bnb.nn.Linear8bitLt(w.shape[1], w.shape[0], bias=False, has_fp16_weights=False, threshold=6.0)
    lin8.weight = bnb.nn.Int8Params(w.clone().half(), requires_grad=False, has_fp16_weights=False)
    lin8 = lin8.cuda()
    cb, scb = lin8.weight.data, lin8.weight.SCB
    total = cb.numel() * cb.element_size() + scb.numel() * scb.element_size()
    print(f"\n-- LLM.int8(): CB {tuple(cb.shape)} {cb.dtype} + SCB (row absmax) {tuple(scb.shape)} {scb.dtype}"
          f" = {total:,} bytes = {8 * total / n:.4f} bits/weight; threshold for outlier features = 6.0")
    rows.append({"format": "LLM.int8()", "bytes": total, "bits_per_weight": 8 * total / n})
    return rows


def part_c(bnb, w):
    print("\n== C. Our NF4 vs the bitsandbytes CUDA kernel on down_proj ==")
    q, st = bnb.functional.quantize_4bit(w.cuda(), blocksize=64, quant_type="nf4")
    deq_bnb = bnb.functional.dequantize_4bit(q, st).float().cpu()
    code = ql.nf4_codebook()
    idx, absmax = ql.codebook_quantize(w.float(), code, 64)
    deq_ours = ql.codebook_dequantize(idx, absmax, code, w.shape)
    same = (deq_ours.to(torch.bfloat16) == deq_bnb.to(torch.bfloat16)).float().mean().item()
    print(f"absmax per block identical: {torch.allclose(absmax.flatten(), st.absmax.float().cpu(), rtol=1e-6)}")
    print(f"dequantized weights identical (bf16): {100 * same:.3f}%   max |diff| = "
          f"{(deq_ours - deq_bnb).abs().max().item():.2e}")
    print("(differences, if any, come from ties: bnb compares with midpoints between code values in fp32)")


def quanto_deq(w):
    from optimum.quanto import freeze, qint4, quantize
    m = torch.nn.Sequential(torch.nn.Linear(w.shape[1], w.shape[0], bias=False))
    m[0].weight.data.copy_(w)
    quantize(m, weights=qint4)
    freeze(m)
    return m[0].weight.dequantize().float(), m[0].weight._group_size


def hqq_lib_deq(w):
    from hqq.core.quantize import BaseQuantizeConfig, HQQLinear
    lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=False)
    lin.weight.data.copy_(w)
    h = HQQLinear(lin, BaseQuantizeConfig(nbits=4, group_size=64), compute_dtype=torch.float16, device="cuda")
    return h.dequantize().float().cpu()


def part_d(bnb, model, tok):
    print("\n== D. 4-bit methods on real layers: weight rel.err / layer-output rel.err on 2,048 held-out tokens ==")
    from activation_quant import capture_inputs  # same folder
    ids = ql.eval_ids(tok, 2048)
    xs = capture_inputs(model, ids, LAYERS)
    mods = dict(model.named_modules())
    nf4, fp4 = ql.nf4_codebook(), bnb.functional.get_4bit_type("fp4", device="cpu")
    rows = []
    header = None
    for n in LAYERS:
        w = mods[n].weight.float().cpu()
        x = xs[n]
        idx, am = ql.codebook_quantize(w, nf4, 64)
        methods = {"INT4 RTN asym g64": ql.fake_quant(w, 4, False, "group", 64),
                   "INT4 RTN sym g64": ql.fake_quant(w, 4, True, "group", 64),
                   "NF4 b64 (ours)": ql.codebook_dequantize(idx, am, nf4, w.shape),
                   "NF4 b64 + double quant": ql.codebook_dequantize(idx, ql.double_quant_absmax(am), nf4, w.shape),
                   "FP4 b64": ql.codebook_dequantize(*ql.codebook_quantize(w, fp4, 64), fp4, w.shape),
                   "HQQ g64 (ours)": ql.hqq_fake_quant(w, 4, 64),
                   "HQQ g64 (hqq lib)": hqq_lib_deq(w)}
        try:
            qd, gs = quanto_deq(w)
            methods[f"Quanto int4 g{gs}"] = qd.cpu()
        except Exception as e:  # quanto kernels unavailable: report and continue
            print(f"   quanto skipped: {type(e).__name__}: {e}")
        r = {k: (ql.error_stats(w, v)["rel_err"], ql.layer_output_rel_err(w, v, x)) for k, v in methods.items()}
        rows.append({"layer": n, **{k: {"weight_rel_err": a, "output_rel_err": b} for k, (a, b) in r.items()}})
        if header is None:
            header = list(r)
            print(f"{'method':24s}" + "".join(f"{s.replace('model.layers.', 'L'):>24s}" for s in LAYERS))
    for k in header:
        print(f"{k:24s}" + "".join(f"{row[k]['weight_rel_err']:11.4f} /{row[k]['output_rel_err']:8.4f}   "
                                   for row in rows))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("bitsandbytes 4-bit/8-bit kernels need a CUDA GPU (parts A and D's from-scratch rows run anywhere:"
                 " use quantlib directly)")
    try:
        import bitsandbytes as bnb
    except ImportError:
        sys.exit("pip install bitsandbytes")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    tok = AutoTokenizer.from_pretrained(args.model)
    w = dict(model.named_modules())["model.layers.12.mlp.down_proj"].weight.data.float().cpu()
    part_a(bnb)
    b = part_b(bnb, w)
    part_c(bnb, w)
    d = part_d(bnb, model, tok)
    path = save_result("m05_bnb_hqq_quanto", {"storage": b, "layer_errors": d},
                       {"model": args.model, "blocksize": 64, "held_out_tokens": 2048})
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()

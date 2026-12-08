"""Lesson 5.3 -- minimal GPTQ and AWQ on real Qwen2.5-0.5B layers, compared with round-to-nearest (RTN).

Part A: single layers. Calibrate on WikiText-2 tokens 150,000+ and report the layer-OUTPUT error
        ||X W^T - X W_hat^T|| / ||X W^T|| on 2,048 HELD-OUT tokens (so we see generalisation, not overfit).
Part B: (--full-model) quantize all 168 linear layers block by block, sequentially (each block is calibrated on the
        outputs of the already-quantized blocks before it, as real GPTQ does), then measure perplexity.

Run (from the course root):
  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/05-quantization/code/gptq_awq_demo.py --full-model
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantlib as ql  # noqa: E402
from llmlab import DEFAULT_MODEL  # noqa: E402
from llmlab.measure import save_result  # noqa: E402

CALIB_OFFSET = 150_000
LAYERS = ["model.layers.2.self_attn.q_proj", "model.layers.12.self_attn.v_proj",
          "model.layers.12.mlp.gate_proj", "model.layers.12.mlp.down_proj"]


@torch.no_grad()
def capture(model, ids, names, seqlen=256):
    mods = dict(model.named_modules())
    store = {n: [] for n in names}
    hs = [mods[n].register_forward_pre_hook(lambda m, a, n=n: store[n].append(a[0].reshape(-1, a[0].shape[-1]).float()))
          for n in names]
    dev = next(model.parameters()).device
    for b in range(0, ids.shape[1] - seqlen + 1, seqlen):
        model(ids[:, b:b + seqlen].to(dev))
    for h in hs:
        h.remove()
    return {n: torch.cat(v) for n, v in store.items()}


def methods(w, x, bits, gs):
    """All methods for one layer; each returns a dequantized weight."""
    h = ql.hessian(x)
    awq_w, alpha, _ = ql.awq_search(w, x, bits, gs)
    out = {"RTN": ql.fake_quant(w, bits, False, "group", gs),
           "GPTQ": ql.gptq_quantize(w, h, bits, gs),
           "GPTQ act-order": ql.gptq_quantize(w, h, bits, gs, act_order=True),
           f"AWQ (alpha={alpha:.2f})": awq_w}
    # AWQ scaling followed by GPTQ on the scaled weights (scaled inputs X/s): the two ideas compose
    s = x.abs().mean(0).pow(alpha).clamp(min=1e-4)
    s = s / (s.max() * s.min()).sqrt()
    out["AWQ + GPTQ"] = (ql.gptq_quantize(w.double() * s.double(), ql.hessian(x / s), bits, gs) / s.double()).float()
    return out


def part_a(model, calib_ids, eval_ids):
    print("\n== A. Single layers: relative layer-output error on 2,048 held-out tokens (lower is better) ==")
    calib = capture(model, calib_ids, LAYERS)
    held = capture(model, eval_ids, LAYERS)
    mods = dict(model.named_modules())
    rows = []
    for bits, gs in ((4, 128), (3, 128)):
        print(f"\n-- int{bits}, asymmetric, group {gs} --")
        res = {}
        for n in LAYERS:
            w = mods[n].weight.float()
            t0 = time.time()
            ws = methods(w, calib[n], bits, gs)
            res[n] = {k: ql.layer_output_rel_err(w, v.float(), held[n]) for k, v in ws.items()}
            res[n]["weight rel.err RTN/GPTQ"] = (ql.error_stats(w, ws["RTN"])["rel_err"],
                                                 ql.error_stats(w, ws["GPTQ"])["rel_err"])
            res[n]["secs"] = time.time() - t0
        keys = [k for k in res[LAYERS[0]] if k not in ("secs", "weight rel.err RTN/GPTQ")]
        short = [n.replace("model.layers.", "L") for n in LAYERS]
        print(f"{'method':22s}" + "".join(f"{s:>24s}" for s in short))
        for k in keys:
            label = "AWQ" if k.startswith("AWQ (") else k
            print(f"{k:22s}" + "".join(f"{res[n][[kk for kk in res[n] if kk.startswith(label)][0]]:24.4f}"
                                       for n in LAYERS))
        print(f"{'weight err RTN/GPTQ':22s}" + "".join(
            f"{res[n]['weight rel.err RTN/GPTQ'][0]:15.3f}/{res[n]['weight rel.err RTN/GPTQ'][1]:.3f}" for n in LAYERS))
        print(f"{'seconds (all methods)':22s}" + "".join(f"{res[n]['secs']:24.1f}" for n in LAYERS))
        for n in LAYERS:
            rows.append({"bits": bits, "group": gs, "layer": n,
                         **{k: v for k, v in res[n].items() if k != "weight rel.err RTN/GPTQ"}})
    return rows


@torch.no_grad()
def quantize_model(model, calib_ids, method, bits, gs, seqlen=256):
    """Sequential, block-by-block quantization of every linear layer with `method` in {RTN, GPTQ, AWQ}."""
    blocks = model.model.layers
    for i, blk in enumerate(blocks):
        lin = {f"model.layers.{i}.{n}": m for n, m in blk.named_modules() if isinstance(m, torch.nn.Linear)}
        xs = capture(model, calib_ids, list(lin), seqlen) if method != "RTN" else {}
        for n, m in lin.items():
            w = m.weight.float()
            if method == "RTN":
                wq = ql.fake_quant(w, bits, False, "group", gs)
            elif method == "GPTQ":
                wq = ql.gptq_quantize(w, ql.hessian(xs[n]), bits, gs)
            else:
                wq = ql.awq_search(w, xs[n], bits, gs, grid=10)[0]
            m.weight.data.copy_(wq.to(m.weight.dtype))
        del xs


def part_b(model_name, dev, tok, calib_ids, n_tokens):
    from transformers import AutoModelForCausalLM
    print(f"\n== B. Whole model, sequential block-wise quantization, ppl on WikiText-2 first {n_tokens} tokens ==")
    ids = ql.eval_ids(tok, n_tokens)
    rows = []
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(dev).eval()
    orig = {k: v.clone() for k, v in model.state_dict().items()}
    base = ql.perplexity(model, ids)["ppl"]
    print(f"{'BF16':16s} ppl={base:8.3f}")
    rows.append({"config": "BF16", "ppl": base})
    for bits in (4, 3):
        for method in ("RTN", "AWQ", "GPTQ"):
            model.load_state_dict(orig)
            t0 = time.time()
            quantize_model(model, calib_ids, method, bits, 128)
            secs = time.time() - t0
            p = ql.perplexity(model, ids)["ppl"]
            name = f"int{bits} g128 {method}"
            print(f"{name:16s} ppl={p:8.3f}  ({100 * (p / base - 1):+.1f}%)   quantization time {secs:.0f}s")
            rows.append({"config": name, "ppl": p, "quant_seconds": secs})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--calib-tokens", type=int, default=8192)
    ap.add_argument("--full-model", action="store_true", help="also run part B (whole-model perplexity)")
    ap.add_argument("--full-calib-tokens", type=int, default=4096)
    ap.add_argument("--ppl-tokens", type=int, default=4096)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = ql.pick_device(args.device)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = ql.eval_ids(tok, CALIB_OFFSET + args.calib_tokens)
    calib_ids = ids[:, CALIB_OFFSET:]
    print(f"model={args.model} device={dev} calibration tokens={calib_ids.shape[1]} (held-out: first 2048)")
    t0 = time.time()
    a_rows = part_a(model, calib_ids, ids[:, :2048])
    del model
    torch.cuda.empty_cache() if dev == "cuda" else None
    b_rows = part_b(args.model, dev, tok, calib_ids[:, :args.full_calib_tokens], args.ppl_tokens) \
        if args.full_model else []
    path = save_result("m05_gptq_awq", {"single_layer": a_rows, "full_model": b_rows},
                       {"model": args.model, "device": dev, "calib_tokens": args.calib_tokens,
                        "full_calib_tokens": args.full_calib_tokens, "ppl_tokens": args.ppl_tokens,
                        "scheme": "asymmetric, group 128, damp 0.01", "implementation": "quantlib (from scratch)"})
    print(f"\nsaved -> {path}   total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

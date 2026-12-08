"""Lesson 5.1 -- quantize every linear layer of a real model from scratch and measure the error.

Parts:
  A  the 8-number worked example from the lesson (symmetric vs asymmetric, 4-bit)
  B  weight-distribution statistics (why outliers matter)
  C  weight reconstruction error for bits x symmetric/asymmetric x per-tensor/per-channel/per-group
  D  (--ppl) end-to-end perplexity on WikiText-2 with all linear layers fake-quantized (RTN)

Run (from the course root):
  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/05-quantization/code/quant_error_sweep.py --ppl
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

GRANS = [("tensor", 0), ("channel", 0), ("group", 128), ("group", 32)]


def gname(g, gs):
    return f"g{gs}" if g == "group" else f"per-{g}"


def linear_weights(model):
    return {n: m.weight for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and "lm_head" not in n}


def part_a():
    x = torch.tensor([[-0.62, -0.15, 0.0, 0.08, 0.21, 0.33, 0.47, 1.10]])
    print("\n== A. Worked example (4-bit) ==\nx      =", x.tolist()[0])
    for sym in (True, False):
        s, z, qmin, qmax = ql.quant_params(x, 4, sym)
        q = ql.quantize(x, s, z, qmin, qmax)
        xh = ql.dequantize(q, s, z)
        print(f"{'sym ' if sym else 'asym'}   scale={s.item():.5f} zero={int(z.item())} range=[{qmin},{qmax}]"
              f"\n  q    = {q.int().tolist()[0]}\n  x_hat= {[round(v, 4) for v in xh.tolist()[0]]}"
              f"\n  MSE  = {(x - xh).pow(2).mean().item():.6f}")


def part_b(model):
    print("\n== B. Weight distributions (outliers) ==")
    print(f"{'tensor':45s} {'std':>8s} {'absmax':>8s} {'max/std':>8s} {'kurt':>7s} {'>6std':>9s}")
    names = ["model.embed_tokens", "model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj",
             "model.layers.12.mlp.down_proj", "model.layers.23.mlp.down_proj"]
    mods = dict(model.named_modules())
    for n in names:
        st = ql.outlier_stats(mods[n].weight.data)
        print(f"{n:45s} {st['std']:8.4f} {st['absmax']:8.3f} {st['absmax_over_std']:8.1f} {st['kurtosis']:7.1f}"
              f" {st['frac_gt_6std']:9.2e}")


def part_c(model):
    print("\n== C. Weight reconstruction error, all 168 linear layers (embeddings/lm_head excluded) ==")
    ws = linear_weights(model)
    total_sq = sum(w.float().pow(2).sum().item() for w in ws.values())
    rows = []
    print(f"{'bits':>4s} {'scheme':5s} {'granularity':12s} {'eff.bits':>8s} {'rel.err':>8s} {'SQNR dB':>8s}"
          f" {'worst layer rel.err':>20s}")
    for bits in (8, 4, 3, 2):
        for sym in (True, False):
            for g, gs in GRANS:
                err_sq, worst = 0.0, (0, "")
                for n, w in ws.items():
                    wh = ql.fake_quant(w.data, bits, sym, g, gs or 128)
                    e = (w.data.float() - wh.float()).pow(2).sum().item()
                    err_sq += e
                    rel = (e / w.data.float().pow(2).sum().item()) ** 0.5
                    worst = max(worst, (rel, n))
                n_params = sum(w.numel() for w in ws.values())
                eff = sum(ql.effective_bits(bits, g, w.shape, gs or 128, sym) * w.numel()
                          for w in ws.values()) / n_params
                rel = (err_sq / total_sq) ** 0.5
                sqnr = -20 * torch.log10(torch.tensor(rel)).item()
                rows.append({"bits": bits, "symmetric": sym, "granularity": gname(g, gs), "eff_bits": eff,
                             "rel_err": rel, "sqnr_db": sqnr, "worst_layer": worst[1], "worst_rel_err": worst[0]})
                print(f"{bits:4d} {'sym' if sym else 'asym':5s} {gname(g, gs):12s} {eff:8.3f} {rel:8.4f} {sqnr:8.1f}"
                      f"   {worst[0]:.3f} {worst[1].replace('model.layers.', 'L')}")
    return rows


@torch.no_grad()
def part_d(model, tok, n_tokens):
    print(f"\n== D. Perplexity, WikiText-2 test, first {n_tokens} tokens, window 512 / stride 256 ==")
    ids = ql.eval_ids(tok, n_tokens)
    ws = linear_weights(model)
    orig = {n: w.data.clone() for n, w in ws.items()}
    base = ql.perplexity(model, ids)
    print(f"{'bf16 baseline':28s} ppl={base['ppl']:8.3f}  ({base['scored_tokens']} scored tokens)")
    rows = [{"config": "bf16", "ppl": base["ppl"]}]
    configs = [(8, False, "tensor", 0), (8, False, "channel", 0), (4, False, "tensor", 0),
               (4, False, "channel", 0), (4, True, "group", 128), (4, False, "group", 128), (4, False, "group", 32),
               (3, False, "channel", 0), (3, False, "group", 128), (3, False, "group", 32), (2, False, "group", 32)]
    for bits, sym, g, gs in configs:
        for n, w in ws.items():
            w.data.copy_(ql.fake_quant(orig[n], bits, sym, g, gs or 128))
        r = ql.perplexity(model, ids)
        name = f"int{bits} {'sym' if sym else 'asym'} {gname(g, gs)}"
        print(f"{name:28s} ppl={r['ppl']:8.3f}  (+{100 * (r['ppl'] / base['ppl'] - 1):.1f}%)")
        rows.append({"config": name, "ppl": r["ppl"]})
    for n, w in ws.items():
        w.data.copy_(orig[n])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: auto)")
    ap.add_argument("--ppl", action="store_true", help="also run part D (perplexity per config)")
    ap.add_argument("--ppl-tokens", type=int, default=4096)
    args = ap.parse_args()
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        sys.exit("pip install transformers")
    dev = ql.pick_device(args.device)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(args.model)
    print(f"model={args.model} device={dev} dtype=bf16 loaded in {time.time() - t0:.1f}s")
    part_a()
    part_b(model)
    rows = part_c(model)
    ppl_rows = part_d(model, tok, args.ppl_tokens) if args.ppl else []
    cfg = {"model": args.model, "device": dev, "method": "RTN fake-quant, linear layers only",
           "ppl_tokens": args.ppl_tokens, "window": 512, "stride": 256, "dataset": "wikitext-2-raw-v1 test"}
    path = save_result("m05_rtn_sweep", {"weight_error": rows, "perplexity": ppl_rows}, cfg)
    print(f"\nsaved -> {path}   total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

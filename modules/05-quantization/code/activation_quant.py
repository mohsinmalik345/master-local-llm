"""Lesson 5.2 -- activations, calibration, static vs dynamic quantization, and where dequantization happens.

Parts:
  A  activation outliers in a real model (per-channel absmax of the inputs to three linear layers)
  B  one layer, W8A8: dynamic per-token vs dynamic per-tensor vs static (calibrated) vs LLM.int8() decomposition
  C  whole model perplexity: W8A16, W8A8 variants, W4A16, W8A4 (all simulated with forward pre-hooks)
  D  weight-only kernels: time FP16 vs bitsandbytes NF4 / LLM.int8() vs naive "dequantize then matmul"
     at decode shape (1 token) and prefill shape (512 tokens)  [CUDA only]

Calibration tokens come from WikiText-2 test tokens 150,000+ ; evaluation tokens are the first 4,096 (disjoint).

Run (from the course root):
  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/05-quantization/code/activation_quant.py
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantlib as ql  # noqa: E402
from llmlab import DEFAULT_MODEL  # noqa: E402
from llmlab.measure import save_result, timer  # noqa: E402

CALIB_OFFSET = 150_000
LAYERS = ["model.layers.12.self_attn.q_proj", "model.layers.12.self_attn.o_proj", "model.layers.12.mlp.down_proj"]


@torch.no_grad()
def capture_inputs(model, ids, names, seqlen=256):
    """Run ids (1, N) through the model in seqlen chunks and return {layer_name: inputs (tokens, in_features)}."""
    mods = dict(model.named_modules())
    store = {n: [] for n in names}
    hooks = [mods[n].register_forward_pre_hook(lambda m, a, n=n: store[n].append(a[0].reshape(-1, a[0].shape[-1])
                                                                                     .float().cpu()))
             for n in names]
    dev = next(model.parameters()).device
    for b in range(0, ids.shape[1] - seqlen + 1, seqlen):
        model(ids[:, b:b + seqlen].to(dev))
    for h in hooks:
        h.remove()
    return {n: torch.cat(v) for n, v in store.items()}


def part_a(acts):
    print("\n== A. Activation outliers (inputs of layer-12 linears, calibration tokens) ==")
    print(f"{'input of':32s} {'tokens':>6s} {'median ch. absmax':>17s} {'top channel absmax':>18s} {'ratio':>6s}"
          f"  {'top-3 channels':>16s}  {'tokens with |x|>6 in top ch.':>28s}")
    for n, x in acts.items():
        chmax = x.abs().amax(0)
        top = chmax.topk(3)
        frac = (x[:, top.indices[0]].abs() > 6).float().mean().item()
        print(f"{n.replace('model.layers.', 'L'):32s} {x.shape[0]:6d} {chmax.median().item():17.3f}"
              f" {top.values[0].item():18.2f} {top.values[0].item() / chmax.median().item():6.0f}"
              f"  {str(top.indices.tolist()):>16s}  {100 * frac:27.1f}%")


def part_b(model, calib, evals):
    print("\n== B. One layer, W8A8 output error on held-out tokens (rel. error of y = x W^T) ==")
    mods = dict(model.named_modules())
    rows = []
    for n in LAYERS:
        w = mods[n].weight.float().cpu()
        x = evals[n]
        y = x @ w.T
        wq = ql.fake_quant(w, 8, True, "channel")

        def rel(yh):
            return ((yh - y).norm() / y.norm()).item()
        r = {"layer": n,
             "W8A16": rel(x @ wq.T),
             "W8A8 dyn per-token": rel(ql.fake_quant_act(x, 8, "per_token") @ wq.T),
             "W8A8 dyn per-tensor": rel(ql.fake_quant_act(x, 8, "per_tensor") @ wq.T),
             "W8A8 static minmax": rel(ql.fake_quant_act(x, 8, "static", ql.calibrate_scale(calib[n])) @ wq.T),
             "W8A8 static p99.99": rel(ql.fake_quant_act(
                 x, 8, "static", ql.calibrate_scale(calib[n], method="percentile", percentile=99.99)) @ wq.T)}
        y_int8, n_out = ql.llm_int8_matmul(x, w, 6.0)
        r["LLM.int8() t=6"] = rel(y_int8)
        r["int8 vector-wise (no outlier split)"] = rel(ql.int8_vectorwise_matmul(x, w))
        r["outlier_columns"] = n_out
        rows.append(r)
    keys = [k for k in rows[0] if k not in ("layer", "outlier_columns")]
    print(f"{'scheme':36s}" + "".join(f"{r['layer'].split('.')[-1]:>12s}" for r in rows))
    for k in keys:
        print(f"{k:36s}" + "".join(f"{r[k]:12.4f}" for r in rows))
    print(f"{'LLM.int8() outlier columns (of in)':36s}" + "".join(
        f"{r['outlier_columns']:>7d}/{mods[r['layer']].in_features:<4d}" for r in rows))
    return rows


class ActQuant:
    """Forward pre-hooks that fake-quantize the input of every nn.Linear (except lm_head)."""

    def __init__(self, model):
        self.mods = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "lm_head" not in n}
        self.hooks, self.stats = [], {}

    def calibrate(self, model, ids, seqlen=256, percentile=99.99):
        self.stats = {n: {"max": 0.0, "pct": []} for n in self.mods}

        def hook(m, a, n):
            x = a[0].float().abs().flatten()
            self.stats[n]["max"] = max(self.stats[n]["max"], x.max().item())
            k = max(1, int(x.numel() * percentile / 100))
            self.stats[n]["pct"].append(x.kthvalue(k).values.item())
        hs = [m.register_forward_pre_hook(lambda m, a, n=n: hook(m, a, n)) for n, m in self.mods.items()]
        dev = next(model.parameters()).device
        with torch.no_grad():
            for b in range(0, ids.shape[1] - seqlen + 1, seqlen):
                model(ids[:, b:b + seqlen].to(dev))
        for h in hs:
            h.remove()

    def attach(self, mode, bits=8):
        self.detach()
        for n, m in self.mods.items():
            if mode == "static_minmax":
                s = self.stats[n]["max"] / (2 ** (bits - 1) - 1)
            elif mode == "static_pct":
                s = sum(self.stats[n]["pct"]) / len(self.stats[n]["pct"]) / (2 ** (bits - 1) - 1)
            else:
                s = None

            def pre(mod, a, s=s):
                x = a[0]
                if mode == "llm_int8":       # outlier feature columns (any |x|>6) stay 16-bit
                    cols = (x.abs() > 6.0).flatten(0, -2).any(0)
                    xq = ql.fake_quant_act(x.masked_fill(cols, 0).reshape(-1, x.shape[-1]), bits, "per_token")
                    return (xq.reshape(x.shape).to(x.dtype) + x * cols,)
                q = ql.fake_quant_act(x.reshape(-1, x.shape[-1]), bits,
                                      "static" if s is not None else mode, s)
                return (q.reshape(x.shape).to(x.dtype),)
            self.hooks.append(m.register_forward_pre_hook(pre))

    def detach(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []


@torch.no_grad()
def part_c(model, tok, calib_ids, n_tokens):
    print(f"\n== C. Whole-model perplexity, WikiText-2 first {n_tokens} tokens (simulated quantization) ==")
    ids = ql.eval_ids(tok, n_tokens)
    aq = ActQuant(model)
    aq.calibrate(model, calib_ids)
    orig = {n: m.weight.data.clone() for n, m in aq.mods.items()}

    def set_weights(bits, g):
        for n, m in aq.mods.items():
            m.weight.data.copy_(orig[n] if bits is None else
                                ql.fake_quant(orig[n], bits, bits == 8, g, 128))
    rows = []
    configs = [("BF16 (W16A16)", None, None, None, 8), ("W8A16 per-channel", 8, "channel", None, 8),
               ("W8A8 dyn per-token", 8, "channel", "per_token", 8),
               ("W8A8 dyn per-tensor", 8, "channel", "per_tensor", 8),
               ("W8A8 static minmax", 8, "channel", "static_minmax", 8),
               ("W8A8 static p99.99", 8, "channel", "static_pct", 8),
               ("W8A8 LLM.int8()-style", 8, "channel", "llm_int8", 8),
               ("W4A16 g128 asym", 4, "group", None, 8),
               ("W8A4 dyn per-token", 8, "channel", "per_token", 4)]
    base = None
    for name, wb, g, amode, abits in configs:
        set_weights(wb, g)
        aq.detach()
        if amode:
            aq.attach(amode, abits)
        r = ql.perplexity(model, ids)
        base = base or r["ppl"]
        print(f"{name:26s} ppl={r['ppl']:10.3f}  ({100 * (r['ppl'] / base - 1):+.1f}%)")
        rows.append({"config": name, "ppl": r["ppl"]})
    aq.detach()
    set_weights(None, None)
    return rows


def part_d():
    print("\n== D. Weight-only kernels: 8192 x 8192 linear layer (128 MiB in FP16) ==")
    try:
        import bitsandbytes as bnb
    except ImportError:
        print("skipped: pip install bitsandbytes"); return []
    torch.manual_seed(0)
    n = 8192
    w = torch.randn(n, n, dtype=torch.float16) * 0.02
    fp16 = torch.nn.Linear(n, n, bias=False, dtype=torch.float16)
    fp16.weight.data.copy_(w)
    fp16 = fp16.cuda()
    nf4 = bnb.nn.Linear4bit(n, n, bias=False, compute_dtype=torch.float16, quant_type="nf4")
    nf4.weight = bnb.nn.Params4bit(w.clone(), requires_grad=False, quant_type="nf4")
    nf4 = nf4.cuda()
    i8 = bnb.nn.Linear8bitLt(n, n, bias=False, has_fp16_weights=False, threshold=6.0)
    i8.weight = bnb.nn.Int8Params(w.clone(), requires_grad=False, has_fp16_weights=False)
    i8 = i8.cuda()
    qs = nf4.weight.quant_state

    def naive(x):  # dequantize the whole matrix to FP16 in VRAM, then a normal matmul
        return x @ bnb.functional.dequantize_4bit(nf4.weight.data, qs).T

    rows = []
    kernels = (("FP16 cuBLAS", fp16, n * n * 2), ("bnb NF4 (Linear4bit)", nf4, n * n * 0.5),
               ("bnb LLM.int8() (Linear8bitLt)", i8, n * n), ("naive dequant NF4 -> FP16 matmul", naive, n * n * 0.5))
    xs = {m: torch.randn(m, n, dtype=torch.float16, device="cuda") for m in (1, 512)}
    with torch.no_grad(), timer():          # warm-up: cuBLAS heuristics, bnb kernel loading, GPU clocks ramp-up
        for _ in range(20):
            for _, f, _ in kernels:
                for x in xs.values():
                    f(x)
    print(f"{'kernel':34s} {'tokens':>6s} {'ms':>8s} {'eff. GB/s (weights)':>20s} {'TFLOP/s':>8s}")
    for m, x in xs.items():
        for name, f, wbytes in kernels:
            with torch.no_grad():
                reps = 50
                with timer() as t:
                    for _ in range(reps):
                        f(x)
            ms = t["s"] / reps * 1e3
            r = {"kernel": name, "tokens": m, "ms": ms, "weight_gbs": wbytes / (ms / 1e3) / 1e9,
                 "tflops": 2 * m * n * n / (ms / 1e3) / 1e12}
            rows.append(r)
            print(f"{name:34s} {m:6d} {ms:8.3f} {r['weight_gbs']:20.1f} {r['tflops']:8.2f}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ppl-tokens", type=int, default=4096)
    ap.add_argument("--calib-tokens", type=int, default=8192, help="calibration tokens (32 x 256 by default)")
    ap.add_argument("--skip-kernels", action="store_true")
    ap.add_argument("--kernels-only", action="store_true", help="run only part D")
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = ql.pick_device(args.device)
    if args.kernels_only:
        if dev != "cuda":
            sys.exit("part D needs a CUDA GPU (bitsandbytes kernels)")
        path = save_result("m05_activation_quant", {"kernels": part_d()}, {"part": "D only", "device": dev})
        return print(f"saved -> {path}")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(args.model)
    all_ids = ql.eval_ids(tok, CALIB_OFFSET + args.calib_tokens)
    calib_ids = all_ids[:, CALIB_OFFSET:]
    print(f"model={args.model} device={dev} calibration tokens={calib_ids.shape[1]}")
    calib = capture_inputs(model, calib_ids, LAYERS)
    evals = capture_inputs(model, all_ids[:, :2048], LAYERS)
    part_a(calib)
    b_rows = part_b(model, calib, evals)
    c_rows = part_c(model, tok, calib_ids, args.ppl_tokens)
    d_rows = [] if args.skip_kernels or dev != "cuda" else part_d()
    path = save_result("m05_activation_quant", {"layer_errors": b_rows, "perplexity": c_rows, "kernels": d_rows},
                       {"model": args.model, "device": dev, "calib_tokens": calib_ids.shape[1],
                        "ppl_tokens": args.ppl_tokens, "window": 512, "stride": 256})
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()

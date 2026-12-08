"""Look inside the blocks of a real model while it runs: the residual stream, how much each attention and MLP
sub-block changes it, what the norms do, and where the time goes.  Lessons 2.1 and 2.4.

Run (loads the model, so use the lab lock):
  python tools/gpu_lock_run.py python modules/02-transformer-architecture/code/block_anatomy.py
"""
from __future__ import annotations

import argparse
import sys

import torch

import llmlab
from llmlab.measure import timer

TEXT = ("The transformer block is the repeating unit of a large language model. Each block reads the residual "
        "stream, normalises it, mixes information between positions with attention, transforms every position "
        "with a feed-forward network, and adds both results back to the stream. ")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=llmlab.DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tokens", type=int, default=512, help="prompt length used for the timing part")
    args = ap.parse_args()
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        sys.exit("pip install transformers")
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    layers = model.model.layers
    n = len(layers)

    stats = {}

    def hook(name):
        def fn(mod, inp, out):
            stats[name] = ((inp[0] if inp else None), out[0] if isinstance(out, tuple) else out)
        return fn
    hs = []
    for i, layer in enumerate(layers):
        hs.append(layer.self_attn.register_forward_hook(hook(f"attn{i}")))
        hs.append(layer.mlp.register_forward_hook(hook(f"mlp{i}")))
        hs.append(layer.mlp.act_fn.register_forward_hook(hook(f"act{i}")))
        hs.append(layer.register_forward_pre_hook(lambda m, a, i=i: stats.__setitem__(f"in{i}", a[0])))
    ids = tok(TEXT, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        model(ids)
    for h in hs:
        h.remove()

    print(f"{args.model}, {ids.shape[1]} tokens, {dtype} on {device}")
    print("\n1. residual stream: RMS of x entering each block, and the relative size of each sub-block's update")
    print(f"{'layer':>5} {'RMS(x)':>9} {'max|x|':>9} {'|attn|/|x|':>11} {'|mlp|/|x|':>10}")
    for i in list(range(0, n, 3)) + [n - 1]:
        x = stats[f"in{i}"].float()[0, 1:]           # skip position 0: the first token's stream is atypical
        a = stats[f"attn{i}"][1].float()[0, 1:]
        m = stats[f"mlp{i}"][1].float()[0, 1:]
        r = lambda t: t.norm(dim=-1).mean().item()  # noqa: E731
        print(f"{i:5d} {x.pow(2).mean().sqrt():9.3f} {x.abs().max():9.1f} {r(a) / r(x):11.3f} {r(m) / r(x):10.3f}")
    x0 = stats["in0"].float()[0]
    print(f"position 0 (first token) RMS entering layer {n - 1}: {stats[f'in{n - 1}'].float()[0, 0].pow(2).mean().sqrt():.1f} "
          f"vs other positions {stats[f'in{n - 1}'].float()[0, 1:].pow(2).mean().sqrt():.1f}")

    print("\n2. what RMSNorm removes: per-token mean and scale of the stream entering layer 12")
    x = stats[f"in{n // 2}"].float()[0, 1:]
    print(f"   mean over channels: avg |mean| = {x.mean(-1).abs().mean():.4f};  RMS per token ranges "
          f"{x.pow(2).mean(-1).sqrt().min():.2f} .. {x.pow(2).mean(-1).sqrt().max():.2f}")
    ln = layers[n // 2].input_layernorm
    ours = ln.weight.float() * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + ln.variance_epsilon))
    print(f"   our RMSNorm vs the model's module (fp32 input): max |diff| = {(ours - ln(x)).abs().max():.2e}")
    print(f"   learned gamma of that norm: min {ln.weight.min():.3f}, median {ln.weight.float().median():.3f}, "
          f"max {ln.weight.max():.3f}")

    print("\n3. SwiGLU gate activations SiLU(W_gate x) in the MLP (all positions)")
    print(f"{'layer':>5} {'<0':>7} {'|.|<0.01':>9} {'min':>7} {'max':>8}")
    for i in (0, n // 2, n - 1):
        g = stats[f"act{i}"][1].float()
        print(f"{i:5d} {(g < 0).float().mean():7.1%} {(g.abs() < 0.01).float().mean():9.1%} {g.min():7.3f} {g.max():8.1f}")

    if device == "cuda":
        print(f"\n4. time split inside one block at a {args.tokens}-token prefill (layer 12, repeated 50x)")
        long_ids = tok(TEXT * 20, return_tensors="pt").input_ids[:, :args.tokens].to(device)
        cap = {}
        hk = layers[n // 2].register_forward_hook(lambda m, a, kw, o: cap.update(kw=kw, x=a[0] if a else kw["hidden_states"]),
                                                  with_kwargs=True)
        with torch.no_grad():
            model(long_ids)
        hk.remove()
        L = layers[n // 2]
        x, kw = cap["x"], cap["kw"]
        h = L.input_layernorm(x)
        parts = {"input RMSNorm": lambda: L.input_layernorm(x),
                 "attention (q,k,v,o + SDPA)": lambda: L.self_attn(h, position_embeddings=kw["position_embeddings"],
                                                                   attention_mask=kw.get("attention_mask")),
                 "MLP (SwiGLU)": lambda: L.mlp(h)}
        with torch.no_grad():
            for name, f in parts.items():
                for _ in range(5):
                    f()
                with timer() as t:
                    for _ in range(50):
                        f()
                print(f"   {name:28s} {t['s'] / 50 * 1e3:7.3f} ms")


if __name__ == "__main__":
    main()

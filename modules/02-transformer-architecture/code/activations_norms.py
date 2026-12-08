"""Activation functions, FFN variants, LayerNorm vs RMSNorm -- implemented from the formulas and checked
against PyTorch's built-ins.  Lessons 2.1 and 2.4.  CPU only, no model weights, < 5 s.

Run:  python activations_norms.py
"""
from __future__ import annotations

import argparse
import math
import time

import torch
import torch.nn.functional as F


# ---- activation functions, straight from their definitions ----------------------------------------
def relu(x):
    return torch.clamp(x, min=0)


def gelu_erf(x):                       # x * Phi(x), Phi = standard normal CDF  (Hendrycks & Gimpel 2016)
    return 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))


def gelu_tanh(x):                      # the tanh approximation used by GPT-2 ("gelu_new")
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def silu(x):                           # x * sigmoid(x), a.k.a. Swish-1  (used inside SwiGLU)
    return x * torch.sigmoid(x)


# ---- feed-forward networks ---------------------------------------------------------------------
def ffn_classic(x, w1, w2, act=gelu_erf):          # GPT-2 / BERT: W2 act(W1 x)
    return act(x @ w1.T) @ w2.T


def ffn_swiglu(x, w_gate, w_up, w_down):            # Llama / Qwen / Mistral: W_down (SiLU(W_gate x) * W_up x)
    return (silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T


# ---- normalisation --------------------------------------------------------------------------------
def layer_norm(x, gamma, beta, eps=1e-5):            # subtract mean, divide by std, scale + shift
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True, unbiased=False)
    return (x - mu) / torch.sqrt(var + eps) * gamma + beta


def rms_norm(x, gamma, eps=1e-6):                    # divide by root-mean-square only; no mean, no bias
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gamma


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    torch.manual_seed(0)
    xs = torch.tensor([-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0])
    print("1. activation values")
    print("      x " + " ".join(f"{v:7.2f}" for v in xs.tolist()))
    for name, f in [("ReLU", relu), ("GELU", gelu_erf), ("GELU~tanh", gelu_tanh), ("SiLU", silu)]:
        print(f"{name:>9} " + " ".join(f"{v:7.3f}" for v in f(xs).tolist()))
    x = torch.randn(10000)
    checks = {"relu": (relu(x), F.relu(x)), "gelu": (gelu_erf(x), F.gelu(x)),
              "gelu tanh": (gelu_tanh(x), F.gelu(x, approximate="tanh")), "silu": (silu(x), F.silu(x))}
    print("   max |ours - torch|: " + ", ".join(f"{k} {(a - b).abs().max():.1e}" for k, (a, b) in checks.items()))
    print(f"   minimum of SiLU = {silu(torch.linspace(-5, 0, 100001)).min():.4f} (at x ~ -1.28); "
          f"GELU min = {gelu_erf(torch.linspace(-5, 0, 100001)).min():.4f}")

    # 2. parameter / FLOP budget of FFN designs at Qwen2.5-0.5B's width
    D = 896
    print(f"\n2. FFN designs at hidden size D = {D} (params = FLOPs/2 per token)")
    designs = [("classic GELU, I = 4D", 2 * D * 4 * D), ("SwiGLU, I = 8D/3 (param-matched)", 3 * D * round(8 * D / 3)),
               ("SwiGLU, Qwen2.5-0.5B I = 4864", 3 * D * 4864)]
    for name, p in designs:
        print(f"   {name:34s} {p:>12,} params   {2 * p / 1e6:6.1f} MFLOP/token")

    # 3. SwiGLU FFN == a module built from nn.Linear, with Qwen's shapes
    I = 4864
    wg, wu, wd = (torch.randn(I, D) * 0.02, torch.randn(I, D) * 0.02, torch.randn(D, I) * 0.02)
    h = torch.randn(4, D)
    lin = lambda w: torch.nn.Linear(w.shape[1], w.shape[0], bias=False).requires_grad_(False)  # noqa: E731
    g, u, dn = lin(wg), lin(wu), lin(wd)
    g.weight.copy_(wg); u.weight.copy_(wu); dn.weight.copy_(wd)  # noqa: E702
    ref = dn(F.silu(g(h)) * u(h))
    print(f"\n3. SwiGLU from formula vs nn.Linear modules: max |diff| = {(ffn_swiglu(h, wg, wu, wd) - ref).abs().max():.1e}")

    # 4. LayerNorm vs RMSNorm
    x = torch.randn(8, D) * 3 + 0.5
    gamma, beta = torch.rand(D) + 0.5, torch.randn(D) * 0.1
    ln_ref = F.layer_norm(x, (D,), gamma, beta, 1e-5)
    rms_ref = torch.nn.RMSNorm(D, eps=1e-6)
    with torch.no_grad():
        rms_ref.weight.copy_(gamma)
    print(f"\n4. LayerNorm ours vs F.layer_norm: {(layer_norm(x, gamma, beta) - ln_ref).abs().max():.1e};  "
          f"RMSNorm ours vs nn.RMSNorm: {(rms_norm(x, gamma) - rms_ref(x)).abs().max():.1e}")
    xc = x - x.mean(-1, keepdim=True)
    print(f"   on zero-mean input they agree (beta=0): max |LN - RMS| = "
          f"{(layer_norm(xc, gamma, torch.zeros(D)) - rms_norm(xc, gamma, 1e-5)).abs().max():.1e}")
    big = torch.randn(4096, D)
    reps = 200
    for name, fn in [("LayerNorm", lambda: F.layer_norm(big, (D,), gamma, beta)),
                     ("RMSNorm", lambda: rms_ref(big))]:
        fn()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        print(f"   {name:9s} on [4096, {D}] fp32 CPU: {(time.perf_counter() - t0) / reps * 1e3:.3f} ms per call")
    print(f"   per-token parameter count: LayerNorm {2 * D} (gamma+beta), RMSNorm {D} (gamma)")


if __name__ == "__main__":
    main()

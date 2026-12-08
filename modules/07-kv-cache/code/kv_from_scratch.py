"""Lesson 7.1: a decoder-only transformer written from scratch (GQA + RoPE + RMSNorm + SwiGLU, the Qwen2/Llama
recipe), generating greedily WITHOUT a KV cache (re-run the whole sequence every step) and WITH a KV cache
(prefill once, then feed one token per step and append its K/V). Verifies identical tokens and measures speed.

Weights are random (seeded): the point is the mechanics and the cost, not the text. Self-contained: only torch.

    python modules/07-kv-cache/code/kv_from_scratch.py                       # auto device
    python modules/07-kv-cache/code/kv_from_scratch.py --device cpu --new-tokens 64
    python tools/gpu_lock_run.py python modules/07-kv-cache/code/kv_from_scratch.py --device cuda
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class TinyConfig:
    vocab: int = 4096
    hidden: int = 512
    layers: int = 8
    heads: int = 8
    kv_heads: int = 2          # GQA: 4 query heads share each K/V head
    ffn: int = 1408
    rope_theta: float = 10000.0
    max_len: int = 4096

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads


def init_params(cfg: TinyConfig, seed: int = 0, device="cpu", dtype=torch.float32) -> dict:
    g = torch.Generator().manual_seed(seed)

    def w(*shape):
        return (torch.randn(*shape, generator=g) / math.sqrt(shape[-1])).to(device, dtype)

    p = {"embed": w(cfg.vocab, cfg.hidden), "norm": torch.ones(cfg.hidden, device=device, dtype=dtype), "layers": []}
    kvd = cfg.kv_heads * cfg.head_dim
    for _ in range(cfg.layers):
        p["layers"].append({"ln1": torch.ones(cfg.hidden, device=device, dtype=dtype),
                            "wq": w(cfg.hidden, cfg.hidden), "wk": w(kvd, cfg.hidden), "wv": w(kvd, cfg.hidden),
                            "wo": w(cfg.hidden, cfg.hidden),
                            "ln2": torch.ones(cfg.hidden, device=device, dtype=dtype),
                            "gate": w(cfg.ffn, cfg.hidden), "up": w(cfg.ffn, cfg.hidden), "down": w(cfg.hidden, cfg.ffn)})
    return p


def rms_norm(x, weight, eps=1e-6):
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype) * weight


def rope(x, positions, theta):
    """Rotate pairs (x[..., :d/2], x[..., d/2:]) by position-dependent angles (the Llama/Qwen 'half' layout)."""
    d = x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    ang = positions[:, None].float() * inv[None, :]                       # [T, d/2]
    cos, sin = torch.cat([ang.cos()] * 2, -1).to(x.dtype), torch.cat([ang.sin()] * 2, -1).to(x.dtype)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def forward(p: dict, cfg: TinyConfig, ids: torch.Tensor, cache: list | None = None) -> torch.Tensor:
    """ids: [B, T] new tokens. cache: None (no caching) or a list with one [K, V] pair per layer that this call
    APPENDS to. K/V are stored after RoPE, shape [B, kv_heads, seq, head_dim]. Returns logits of the LAST token."""
    B, T = ids.shape
    past = 0 if not cache or cache[0] is None else cache[0][0].shape[2]
    pos = torch.arange(past, past + T, device=ids.device)
    x = p["embed"][ids]                                                   # [B, T, hidden]
    group = cfg.heads // cfg.kv_heads
    for i, L in enumerate(p["layers"]):
        h = rms_norm(x, L["ln1"])
        q = (h @ L["wq"].T).view(B, T, cfg.heads, cfg.head_dim).transpose(1, 2)
        k = (h @ L["wk"].T).view(B, T, cfg.kv_heads, cfg.head_dim).transpose(1, 2)
        v = (h @ L["wv"].T).view(B, T, cfg.kv_heads, cfg.head_dim).transpose(1, 2)
        q, k = rope(q, pos, cfg.rope_theta), rope(k, pos, cfg.rope_theta)
        if cache is not None:
            if cache[i] is not None:                                      # reuse past K/V, append the new ones
                k = torch.cat([cache[i][0], k], dim=2)
                v = torch.cat([cache[i][1], v], dim=2)
            cache[i] = [k, v]
        k = k.repeat_interleave(group, dim=1)                             # GQA: share each K/V head
        v = v.repeat_interleave(group, dim=1)
        # causal mask: new token t (absolute position past+t) may attend to keys 0..past+t
        S = k.shape[2]
        mask = torch.ones(T, S, dtype=torch.bool, device=ids.device).tril(diagonal=past)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + att.transpose(1, 2).reshape(B, T, cfg.hidden) @ L["wo"].T
        h = rms_norm(x, L["ln2"])
        x = x + (F.silu(h @ L["gate"].T) * (h @ L["up"].T)) @ L["down"].T
    x = rms_norm(x[:, -1], p["norm"])
    return x @ p["embed"].T                                               # tied lm_head, [B, vocab]


@torch.inference_mode()
def generate_no_cache(p, cfg, prompt: torch.Tensor, new_tokens: int):
    ids, logits_seen = prompt, []
    for _ in range(new_tokens):
        logits = forward(p, cfg, ids)                                     # whole sequence, every step
        logits_seen.append(logits)
        ids = torch.cat([ids, logits.argmax(-1, keepdim=True)], dim=1)
    return ids, torch.stack(logits_seen, 1)


@torch.inference_mode()
def generate_with_cache(p, cfg, prompt: torch.Tensor, new_tokens: int):
    cache = [None] * cfg.layers
    logits = forward(p, cfg, prompt, cache)                               # prefill: all prompt tokens at once
    ids, logits_seen = prompt, [logits]
    for step in range(new_tokens):
        nxt = logits.argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        if step == new_tokens - 1:
            break
        logits = forward(p, cfg, nxt, cache)                              # decode: ONE token, past K/V reused
        logits_seen.append(logits)
    return ids, torch.stack(logits_seen, 1), cache


def cache_bytes(cache) -> int:
    return sum(t.numel() * t.element_size() for kv in cache if kv for t in kv)


def matmul_flops(cfg: TinyConfig, prompt: int, new: int, cached: bool) -> float:
    """Multiply-add FLOPs (2 per MAC) of the weight matmuls + attention scores, for the whole generation."""
    kvd = cfg.kv_heads * cfg.head_dim
    per_tok = 2 * cfg.layers * (2 * cfg.hidden * cfg.hidden + 2 * cfg.hidden * kvd + 3 * cfg.hidden * cfg.ffn)
    per_tok += 2 * cfg.vocab * cfg.hidden / max(1, prompt)  # only last-token logits; negligible here
    attn = lambda q_len, k_len: 2 * 2 * cfg.layers * cfg.heads * cfg.head_dim * q_len * k_len  # QK^T and PV
    if cached:
        total = prompt * per_tok + attn(prompt, prompt) / 2
        total += sum(per_tok + attn(1, prompt + t) for t in range(1, new))
    else:
        total = sum((prompt + t) * per_tok + attn(prompt + t, prompt + t) / 2 for t in range(new))
    return total


def pick_device(name: str) -> str:
    if name != "auto":
        if name == "cuda" and not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"


def timed(fn, device):
    if device == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return out, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--new-tokens", type=int, nargs="+", default=[32, 128, 512])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=512, help="model width (heads = hidden / 64)")
    ap.add_argument("--layers", type=int, default=8)
    a = ap.parse_args()
    dev, dtype = pick_device(a.device), getattr(torch, a.dtype)
    heads = a.hidden // 64
    cfg = TinyConfig(hidden=a.hidden, layers=a.layers, heads=heads, kv_heads=max(1, heads // 4),
                     ffn=int(a.hidden * 2.75) // 64 * 64)
    p = init_params(cfg, a.seed, dev, dtype)
    prompt = torch.randint(0, cfg.vocab, (1, a.prompt_len), generator=torch.Generator().manual_seed(a.seed)).to(dev)
    nparams = sum(t.numel() for L in p["layers"] for t in L.values()) + p["embed"].numel()
    print(f"device={dev} dtype={a.dtype}  model: {cfg.layers} layers, hidden {cfg.hidden}, {cfg.heads} heads / "
          f"{cfg.kv_heads} KV heads, {nparams / 1e6:.1f}M params, prompt {a.prompt_len} tokens")
    generate_with_cache(p, cfg, prompt, 4)  # warm-up (kernel selection, allocator)
    generate_no_cache(p, cfg, prompt, 4)
    print(f"{'new':>5} | {'no cache s':>10} {'cache s':>8} {'speedup':>7} | {'FLOP ratio':>10} | "
          f"{'same tokens':>11} {'max |dlogit|':>12} | {'KV bytes':>9}")
    for n in a.new_tokens:
        (ids_a, log_a), t_a = timed(lambda: generate_no_cache(p, cfg, prompt, n), dev)
        (ids_b, log_b, cache), t_b = timed(lambda: generate_with_cache(p, cfg, prompt, n), dev)
        same = torch.equal(ids_a, ids_b)
        diff = (log_a.float() - log_b.float()).abs().max().item()
        ratio = matmul_flops(cfg, a.prompt_len, n, False) / matmul_flops(cfg, a.prompt_len, n, True)
        print(f"{n:>5} | {t_a:10.3f} {t_b:8.3f} {t_a / t_b:6.1f}x | {ratio:9.1f}x | {str(same):>11} {diff:12.2e} | "
              f"{cache_bytes(cache):>9,}")
    per_tok = 2 * cfg.layers * cfg.kv_heads * cfg.head_dim * torch.finfo(dtype).bits // 8
    print(f"\nKV bytes per token = 2 x {cfg.layers} layers x {cfg.kv_heads} kv_heads x {cfg.head_dim} head_dim x "
          f"{torch.finfo(dtype).bits // 8} bytes = {per_tok:,}")


if __name__ == "__main__":
    main()

"""Scaled dot-product attention, causal masking, and MHA / MQA / GQA from scratch, with every tensor shape
written next to the line that produces it.  Lessons 2.2 and 2.3.

Shape letters:
  B = batch size            T = query length (new tokens)      S = key/value length (cached + new tokens)
  D = hidden size (d_model) H = query heads                    H_kv = key/value heads    d = head_dim = D / H
  G = H / H_kv = query heads sharing one K/V head  (MHA: H_kv = H, G = 1;  MQA: H_kv = 1;  GQA: in between)

Run `python attention.py` to check our attention against torch.nn.functional.scaled_dot_product_attention,
verify that a causal model's past outputs do not depend on future tokens, and verify GQA == MHA with
duplicated K/V heads.
"""
from __future__ import annotations

import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_mask(T: int, S: int, device=None) -> torch.Tensor:
    """Boolean [T, S] mask, True = may attend. Query i (absolute position S-T+i) sees keys 0..S-T+i.
    With S == T this is the lower-triangular matrix; with a KV cache (S > T) the new rows see all the past."""
    q_pos = torch.arange(S - T, S, device=device)[:, None]   # [T, 1] absolute positions of the queries
    k_pos = torch.arange(S, device=device)[None, :]          # [1, S]
    return k_pos <= q_pos                                    # [T, S]


def attention(q, k, v, mask=None, return_weights=False):
    """softmax(q k^T / sqrt(d) + mask) v.
    q: [B, H, T, d]   k: [B, H, S, d]   v: [B, H, S, d]   mask: [T, S] bool (True = keep) or None
    returns out [B, H, T, d] (and weights [B, H, T, S])"""
    d = q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)          # [B, H, T, S]  one score per (query, key) pair
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))    # forbidden pairs -> exp(-inf) = 0 after softmax
    weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)  # [B, H, T, S]  each row sums to 1
    out = weights @ v                                        # [B, H, T, d]  weighted average of value vectors
    return (out, weights) if return_weights else out


def repeat_kv(x: torch.Tensor, groups: int) -> torch.Tensor:
    """[B, H_kv, S, d] -> [B, H_kv*G, S, d]: each K/V head is shared by G consecutive query heads."""
    if groups == 1:
        return x
    B, H_kv, S, d = x.shape
    return x[:, :, None].expand(B, H_kv, groups, S, d).reshape(B, H_kv * groups, S, d)


class GroupedQueryAttention(nn.Module):
    """One module covers MHA (n_kv_heads == n_heads), GQA (1 < n_kv_heads < n_heads) and MQA (n_kv_heads == 1)."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, qkv_bias: bool = False):
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.H, self.H_kv, self.d = n_heads, n_kv_heads, d_model // n_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.d, bias=qkv_bias)        # D -> H*d
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d, bias=qkv_bias)     # D -> H_kv*d  (smaller in GQA)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d, bias=qkv_bias)     # D -> H_kv*d
        self.o_proj = nn.Linear(n_heads * self.d, d_model, bias=False)           # H*d -> D

    def forward(self, x, past_kv=None):
        """x: [B, T, D]; past_kv: optional (k, v) each [B, H_kv, S_past, d]. Returns out [B, T, D], (k, v)."""
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.H, self.d).transpose(1, 2)       # [B, H, T, d]
        k = self.k_proj(x).view(B, T, self.H_kv, self.d).transpose(1, 2)    # [B, H_kv, T, d]
        v = self.v_proj(x).view(B, T, self.H_kv, self.d).transpose(1, 2)    # [B, H_kv, T, d]
        if past_kv is not None:                                              # decode step: append to the cache
            k = torch.cat([past_kv[0], k], dim=2)                            # [B, H_kv, S, d]
            v = torch.cat([past_kv[1], v], dim=2)
        S = k.shape[2]
        G = self.H // self.H_kv
        out = attention(q, repeat_kv(k, G), repeat_kv(v, G), causal_mask(T, S, x.device))  # [B, H, T, d]
        out = out.transpose(1, 2).reshape(B, T, self.H * self.d)            # [B, T, H*d] concatenate heads
        return self.o_proj(out), (k, v)                                      # [B, T, D]; cache holds H_kv heads


def _checks():
    torch.manual_seed(0)
    B, H, T, d = 2, 4, 6, 16
    q, k, v = (torch.randn(B, H, T, d) for _ in range(3))
    ours, w = attention(q, k, v, causal_mask(T, T), return_weights=True)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    print(f"1. ours vs F.scaled_dot_product_attention(is_causal=True): max |diff| = {(ours - ref).abs().max():.2e}")
    print("   causal attention weights of head 0, batch 0 (rows = queries, cols = keys):")
    for row in w[0, 0]:
        print("   " + " ".join(f"{x:.2f}" for x in row.tolist()))

    # 2. causality: changing the LAST token must not change outputs at earlier positions
    gqa = GroupedQueryAttention(d_model=64, n_heads=8, n_kv_heads=2).eval()
    x = torch.randn(1, 10, 64)
    x2 = x.clone()
    x2[0, -1] += 5.0
    o1, _ = gqa(x)
    o2, _ = gqa(x2)
    print(f"2. edit last token -> change at positions 0..8: {(o1[0, :-1] - o2[0, :-1]).abs().max():.2e}, "
          f"at position 9: {(o1[0, -1] - o2[0, -1]).abs().max():.2f}")

    # 3. prefill all at once == prefill 7 tokens then decode 3 one by one with a KV cache
    o_full, _ = gqa(x)
    o_pre, cache = gqa(x[:, :7])
    outs = [o_pre]
    for t in range(7, 10):
        o_t, cache = gqa(x[:, t:t + 1], past_kv=cache)
        outs.append(o_t)
    print(f"3. full forward vs prefill+3 cached decode steps: max |diff| = "
          f"{(o_full - torch.cat(outs, 1)).abs().max():.2e}; cache k shape {tuple(cache[0].shape)}")

    # 4. GQA is MHA whose K/V projections are duplicated across each group of query heads
    mha = GroupedQueryAttention(64, 8, 8).eval()
    with torch.no_grad():
        mha.q_proj.weight.copy_(gqa.q_proj.weight)
        mha.o_proj.weight.copy_(gqa.o_proj.weight)
        for name in ("k_proj", "v_proj"):
            w_small = getattr(gqa, name).weight.view(2, 8, 64)                 # [H_kv, d, D]
            getattr(mha, name).weight.copy_(w_small.repeat_interleave(4, 0).reshape(64, 64))
    print(f"4. GQA(8 q heads, 2 kv heads) vs MHA with duplicated K/V weights: max |diff| = "
          f"{(gqa(x)[0] - mha(x)[0]).abs().max():.2e}")
    for name, m in (("MHA", mha), ("GQA", gqa), ("MQA", GroupedQueryAttention(64, 8, 1))):
        print(f"   {name}: {sum(p.numel() for p in m.parameters()):,} params, "
              f"KV cache per token = {2 * m.H_kv * m.d} values")
    print("all attention checks passed" if (ours - ref).abs().max() < 1e-5 else "MISMATCH")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    _checks()

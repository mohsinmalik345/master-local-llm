"""Rotary position embeddings (RoPE) from scratch, checked against Hugging Face, plus the context-extension
variants (position interpolation, NTK-aware, YaRN).  Lesson 2.5.

No model weights are loaded (CPU, < 5 s).  Run:  python rope.py
"""
from __future__ import annotations

import argparse
import math

import torch


def inv_frequencies(head_dim: int, theta: float = 10000.0) -> torch.Tensor:
    """omega_i = theta^(-2i/d), i = 0 .. d/2-1. Pair i rotates by angle position * omega_i."""
    return 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)


def rope_pairs(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Textbook RoPE: rotate each ADJACENT pair (x[2i], x[2i+1]) by angle pos * omega_i.
    x: [..., T, d]   positions: [T]   returns [..., T, d]"""
    ang = positions[:, None].double() * inv_freq[None, :]          # [T, d/2]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]                              # even / odd coordinates, [..., T, d/2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin                             # 2-D rotation matrix applied per pair
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


def rope_half(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Hugging Face / Llama / Qwen layout: pair coordinate i with i + d/2 ("rotate_half").
    Same math as rope_pairs, different assignment of coordinates to pairs."""
    ang = positions[:, None].double() * inv_freq[None, :]          # [T, d/2]
    cos = torch.cat([ang.cos(), ang.cos()], -1).to(x.dtype)         # [T, d]
    sin = torch.cat([ang.sin(), ang.sin()], -1).to(x.dtype)
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], -1)        # rotate_half(x)
    return x * cos + rotated * sin


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    torch.manual_seed(0)
    d, theta = 64, 1_000_000.0                                      # Qwen2.5-0.5B: head_dim 64, rope_theta 1e6
    inv = inv_frequencies(d, theta)

    # 1. Matches transformers' implementation (apply_rotary_pos_emb from the installed Qwen2 code)
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    q, k = torch.randn(1, 1, 12, d, dtype=torch.float64), torch.randn(1, 1, 12, d, dtype=torch.float64)
    pos = torch.arange(12)
    ang = pos[:, None].double() * inv[None, :]
    cos, sin = torch.cat([ang.cos(), ang.cos()], -1)[None], torch.cat([ang.sin(), ang.sin()], -1)[None]
    hf_q, _ = apply_rotary_pos_emb(q, k, cos, sin)
    print(f"1. rope_half vs transformers apply_rotary_pos_emb: max |diff| = {(rope_half(q, pos, inv) - hf_q).abs().max():.1e}")

    # 2. Rotation preserves vector length (no information is added to or removed from the magnitudes)
    print(f"2. |q| before {q.norm(dim=-1)[0, 0, 5]:.6f}, after rotation {rope_half(q, pos, inv).norm(dim=-1)[0, 0, 5]:.6f}")

    # 3. The relative-position property: <R_m q, R_n k> depends only on m - n
    qv, kv = torch.randn(d, dtype=torch.float64), torch.randn(d, dtype=torch.float64)

    def score(m, n):
        return float(rope_half(qv[None], torch.tensor([m]), inv)[0] @ rope_half(kv[None], torch.tensor([n]), inv)[0])
    print(f"3. score(m=5, n=2) = {score(5, 2):.6f}   score(m=1005, n=1002) = {score(1005, 1002):.6f}   "
          f"score(m=105, n=2) = {score(105, 2):.6f}")

    # 4. Pair layouts differ only by a fixed permutation of coordinates
    perm = torch.cat([torch.arange(0, d, 2), torch.arange(1, d, 2)])  # adjacent-pair layout -> half layout
    a = rope_pairs(qv[None], pos[:1] + 7, inv)[0][perm]
    b = rope_half(qv[perm][None], pos[:1] + 7, inv)[0]
    print(f"4. rope_pairs and rope_half agree up to a permutation: max |diff| = {(a - b).abs().max():.1e}")

    # 5. Frequencies: wavelengths 2*pi/omega_i span from ~6 tokens to millions of tokens
    wl = 2 * math.pi / inv
    print(f"\n5. head_dim {d}, theta {theta:g}: wavelength (tokens per full turn) of selected pairs")
    for i in (0, 1, 4, 8, 16, 24, 28, 31):
        print(f"   pair {i:2d}: omega = {inv[i]:.3e} rad/token, wavelength = {wl[i]:14,.1f} tokens")
    for th in (10_000.0, 500_000.0, 1_000_000.0):
        print(f"   theta {th:>9,.0f}: longest wavelength {2 * math.pi / inv_frequencies(d, th)[-1]:>14,.0f} tokens")

    # 6. Context extension: how each method changes the frequencies (factor s = 4: 32K -> 128K)
    s, L = 4.0, 32768
    pi = inv / s                                                    # position interpolation: squeeze all positions
    ntk = inv_frequencies(d, theta * s ** (d / (d - 2)))            # NTK-aware: raise the base instead
    print(f"\n6. extending {L} -> {int(s * L)} tokens (s = {s:g}): new omega / old omega per pair")
    print("   pair   PI (linear)   NTK-aware   YaRN (transformers)")
    yarn = None
    try:
        from transformers import Qwen2Config
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
        cfg = Qwen2Config(hidden_size=896, num_attention_heads=14, max_position_embeddings=int(s * L),
                          rope_parameters={"rope_type": "yarn", "rope_theta": theta, "factor": s,
                                           "original_max_position_embeddings": L})
        yarn, attn_factor = ROPE_INIT_FUNCTIONS["yarn"](cfg, "cpu")
        lin_cfg = Qwen2Config(hidden_size=896, num_attention_heads=14,
                              rope_parameters={"rope_type": "linear", "rope_theta": theta, "factor": s})
        hf_pi, _ = ROPE_INIT_FUNCTIONS["linear"](lin_cfg, "cpu")
        print(f"   (our PI vs transformers 'linear': max |diff| = {(pi - hf_pi.double()).abs().max():.1e}; "
              f"YaRN attention_factor = {attn_factor:.4f})")
    except Exception as e:  # shortcut: the transformers rope API changes between versions; the table still prints
        print(f"   (YaRN column skipped: {type(e).__name__}: {e})")
    for i in (0, 4, 8, 12, 16, 20, 24, 28, 31):
        y = f"{float(yarn[i]) / float(inv[i]):10.3f}" if yarn is not None else "       n/a"
        print(f"   {i:4d}   {pi[i] / inv[i]:11.3f}   {ntk[i] / inv[i]:9.3f}   {y}")


if __name__ == "__main__":
    main()

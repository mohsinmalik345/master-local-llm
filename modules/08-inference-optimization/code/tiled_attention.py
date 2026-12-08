"""Lesson 8.1 -- FlashAttention's algorithm in plain PyTorch: tiling + online softmax.

Proves that tiled attention with an online (running) softmax gives the same result as naive attention,
while never materialising the N x N score matrix. This is an *algorithm* demo: it is slower than the
fused CUDA kernel because each tile is a separate PyTorch op (the real speed-up comes from keeping tiles in
on-chip SRAM inside ONE kernel). What it reproduces exactly is the arithmetic and the memory footprint.

Run:
    python modules/08-inference-optimization/code/tiled_attention.py
    python modules/08-inference-optimization/code/tiled_attention.py --seq 4096 --device cuda   (via gpu_lock_run)
"""
from __future__ import annotations

import argparse
import math

import torch
import torch.nn.functional as F


def naive_attention(q, k, v, causal: bool = False):
    """softmax(Q K^T / sqrt(d)) V with the full score matrix materialised. q,k,v: [B, H, N, d]."""
    d = q.shape[-1]
    s = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(d)          # [B, H, Nq, Nk] -- the O(N^2) tensor
    if causal:
        nq, nk = s.shape[-2], s.shape[-1]
        mask = torch.ones(nq, nk, dtype=torch.bool, device=q.device).tril(diagonal=nk - nq)
        s = s.masked_fill(~mask, float("-inf"))
    p = torch.softmax(s, dim=-1)
    return (p @ v.float()).to(q.dtype)


def tiled_attention(q, k, v, causal: bool = False, block_q: int = 64, block_k: int = 64):
    """FlashAttention forward (Dao et al. 2022, Alg. 1, with the FA2 loop order: outer loop over query blocks).

    For each query block we stream over key/value blocks and keep three running statistics per query row:
      m   running max of the scores seen so far        (for numerical stability)
      l   running sum of exp(score - m)                 (softmax denominator)
      acc running sum of exp(score - m) * V            (un-normalised output)
    When a new block raises the max from m_old to m_new, old sums are rescaled by exp(m_old - m_new).
    Peak extra memory is one [block_q, block_k] tile, independent of N.
    """
    B, H, Nq, d = q.shape
    Nk = k.shape[-2]
    scale = 1.0 / math.sqrt(d)
    out = torch.empty_like(q)
    offset = Nk - Nq  # causal alignment when Nq < Nk (decode / chunked prefill)
    for qs in range(0, Nq, block_q):
        qe = min(qs + block_q, Nq)
        qb = q[:, :, qs:qe].float() * scale
        m = torch.full((B, H, qe - qs, 1), float("-inf"), device=q.device)
        l = torch.zeros((B, H, qe - qs, 1), device=q.device)
        acc = torch.zeros((B, H, qe - qs, d), device=q.device)
        k_stop = min(Nk, qe + offset) if causal else Nk   # skip blocks entirely above the diagonal
        for ks in range(0, k_stop, block_k):
            ke = min(ks + block_k, Nk)
            s = qb @ k[:, :, ks:ke].float().transpose(-1, -2)               # [B, H, bq, bk] tile only
            if causal:
                qi = torch.arange(qs, qe, device=q.device)[:, None] + offset
                ki = torch.arange(ks, ke, device=q.device)[None, :]
                s = s.masked_fill(ki > qi, float("-inf"))
            m_new = torch.maximum(m, s.amax(dim=-1, keepdim=True))
            p = torch.exp(s - m_new)
            alpha = torch.exp(m - m_new)                                     # rescale factor for old stats
            l = alpha * l + p.sum(dim=-1, keepdim=True)
            acc = alpha * acc + p @ v[:, :, ks:ke].float()
            m = m_new
        out[:, :, qs:qe] = (acc / l).to(q.dtype)
    return out


def online_softmax_1d(x: torch.Tensor, chunk: int = 4) -> torch.Tensor:
    """Softmax of a vector computed in ONE streaming pass over chunks (the trick in its smallest form)."""
    m, l = float("-inf"), 0.0
    for i in range(0, x.numel(), chunk):
        c = x[i:i + chunk]
        m_new = max(m, c.max().item())
        l = l * math.exp(m - m_new) + torch.exp(c - m_new).sum().item()
        m = m_new
    return torch.exp(x - m) / l


def hbm_bytes(n: int, d: int, heads: int, elem: int = 2, block_q: int = 64) -> dict:
    """Approximate off-chip (HBM/VRAM) traffic for one attention forward, per batch element.
    naive : read Q,K,V; write S; read S; write P; read P; write O   (S, P are heads x n x n)
    tiled : read Q once, read K,V once per query block, write O once (Dao et al. 2022, Thm. 2 order)."""
    qkv_o = 4 * heads * n * d * elem
    naive = qkv_o + 4 * heads * n * n * elem
    tiled = heads * n * d * elem * (2 + 2 * math.ceil(n / block_q))
    return {"naive_bytes": naive, "tiled_bytes": tiled, "score_matrix_bytes": heads * n * n * elem}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--heads", type=int, default=14, help="14 = Qwen2.5-0.5B query heads")
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    dtype = getattr(torch, args.dtype)
    if args.device == "cpu" and dtype == torch.float16:
        dtype = torch.float32  # half matmul on CPU is slow/unsupported on some builds

    x = torch.tensor([3.0, 1.0, -2.0, 8.0, 0.5, 7.0, -1.0, 2.0, 4.0])
    print(f"online softmax == softmax (1-D toy): {torch.allclose(online_softmax_1d(x, 4), torch.softmax(x, 0))}")

    torch.manual_seed(0)
    shape = (1, args.heads, args.seq, args.head_dim)
    q, k, v = (torch.randn(shape, device=args.device, dtype=dtype) for _ in range(3))
    print(f"device={args.device} dtype={dtype} shape [B,H,N,d]={list(shape)} block={args.block}")
    for causal in (False, True):
        ref = naive_attention(q, k, v, causal)
        til = tiled_attention(q, k, v, causal, args.block, args.block)
        sd = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        print(f"causal={causal!s:5}  max|tiled-naive|={(til.float() - ref.float()).abs().max().item():.2e}"
              f"  max|sdpa-naive|={(sd.float() - ref.float()).abs().max().item():.2e}")

    # rectangular case: 1 new query attending to N cached keys (a decode step)
    qd = q[:, :, -1:]
    e = (tiled_attention(qd, k, v, True) - naive_attention(qd, k, v, True)).float().abs().max().item()
    print(f"decode step (Nq=1, Nk={args.seq}) max|tiled-naive|={e:.2e}")

    if args.device == "cuda":
        for name, fn in (("naive", naive_attention), ("tiled", tiled_attention)):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            fn(q, k, v, True)
            torch.cuda.synchronize()
            print(f"peak extra memory {name:5}: {(torch.cuda.max_memory_allocated() - base) / 2**20:8.1f} MiB")

    t = hbm_bytes(args.seq, args.head_dim, args.heads, 2, args.block)
    print(f"HBM traffic model (fp16, per sequence): naive {t['naive_bytes'] / 2**20:.1f} MiB, "
          f"tiled {t['tiled_bytes'] / 2**20:.1f} MiB, score matrix alone {t['score_matrix_bytes'] / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()

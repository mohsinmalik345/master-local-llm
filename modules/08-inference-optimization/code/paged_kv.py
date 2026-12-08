"""Lesson 8.2 -- A PagedAttention-style KV cache in ~120 lines: block pool, block tables, prefix sharing.

What it shows (CPU, no model):
  1. KV memory is a pool of fixed-size blocks; each sequence owns a *block table* (logical -> physical block).
  2. Attention over a paged cache (gather by block table) equals attention over a contiguous cache.
  3. Waste: paged allocation wastes < 1 block per sequence; contiguous max-length reservation wastes the rest.
  4. Prefix caching: sequences with the same prompt prefix share full blocks (reference counts, hash per block).

Run:
    python modules/08-inference-optimization/code/paged_kv.py
"""
from __future__ import annotations

import argparse
import math
import random

import torch


class BlockPool:
    def __init__(self, num_blocks: int, block_size: int, kv_heads: int, head_dim: int, dtype=torch.float32):
        self.block_size = block_size
        # one K pool and one V pool: [num_blocks, block_size, kv_heads, head_dim] (vLLM uses a similar layout)
        self.k = torch.zeros(num_blocks, block_size, kv_heads, head_dim, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.free = list(range(num_blocks - 1, -1, -1))
        self.ref = [0] * num_blocks
        self.prefix_index: dict[int, int] = {}   # hash(all tokens up to the end of this full block) -> block id

    def alloc(self) -> int:
        if not self.free:
            raise MemoryError("KV pool exhausted -> a real engine would preempt or queue the request")
        b = self.free.pop()
        self.ref[b] = 1
        return b

    def release(self, b: int):
        self.ref[b] -= 1
        if self.ref[b] == 0:
            self.prefix_index = {h: x for h, x in self.prefix_index.items() if x != b}
            self.free.append(b)


class Sequence:
    def __init__(self, pool: BlockPool):
        self.pool, self.table, self.tokens = pool, [], []

    def append(self, token: int, k: torch.Tensor, v: torch.Tensor):
        """Store one token's K/V ([kv_heads, head_dim]); allocate a new block only when the last one is full."""
        bs = self.pool.block_size
        pos = len(self.tokens)
        if pos % bs == 0:
            self.table.append(self.pool.alloc())
        b = self.table[-1]
        if self.pool.ref[b] > 1:
            raise RuntimeError("writing into a shared block; copy-on-write needed")
        self.pool.k[b, pos % bs], self.pool.v[b, pos % bs] = k, v
        self.tokens.append(token)
        if len(self.tokens) % bs == 0:   # block just became full -> publish it for prefix reuse
            self.pool.prefix_index.setdefault(hash(tuple(self.tokens)), b)

    def adopt_prefix(self, prompt: list[int]) -> int:
        """Reuse cached full blocks whose token prefix matches; returns how many tokens were reused."""
        bs, reused = self.pool.block_size, 0
        for end in range(bs, len(prompt) + 1, bs):
            b = self.pool.prefix_index.get(hash(tuple(prompt[:end])))
            if b is None:
                break
            self.pool.ref[b] += 1
            self.table.append(b)
            self.tokens = list(prompt[:end])
            reused = end
        return reused

    def gather(self):
        """Materialise contiguous K, V ([n, kv_heads, head_dim]) through the block table (what a paged kernel
        does on the fly, tile by tile, without the copy)."""
        n = len(self.tokens)
        idx = torch.tensor(self.table)
        k = self.pool.k[idx].flatten(0, 1)[:n]
        v = self.pool.v[idx].flatten(0, 1)[:n]
        return k, v

    def free(self):
        for b in self.table:
            self.pool.release(b)
        self.table, self.tokens = [], []


def attend(q, k, v):
    """q: [heads, d]; k,v: [n, kv_heads, d] with GQA head sharing."""
    rep = q.shape[0] // k.shape[1]
    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    s = torch.einsum("hd,nhd->hn", q, k) / math.sqrt(q.shape[-1])
    return torch.einsum("hn,nhd->hd", s.softmax(-1), v)


def waste_report(lengths: list[int], block: int, max_len: int) -> dict:
    used = sum(lengths)
    paged = sum(math.ceil(n / block) * block for n in lengths)
    contiguous = len(lengths) * max_len
    return {"tokens": used, "paged_slots": paged, "contiguous_slots": contiguous,
            "paged_waste_pct": 100 * (paged - used) / paged, "contiguous_waste_pct": 100 * (contiguous - used) / contiguous}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--block", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--heads", type=int, default=14)
    ap.add_argument("--head-dim", type=int, default=64)
    args = ap.parse_args()
    torch.manual_seed(0)
    pool = BlockPool(256, args.block, args.kv_heads, args.head_dim)

    # 1) paged == contiguous
    seq, ks, vs = Sequence(pool), [], []
    for t in range(100):
        k, v = torch.randn(args.kv_heads, args.head_dim), torch.randn(args.kv_heads, args.head_dim)
        seq.append(t, k, v)
        ks.append(k)
        vs.append(v)
    q = torch.randn(args.heads, args.head_dim)
    pk, pv = seq.gather()
    diff = (attend(q, pk, pv) - attend(q, torch.stack(ks), torch.stack(vs))).abs().max().item()
    print(f"100 tokens -> block table {seq.table} ({len(seq.table)} blocks of {args.block}); "
          f"max|paged-contiguous| = {diff:.1e}")

    # 2) waste
    rng = random.Random(0)
    lengths = [rng.randint(50, 1500) for _ in range(32)]
    w = waste_report(lengths, args.block, 2048)
    print(f"32 live sequences, {w['tokens']} tokens: paged uses {w['paged_slots']} slots "
          f"({w['paged_waste_pct']:.1f}% waste), contiguous max_len=2048 reservation uses {w['contiguous_slots']} "
          f"({w['contiguous_waste_pct']:.1f}% waste)")

    # 3) prefix sharing: two requests with the same 64-token system prompt
    system = list(range(1000, 1064))
    a = Sequence(pool)
    for t in system + [1, 2, 3]:
        a.append(t, torch.randn(args.kv_heads, args.head_dim), torch.randn(args.kv_heads, args.head_dim))
    free_before = len(pool.free)
    b = Sequence(pool)
    reused = b.adopt_prefix(system + [7, 8, 9])
    for t in [7, 8, 9]:
        b.append(t, torch.randn(args.kv_heads, args.head_dim), torch.randn(args.kv_heads, args.head_dim))
    print(f"prefix cache: request B reused {reused} of {len(system) + 3} prompt tokens "
          f"(shared blocks {b.table[:-1]}), allocated only {free_before - len(pool.free)} new block(s)")
    a.free()
    print(f"after A finishes, shared blocks survive with refcount {[pool.ref[x] for x in b.table[:-1]]}")


if __name__ == "__main__":
    main()

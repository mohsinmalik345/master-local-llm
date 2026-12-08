"""Lesson 7.3: a toy PAGED KV-cache manager -- the bookkeeping behind vLLM's PagedAttention, without the GPU kernels.

The GPU memory for K/V is cut into fixed-size BLOCKS (e.g. 16 tokens each). Each sequence owns a BLOCK TABLE: a list
of physical block ids, like a page table in an operating system. Token position p of a sequence lives in physical
block table[p // block_size] at offset p % block_size. Blocks are allocated on demand, so a sequence wastes at most
one partially filled block, instead of reserving max_len tokens up front.

Implemented here:
  * on-demand allocation from a free list, release on finish
  * fork() for parallel sampling / beam search: children SHARE the parent's blocks (reference counts)
  * copy-on-write: appending into a shared, partially filled block first copies it
  * prefix caching (vLLM's automatic prefix caching idea): a FULL block is identified by a hash of its tokens and of
    all tokens before it; a new request whose prompt starts with the same tokens reuses those blocks (no prefill
    compute, no new memory). Unreferenced cached blocks stay resident and are evicted LRU when memory runs out.

Run the simulation (CPU only, no model):
    python modules/07-kv-cache/code/paged_kv.py
"""
from __future__ import annotations

import argparse
import random
from collections import OrderedDict
from dataclasses import dataclass, field


class OutOfBlocks(RuntimeError):
    pass


@dataclass
class Sequence:
    block_table: list[int] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)


class PagedKVCache:
    def __init__(self, num_blocks: int, block_size: int = 16, prefix_caching: bool = False):
        self.block_size = block_size
        self.free: list[int] = list(range(num_blocks - 1, -1, -1))  # stack; pop() gives block 0 first
        self.ref = [0] * num_blocks
        self.prefix_caching = prefix_caching
        self.hash_to_block: dict[int, int] = {}
        self.block_hash: dict[int, int] = {}
        self.evictable: OrderedDict[int, None] = OrderedDict()      # cached blocks with ref == 0, LRU order
        self.seqs: dict[str, Sequence] = {}
        self.copies = 0                                              # copy-on-write block copies performed
        self.prefix_hit_tokens = 0

    # ---------- physical blocks ----------
    def _allocate(self) -> int:
        if self.free:
            b = self.free.pop()
        elif self.evictable:                                         # evict least recently used cached block
            b, _ = self.evictable.popitem(last=False)
            del self.hash_to_block[self.block_hash.pop(b)]
        else:
            raise OutOfBlocks("no free KV blocks: preempt or queue the request")
        self.ref[b] = 1
        return b

    def _incref(self, b: int) -> None:
        if self.ref[b] == 0:
            self.evictable.pop(b, None)
        self.ref[b] += 1

    def _decref(self, b: int) -> None:
        self.ref[b] -= 1
        if self.ref[b] == 0:
            if b in self.block_hash:                                 # keep its contents for future prefix hits
                self.evictable[b] = None
            else:
                self.free.append(b)

    # ---------- sequences ----------
    def _chain_hash(self, tokens: list[int], n_blocks: int) -> list[int]:
        hashes, h = [], 0
        for i in range(n_blocks):
            h = hash((h, tuple(tokens[i * self.block_size:(i + 1) * self.block_size])))
            hashes.append(h)
        return hashes

    def add_sequence(self, seq_id: str, prompt: list[int]) -> int:
        """Register a request and reserve blocks for its prompt. Returns how many prompt tokens hit the prefix
        cache (their K/V already exist, so prefill can skip them)."""
        seq = Sequence()
        hit = 0
        if self.prefix_caching:
            for h in self._chain_hash(prompt, len(prompt) // self.block_size):
                b = self.hash_to_block.get(h)
                if b is None:
                    break
                self._incref(b)
                seq.block_table.append(b)
                hit += self.block_size
            if hit == len(prompt) and hit:                           # always recompute the last token for logits
                hit -= 1
        seq.tokens = list(prompt[:len(seq.block_table) * self.block_size])
        self.seqs[seq_id] = seq
        try:
            for t in prompt[len(seq.tokens):]:
                self.append_token(seq_id, t)
        except OutOfBlocks:
            self.free_sequence(seq_id)
            raise
        self.prefix_hit_tokens += hit
        return hit

    def append_token(self, seq_id: str, token: int) -> tuple[int, int]:
        """Reserve the slot for one new token's K/V; returns its physical (block, offset)."""
        seq = self.seqs[seq_id]
        pos = len(seq.tokens)
        offset = pos % self.block_size
        if offset == 0:                                              # last block full (or none yet)
            seq.block_table.append(self._allocate())
        elif self.ref[seq.block_table[-1]] > 1:                      # shared partial block -> copy on write
            old = seq.block_table[-1]
            seq.block_table[-1] = self._allocate()                   # (a real engine copies the K/V data here)
            self._decref(old)
            self.copies += 1
        seq.tokens.append(token)
        if self.prefix_caching and offset == self.block_size - 1:   # block just became full: publish its hash
            b = seq.block_table[-1]
            h = self._chain_hash(seq.tokens, len(seq.block_table))[-1]
            if h not in self.hash_to_block and b not in self.block_hash:
                self.hash_to_block[h], self.block_hash[b] = b, h
        return seq.block_table[-1], offset

    def fork(self, parent: str, child: str) -> None:
        """Child shares every block of the parent (parallel sampling n>1, beam search)."""
        p = self.seqs[parent]
        for b in p.block_table:
            self._incref(b)
        self.seqs[child] = Sequence(list(p.block_table), list(p.tokens))

    def free_sequence(self, seq_id: str) -> None:
        for b in self.seqs.pop(seq_id).block_table:
            self._decref(b)

    def slot(self, seq_id: str, pos: int) -> tuple[int, int]:
        """Physical address of token `pos`: what the attention kernel looks up through the block table."""
        return self.seqs[seq_id].block_table[pos // self.block_size], pos % self.block_size

    # ---------- statistics ----------
    @property
    def used_blocks(self) -> int:
        return sum(1 for r in self.ref if r > 0)


def simulate(capacity_tokens: int, max_len: int, block_size: int, n_requests: int, seed: int = 0) -> dict:
    """How many requests with random lengths fit concurrently: contiguous max_len reservation vs paged blocks."""
    rng = random.Random(seed)
    lengths = [rng.randint(64, max_len) for _ in range(n_requests)]
    contiguous = min(n_requests, capacity_tokens // max_len)
    cache = PagedKVCache(capacity_tokens // block_size, block_size)
    paged = 0
    for i, n in enumerate(lengths):
        try:
            cache.add_sequence(f"r{i}", [1] * n)
            paged += 1
        except OutOfBlocks:
            break
    used = sum(lengths[:paged])
    return {"contiguous_concurrent": contiguous, "paged_concurrent": paged,
            "contiguous_utilisation": sum(lengths[:contiguous]) / (contiguous * max_len) if contiguous else 0,
            "paged_utilisation": used / (cache.used_blocks * block_size) if paged else 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capacity-tokens", type=int, default=65536, help="KV memory expressed in tokens")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--block-size", type=int, default=16)
    a = ap.parse_args()

    print("1) block tables")
    c = PagedKVCache(num_blocks=8, block_size=4)
    c.add_sequence("A", list(range(10)))
    print(f"   A has 10 tokens -> block table {c.seqs['A'].block_table}; token 9 lives at {c.slot('A', 9)}")
    print("2) fork + copy-on-write (parallel sampling)")
    c.fork("A", "B")
    print(f"   after fork: A {c.seqs['A'].block_table}  B {c.seqs['B'].block_table}  refcounts {c.ref}")
    c.append_token("B", 99)
    print(f"   B appends a token into the shared partial block -> copy: B {c.seqs['B'].block_table}, copies={c.copies}")
    print("3) prefix caching")
    pc = PagedKVCache(num_blocks=64, block_size=16, prefix_caching=True)
    system = list(range(1000, 1000 + 200))                      # a 200-token shared system prompt
    for i, q in enumerate([[5, 6, 7], [8, 9], [10, 11, 12, 13]]):
        hit = pc.add_sequence(f"user{i}", system + q)
        print(f"   request {i}: prompt {len(system + q)} tokens, prefix-cache hit {hit} tokens, blocks in use {pc.used_blocks}")
    print("4) capacity simulation: random request lengths 64..max_len")
    r = simulate(a.capacity_tokens, a.max_len, a.block_size, n_requests=200)
    print(f"   KV capacity {a.capacity_tokens} tokens, max_len {a.max_len}, block {a.block_size}")
    print(f"   contiguous max_len reservation: {r['contiguous_concurrent']} concurrent requests, "
          f"{100 * r['contiguous_utilisation']:.0f}% of reserved KV memory holds real tokens")
    print(f"   paged blocks:                   {r['paged_concurrent']} concurrent requests, "
          f"{100 * r['paged_utilisation']:.1f}% of allocated KV memory holds real tokens")


if __name__ == "__main__":
    main()

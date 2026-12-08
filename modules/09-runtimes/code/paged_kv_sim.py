"""Lesson 9.3 -- simulate WHY vLLM's PagedAttention + continuous batching raise throughput (CPU only, no GPU).

Three schedulers share one KV-cache budget and serve the same random workload:

  static      : contiguous KV reserved for max_model_len per sequence; a batch runs until ALL its sequences
                finish, then the next batch starts (classic "static batching").
  continuous  : contiguous max_model_len reservation, but a finished sequence's slot is refilled immediately
                (iteration-level scheduling, Orca/vLLM style) -- this is roughly what llama-server slots do.
  paged       : continuous batching + KV allocated in fixed-size blocks on demand (vLLM PagedAttention). When
                blocks run out, the newest sequence is preempted (its blocks freed, recomputed later).

One simulation step = one decode iteration of the whole running batch. Prefill is modelled as one step.

Run:  ~/llm-lab/venv/Scripts/python modules/09-runtimes/code/paged_kv_sim.py
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from llmlab.vram import EXAMPLES, kv_cache_bytes  # noqa: E402


@dataclass
class Req:
    prompt: int
    output: int
    done: int = 0  # generated tokens so far

    @property
    def length(self) -> int:  # tokens currently held in the KV cache
        return self.prompt + self.done


def workload(n: int, max_len: int, seed: int = 0) -> list[Req]:
    rng = random.Random(seed)
    reqs = []
    for _ in range(n):
        p = rng.randint(32, max_len // 2)
        o = min(rng.randint(16, max_len // 2), max_len - p)
        reqs.append(Req(p, o))
    return reqs


def simulate(reqs: list[Req], capacity_tokens: int, max_len: int, mode: str, block: int = 16,
             max_batch: int = 256) -> dict:
    """Returns steps (lower = higher throughput), mean running batch, mean KV utilisation, preemptions."""
    queue = [Req(r.prompt, r.output) for r in reqs]
    running: list[Req] = []
    steps = preempted = 0
    batch_sum = util_sum = 0.0

    def reserved(seqs):  # KV tokens reserved by the allocator
        if mode == "paged":
            return sum(math.ceil((s.length + 1) / block) * block for s in seqs)
        return len(seqs) * max_len

    while queue or running:
        # admission
        if mode == "static" and running:
            pass  # static batching: nobody joins until the whole batch drains
        else:
            while queue and len(running) < max_batch and reserved(running + [queue[0]]) <= capacity_tokens:
                running.append(queue.pop(0))
        if not running:
            raise ValueError("capacity too small for a single sequence")
        # paged: growing sequences may need a new block; preempt the newest until everything fits
        while mode == "paged" and reserved(running) > capacity_tokens:
            victim = running.pop()
            victim.done = 0  # recompute-style preemption: KV discarded, prompt re-prefilled later
            queue.insert(0, victim)
            preempted += 1
        steps += 1
        batch_sum += len(running)
        util_sum += sum(s.length for s in running) / capacity_tokens
        for s in running:
            s.done += 1
        running = [s for s in running if s.done < s.output]
    return {"steps": steps, "mean_batch": batch_sum / steps, "kv_util": util_sum / steps, "preempted": preempted}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen2.5-7B", choices=list(EXAMPLES))
    ap.add_argument("--kv-gib", type=float, default=4.0, help="GPU memory left for the KV cache")
    ap.add_argument("--max-len", type=int, default=4096, help="max_model_len (prompt + output)")
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--block", type=int, default=16, help="tokens per KV block (vLLM default 16)")
    args = ap.parse_args()

    spec = EXAMPLES[args.model]
    per_tok = kv_cache_bytes(spec, 1, "fp16")
    cap = int(args.kv_gib * 2**30 / per_tok)
    reqs = workload(args.requests, args.max_len)
    mean_need = sum(r.prompt + r.output for r in reqs) / len(reqs)
    print(f"{args.model}: {per_tok / 1024:.0f} KiB of fp16 KV per token -> {args.kv_gib} GiB holds {cap:,} tokens")
    print(f"workload: {len(reqs)} requests, mean prompt+output {mean_need:.0f} tokens, max_model_len {args.max_len}")
    print(f"contiguous reservation fits {cap // args.max_len} sequences at once; "
          f"paged could fit ~{cap / mean_need:.0f} average-length sequences\n")
    print(f"{'scheduler':<12}{'steps':>8}{'mean batch':>12}{'KV used':>10}{'preempted':>11}{'speed-up':>10}")
    base = None
    for mode in ("static", "continuous", "paged"):
        r = simulate(reqs, cap, args.max_len, mode, args.block)
        base = base or r["steps"]
        print(f"{mode:<12}{r['steps']:>8}{r['mean_batch']:>12.1f}{r['kv_util']:>9.0%}{r['preempted']:>11}"
              f"{base / r['steps']:>9.2f}x")
    print("\nSteps are decode iterations. If one iteration costs about the same for batch 1..64 (decode is"
          "\nbandwidth-bound, Lesson 3.4), fewer steps = proportionally more tokens/s for the whole server.")


if __name__ == "__main__":
    main()

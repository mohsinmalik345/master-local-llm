"""Capacity planner: how many GPUs (replicas) for N concurrent users?

Model (HEURISTIC, upper-bound style; calibrate with a load test):
  concurrent sequences  C = users_active * (generation time / (generation time + think time))   (Little's law)
  KV memory             C * kv_cache_bytes(context)                                         (llmlab.vram)
  decode step time      (weights + KV of all C sequences) / bandwidth / efficiency           (one step serves C tokens)
  per-user speed        1 / step time;  aggregate = C / step time
A replica is feasible if weights + KV + overhead fit and per-user tok/s >= target.

  python capacity_planner.py --model Llama-3.1-8B --format q4_k_m --vram 24 --bw 936 --users 50
"""
from __future__ import annotations

import argparse
import math

from llmlab import vram

GiB = 2**30


def plan(spec, fmt, vram_gib, bw_gbs, users, context, out_tokens, think_s, target_tok_s,
         kv_dtype="fp16", efficiency=0.6, overhead_gib=1.0):
    W = vram.weight_bytes(spec, fmt)
    kv_seq = vram.kv_cache_bytes(spec, context, kv_dtype)
    # largest batch per replica that fits memory and still meets the per-user speed target
    best = 0
    for b in range(1, 1025):
        mem = W + b * kv_seq + overhead_gib * GiB
        step = (W + b * kv_seq / 2) / (bw_gbs * 1e9 * efficiency)   # average sequence is half-full
        if mem > vram_gib * GiB or 1 / step < target_tok_s:
            break
        best = b
    if best == 0:
        return {"feasible": False, "weights_gib": W / GiB, "kv_per_seq_gib": kv_seq / GiB}
    step = (W + best * kv_seq / 2) / (bw_gbs * 1e9 * efficiency)
    gen_s = out_tokens * step
    concurrent = users * gen_s / (gen_s + think_s)                  # Little's law: L = lambda * W
    replicas = math.ceil(concurrent / best)
    return {"feasible": True, "weights_gib": W / GiB, "kv_per_seq_gib": kv_seq / GiB, "max_batch": best,
            "per_user_tok_s": 1 / step, "replica_tok_s": best / step, "gen_s": gen_s,
            "concurrent": concurrent, "replicas": replicas}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Llama-3.1-8B", choices=vram.EXAMPLES)
    ap.add_argument("--format", default="q4_k_m", choices=vram.WEIGHT_FORMATS)
    ap.add_argument("--vram", type=float, default=24, help="GiB per GPU")
    ap.add_argument("--bw", type=float, default=936, help="GB/s per GPU")
    ap.add_argument("--users", type=int, default=50, help="active users")
    ap.add_argument("--context", type=int, default=4096, help="tokens per session the KV must hold")
    ap.add_argument("--out-tokens", type=int, default=300, help="tokens generated per request")
    ap.add_argument("--think", type=float, default=30, help="seconds a user reads/types between requests")
    ap.add_argument("--target", type=float, default=15, help="minimum tok/s per user")
    ap.add_argument("--kv-dtype", default="fp16", choices=vram.KV_BYTES)
    ap.add_argument("--efficiency", type=float, default=0.6, help="fraction of bandwidth bound reached (calibrate)")
    a = ap.parse_args()
    r = plan(vram.EXAMPLES[a.model], a.format, a.vram, a.bw, a.users, a.context, a.out_tokens, a.think,
             a.target, a.kv_dtype, a.efficiency)
    print(f"{a.model} {a.format}, {a.vram} GiB @ {a.bw} GB/s, {a.users} users, ctx {a.context}, "
          f"{a.out_tokens} out tokens, think {a.think}s, target {a.target} tok/s, KV {a.kv_dtype}")
    print(f"  weights {r['weights_gib']:.2f} GiB, KV per session {r['kv_per_seq_gib']:.3f} GiB")
    if not r["feasible"]:
        print("  NOT FEASIBLE on one GPU at this target: smaller quant, quantized KV, shorter context or split")
        return
    print(f"  per replica: max batch {r['max_batch']}, {r['per_user_tok_s']:.1f} tok/s/user, "
          f"{r['replica_tok_s']:.0f} tok/s aggregate")
    print(f"  generation {r['gen_s']:.1f} s/request -> {r['concurrent']:.1f} concurrent sequences (Little's law)")
    print(f"  => {r['replicas']} replica(s)")


if __name__ == "__main__":
    main()

"""Simulated tensor parallelism (Megatron-style) for one transformer block, on CPU processes.

Each "GPU" is a CPU process. The block has Qwen2.5-0.5B shapes by default (hidden 896, 14 query heads, 2 KV heads,
head_dim 64, SwiGLU intermediate 4864). We run it twice:
  1. single device (the reference), and
  2. split across --tp processes: Q/K/V and gate/up are COLUMN-parallel (each rank owns some heads / some
     intermediate columns), o_proj and down_proj are ROW-parallel (each rank produces a partial sum), and one
     all-reduce after attention + one after the MLP rebuild the full hidden state.
Then we compare outputs and count the bytes every rank actually sent.

Communication backend:
  gloo  -- torch.distributed's CPU backend (works on Linux/macOS; on the reference machine's Windows wheel
           torch 2.8.0+cu128 it fails with "makeDeviceForHostname(): unsupported gloo device").
  ring  -- our own ring all-reduce (reduce-scatter + all-gather) over multiprocessing queues. Same algorithm NCCL
           uses for large messages, so the byte count is the real one.
  auto  -- try gloo, fall back to ring.

Usage:
  python tp_sim.py                      # TP=2, prefill 128 tokens + one decode token, fp32 and fp64
  python tp_sim.py --tp 4 --config llama-toy
"""
from __future__ import annotations

import argparse
import math
import os
import queue
import socket
import time

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

CONFIGS = {  # hidden, heads, kv_heads, head_dim, intermediate
    "qwen2.5-0.5b": dict(hidden=896, heads=14, kv_heads=2, head_dim=64, inter=4864),
    "llama-toy": dict(hidden=1024, heads=16, kv_heads=8, head_dim=64, inter=2816),
    "gqa-replicate-toy": dict(hidden=512, heads=8, kv_heads=2, head_dim=64, inter=1408),  # tp=4 > kv_heads
}


# ----------------------------------------------------------------------------------------------- the model
def make_weights(cfg: dict, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    h, H, Hkv, d, I = cfg["hidden"], cfg["heads"], cfg["kv_heads"], cfg["head_dim"], cfg["inter"]

    def w(*shape):  # nn.Linear layout: [out_features, in_features]
        return torch.randn(*shape, generator=g, dtype=torch.float64) / math.sqrt(shape[-1])
    return {"q": w(H * d, h), "q_b": w(H * d) * 0.1, "k": w(Hkv * d, h), "k_b": w(Hkv * d) * 0.1,
            "v": w(Hkv * d, h), "v_b": w(Hkv * d) * 0.1, "o": w(h, H * d),
            "gate": w(I, h), "up": w(I, h), "down": w(h, I),
            "ln1": 1 + 0.1 * torch.randn(h, generator=g, dtype=torch.float64),
            "ln2": 1 + 0.1 * torch.randn(h, generator=g, dtype=torch.float64)}


def rms_norm(x, weight, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def attention_partial(x, W, n_heads, n_kv, d):
    """Attention for the heads in W; returns the (partial if sharded) o_proj output [T, hidden]."""
    T = x.shape[0]
    q = (x @ W["q"].T + W["q_b"]).view(T, n_heads, d).transpose(0, 1)    # [heads, T, d]
    k = (x @ W["k"].T + W["k_b"]).view(T, n_kv, d).transpose(0, 1)
    v = (x @ W["v"].T + W["v_b"]).view(T, n_kv, d).transpose(0, 1)
    rep = n_heads // n_kv                                                  # GQA: each KV head serves `rep` Q heads
    k, v = k.repeat_interleave(rep, 0), v.repeat_interleave(rep, 0)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)          # [heads, T, d]
    return out.transpose(0, 1).reshape(T, n_heads * d) @ W["o"].T          # row-parallel: partial sum


def mlp_partial(x, W):
    return (F.silu(x @ W["gate"].T) * (x @ W["up"].T)) @ W["down"].T      # row-parallel: partial sum


def block(x, W, cfg, n_heads=None, n_kv=None, all_reduce=lambda t: t):
    """One pre-norm decoder block. With sharded W and a real all_reduce this IS the tensor-parallel block."""
    n_heads, n_kv = n_heads or cfg["heads"], n_kv or cfg["kv_heads"]
    x = x + all_reduce(attention_partial(rms_norm(x, W["ln1"]), W, n_heads, n_kv, cfg["head_dim"]))
    return x + all_reduce(mlp_partial(rms_norm(x, W["ln2"]), W))


def shard(W: dict, cfg: dict, rank: int, tp: int) -> tuple[dict, int, int]:
    """Megatron split: column-parallel layers keep rows [out] of their slice, row-parallel keep columns [in]."""
    H, Hkv, d, I = cfg["heads"], cfg["kv_heads"], cfg["head_dim"], cfg["inter"]
    if H % tp or I % tp:
        raise SystemExit(f"--tp {tp} must divide heads ({H}) and intermediate ({I}). "
                         f"Try --tp 2 or --config llama-toy.")
    hq = H // tp
    qs = slice(rank * hq * d, (rank + 1) * hq * d)
    if Hkv % tp == 0:                      # split KV heads
        hk = Hkv // tp
        ks = slice(rank * hk * d, (rank + 1) * hk * d)
    elif tp % Hkv == 0:                    # fewer KV heads than ranks: replicate (what vLLM does)
        hk, j = 1, rank * Hkv // tp
        ks = slice(j * d, (j + 1) * d)
    else:
        raise SystemExit(f"--tp {tp} incompatible with {Hkv} KV heads")
    i = slice(rank * I // tp, (rank + 1) * I // tp)
    S = {"q": W["q"][qs], "q_b": W["q_b"][qs], "k": W["k"][ks], "k_b": W["k_b"][ks],
         "v": W["v"][ks], "v_b": W["v_b"][ks], "o": W["o"][:, qs],
         "gate": W["gate"][i], "up": W["up"][i], "down": W["down"][:, i], "ln1": W["ln1"], "ln2": W["ln2"]}
    return {k: v.contiguous() for k, v in S.items()}, hq, hk


# ----------------------------------------------------------------------------------------------- communication
class RingComm:
    """Ring all-reduce over queues: rank r sends to (r+1) % p and receives from (r-1) % p.
    Phase 1 reduce-scatter (p-1 steps), phase 2 all-gather (p-1 steps). Each rank sends 2(p-1)/p * N elements."""

    def __init__(self, rank, tp, inboxes):
        self.rank, self.tp, self.inboxes, self.bytes_sent, self.calls = rank, tp, inboxes, 0, 0

    def _send(self, arr):
        self.inboxes[(self.rank + 1) % self.tp].put(arr.numpy().copy())
        self.bytes_sent += arr.numel() * arr.element_size()

    def _recv(self):
        return torch.from_numpy(self.inboxes[self.rank].get(timeout=120))

    def all_reduce(self, t: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        p, r = self.tp, self.rank
        chunks = list(t.flatten().clone().tensor_split(p))
        for s in range(p - 1):                       # reduce-scatter
            self._send(chunks[(r - s) % p])
            c = (r - s - 1) % p
            chunks[c] = chunks[c] + self._recv()
        for s in range(p - 1):                       # all-gather: chunk (r+1)%p is now complete on rank r
            self._send(chunks[(r + 1 - s) % p])
            chunks[(r - s) % p] = self._recv()
        return torch.cat(chunks).view_as(t)


class GlooComm:
    def __init__(self, rank, tp):
        import torch.distributed as dist
        self.dist, self.rank, self.tp, self.bytes_sent, self.calls = dist, rank, tp, 0, 0

    def all_reduce(self, t):
        self.calls += 1
        out = t.clone()
        self.dist.all_reduce(out)
        # gloo hides the wire; count what a ring all-reduce sends per rank
        self.bytes_sent += int(2 * (self.tp - 1) / self.tp * t.numel() * t.element_size())
        return out


def gloo_works() -> bool:
    try:
        from torch._C._distributed_c10d import ProcessGroupGloo
        ProcessGroupGloo.create_device(hostname="127.0.0.1")
        return True
    except Exception as e:  # noqa: BLE001 -- any failure means "use the fallback"
        print(f"[tp_sim] gloo unavailable here: {e}")
        return False


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ----------------------------------------------------------------------------------------------- worker
def worker(rank, args, cfg, inboxes, results, port):
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // args.tp // 2))
    if args.backend == "gloo":
        import torch.distributed as dist
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=args.tp)
        comm = GlooComm(rank, args.tp)
    else:
        comm = RingComm(rank, args.tp, inboxes)
    out = {}
    for dtype in (torch.float32, torch.float64):
        W = {k: v.to(dtype) for k, v in make_weights(cfg, args.seed).items()}
        S, hq, hk = shard(W, cfg, rank, args.tp)
        out["shard_params"] = sum(v.numel() for v in S.values())
        for phase, T in (("prefill", args.tokens), ("decode", 1)):
            x = torch.randn(T, cfg["hidden"], generator=torch.Generator().manual_seed(1), dtype=torch.float64).to(dtype)
            comm.bytes_sent, comm.calls = 0, 0
            y = block(x, S, cfg, hq, hk, comm.all_reduce)
            out[(phase, str(dtype))] = {"y": y if rank == 0 else None, "bytes": comm.bytes_sent, "calls": comm.calls}
    # latency vs bandwidth: time a bare all-reduce at several message sizes
    timings = {}
    for n_tok in (1, 8, 64, 512):
        t = torch.randn(n_tok, cfg["hidden"])
        comm.all_reduce(t)                           # warm-up
        reps = 20
        t0 = time.perf_counter()
        for _ in range(reps):
            comm.all_reduce(t)
        timings[n_tok] = (time.perf_counter() - t0) / reps
    out["allreduce_s"] = timings
    results.put((rank, out))
    if args.backend == "gloo":
        comm.dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tp", type=int, default=2, help="tensor-parallel degree (number of simulated GPUs)")
    ap.add_argument("--config", choices=CONFIGS, default="qwen2.5-0.5b")
    ap.add_argument("--tokens", type=int, default=128, help="prefill length")
    ap.add_argument("--backend", choices=["auto", "gloo", "ring"], default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    cfg = CONFIGS[args.config]
    if args.backend == "auto":
        args.backend = "gloo" if gloo_works() else "ring"
    shard(make_weights(cfg), cfg, 0, args.tp)  # validate divisibility before spawning

    print(f"config={args.config} {cfg}  tp={args.tp}  backend={args.backend}  prefill_tokens={args.tokens}")
    ctx = mp.get_context("spawn")
    inboxes = [ctx.Queue() for _ in range(args.tp)]
    results = ctx.Queue()
    port = free_port()
    procs = [ctx.Process(target=worker, args=(r, args, cfg, inboxes, results, port))
             for r in range(args.tp)]
    for p in procs:
        p.start()
    got = {}
    try:
        for _ in range(args.tp):
            r, o = results.get(timeout=600)
            got[r] = o
    except queue.Empty:
        raise SystemExit("workers did not finish (deadlock or crash) -- see their tracebacks above")
    for p in procs:
        p.join()

    W64 = make_weights(cfg, args.seed)
    full_params = sum(v.numel() for v in W64.values())
    print(f"\nparameters: full block {full_params/1e6:.2f} M, per rank {got[0]['shard_params']/1e6:.2f} M "
          f"({got[0]['shard_params']/full_params:.1%}; norms are replicated)")
    print(f"\n{'phase':8} {'dtype':14} {'max|TP - single|':>17} {'all-reduces':>11} {'bytes sent/rank':>16} {'ring formula':>13}")
    rows = []
    for dtype in (torch.float32, torch.float64):
        W = {k: v.to(dtype) for k, v in W64.items()}
        for phase, T in (("prefill", args.tokens), ("decode", 1)):
            x = torch.randn(T, cfg["hidden"], generator=torch.Generator().manual_seed(1), dtype=torch.float64).to(dtype)
            ref = block(x, W, cfg)
            o = got[0][(phase, str(dtype))]
            err = (o["y"] - ref).abs().max().item()
            elem = torch.finfo(dtype).bits // 8
            formula = int(2 * 2 * (args.tp - 1) / args.tp * T * cfg["hidden"] * elem)
            print(f"{phase:8} {str(dtype):14} {err:17.3e} {o['calls']:11d} {o['bytes']:16,d} {formula:13,d}")
            rows.append({"phase": phase, "dtype": str(dtype), "tokens": T, "max_abs_err": err,
                         "allreduce_calls": o["calls"], "bytes_sent_per_rank": o["bytes"]})
    print("\nbare all-reduce latency on this machine (fp32, rank 0):")
    for n_tok, s in got[0]["allreduce_s"].items():
        size = n_tok * cfg["hidden"] * 4
        print(f"  {n_tok:4d} tokens x {cfg['hidden']} = {size/1024:8.1f} KiB  ->  {s*1e3:7.3f} ms  "
              f"({size / s / 1e9:6.3f} GB/s effective)")
    if not args.no_save:
        from llmlab.measure import save_result
        p = save_result("m14_tp_sim", {"rows": rows, "allreduce_s": got[0]["allreduce_s"]},
                        {"config": args.config, **cfg, "tp": args.tp, "backend": args.backend,
                         "prefill_tokens": args.tokens, "torch": torch.__version__}, include_hardware=False)
        print(f"\nsaved -> {p}")


if __name__ == "__main__":
    main()

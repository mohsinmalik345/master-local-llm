"""Lesson 8.2 -- Discrete-time simulator: static vs continuous batching, chunked prefill, paged vs reserved KV.

No GPU needed. Each engine "step" (one forward pass) costs, in milliseconds:

    step_ms = overhead + weight_read + prefill_ms_per_tok * prefill_tokens
              + decode_ms_per_seq * decoding_seqs + kv_ms_per_1k * (context tokens read) / 1000

weight_read is paid ONCE per step no matter how many sequences share it -- that is why batching helps decode
(Module 3: decode is memory-bandwidth-bound). Defaults approximate Qwen2.5-0.5B bf16 on the reference GPU
(0.99 GB weights / 134 GB/s = 7.4 ms; ~20 TFLOP/s effective for prefill). They are a MODEL, not a measurement:
change them with the flags to match your engine (Module 13 shows how to measure them).

Run:
    python modules/08-inference-optimization/code/batching_simulator.py
    python modules/08-inference-optimization/code/batching_simulator.py --rates 1 4 16 --chunk 256
"""
from __future__ import annotations

import argparse
import random
import statistics
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Cost:
    overhead_ms: float = 2.0
    weight_read_ms: float = 7.4
    prefill_ms_per_tok: float = 0.05
    decode_ms_per_seq: float = 0.05
    kv_ms_per_1k: float = 0.09   # 12 KiB/token (Qwen2.5-0.5B fp16 KV) * 1000 / 134 GB/s

    def step(self, prefill_tokens: int, decode_seqs: int, ctx_tokens: int) -> float:
        return (self.overhead_ms + self.weight_read_ms + self.prefill_ms_per_tok * prefill_tokens
                + self.decode_ms_per_seq * decode_seqs + self.kv_ms_per_1k * ctx_tokens / 1000)


@dataclass
class Req:
    rid: int
    arrival: float
    prompt: int
    output: int
    prefill_target: int = 0
    prefilled: int = 0
    generated: int = 0
    token_times: list = field(default_factory=list)
    done_time: float | None = None

    def __post_init__(self):
        self.prefill_target = self.prompt

    @property
    def ctx(self) -> int:
        return self.prefilled + (self.generated if self.prefilled >= self.prefill_target else 0)


def make_workload(n: int, rate_per_s: float, seed: int = 0, prompt=(32, 1024), output=(16, 384)) -> list[Req]:
    """Poisson arrivals; uniform prompt and output lengths (outputs vary a lot -- the case static batching hates)."""
    rng = random.Random(seed)
    t, reqs = 0.0, []
    for i in range(n):
        t += rng.expovariate(rate_per_s) * 1000 if rate_per_s > 0 else 0.0
        reqs.append(Req(i, t, rng.randint(*prompt), rng.randint(*output)))
    return reqs


def simulate_static(reqs: list[Req], cost: Cost, batch: int) -> dict:
    """Take up to `batch` waiting requests, prefill them padded to the longest prompt, decode until the LONGEST
    output finishes (finished rows keep occupying their slot), return all results together, repeat."""
    pending = deque(sorted(reqs, key=lambda r: r.arrival))
    t = 0.0
    steps = 0
    while pending:
        t = max(t, pending[0].arrival)
        group = []
        while pending and pending[0].arrival <= t and len(group) < batch:
            group.append(pending.popleft())
        maxp, maxo = max(r.prompt for r in group), max(r.output for r in group)
        t += cost.step(len(group) * maxp, 0, 0)               # padded prefill produces token 1 for everyone
        steps += 1
        for r in group:
            r.token_times.append(t)
            r.generated = 1
        for i in range(1, maxo):
            t += cost.step(0, len(group), len(group) * (maxp + i))  # padded rows still read KV and compute
            steps += 1
            for r in group:
                if r.generated < r.output:
                    r.generated += 1
                    r.token_times.append(t)
        for r in group:
            r.done_time = t                                    # generate() returns the whole batch at once
    return summarize(reqs, steps, extra={"policy": f"static b={batch}"})


def simulate_continuous(reqs: list[Req], cost: Cost, max_seqs: int, chunk: int | None = None,
                        kv_budget_tokens: int = 1 << 30, kv_policy: str = "paged", max_len: int = 2048,
                        block: int = 16) -> dict:
    """Iteration-level scheduling (Orca / vLLM): every step admits waiting requests, runs (chunked) prefill for
    new ones and one decode token for running ones, and retires finished requests immediately.

    kv_policy='reserve': each admitted request reserves max_len tokens of KV up front (contiguous allocation).
    kv_policy='paged'  : KV is allocated in `block`-token pages as the sequence grows; if the pool runs out, the
                         most recently admitted request is preempted (its KV is dropped and recomputed later).
    """
    waiting = deque(sorted(reqs, key=lambda r: r.arrival))
    running: list[Req] = []
    t, steps, preempt, peak_running = 0.0, 0, 0, 0

    def kv_used(rs):
        if kv_policy == "reserve":
            return len(rs) * max_len
        return sum(-(-(r.ctx + 1) // block) * block for r in rs)

    while waiting or running:
        if not running and waiting and waiting[0].arrival > t:
            t = waiting[0].arrival
        while waiting and waiting[0].arrival <= t and len(running) < max_seqs:
            cand = waiting[0]
            need = max_len if kv_policy == "reserve" else -(-(cand.prefill_target + 1) // block) * block
            if kv_used(running) + need > kv_budget_tokens:
                break
            running.append(waiting.popleft())
        peak_running = max(peak_running, len(running))
        decoders = [r for r in running if r.prefilled >= r.prefill_target]
        budget = (chunk - len(decoders)) if chunk else 1 << 30
        prefill_tokens, finishing_prefill = 0, []
        for r in running:
            if r.prefilled < r.prefill_target and budget > 0:
                take = min(r.prefill_target - r.prefilled, budget)
                r.prefilled += take
                budget -= take
                prefill_tokens += take
                if r.prefilled >= r.prefill_target:
                    finishing_prefill.append(r)
        ctx = sum(r.ctx for r in decoders)
        t += cost.step(prefill_tokens, len(decoders), ctx)
        steps += 1
        for r in decoders + finishing_prefill:
            if r in finishing_prefill and r.generated > 0:
                continue  # re-prefill after preemption recomputes KV; it does not emit a token
            r.generated += 1
            r.token_times.append(t)
        for r in [r for r in running if r.generated >= r.output]:
            r.done_time = t
            running.remove(r)
        while kv_policy == "paged" and running and kv_used(running) > kv_budget_tokens:
            victim = running.pop()                    # newest first, as vLLM's default recompute preemption
            victim.prefill_target = victim.prompt + victim.generated
            victim.prefilled = 0
            waiting.appendleft(victim)
            preempt += 1
    name = f"continuous max={max_seqs}" + (f" chunk={chunk}" if chunk else "") + \
        (f" kv={kv_policy}" if kv_budget_tokens < 1 << 30 else "")
    return summarize(reqs, steps, extra={"policy": name, "preemptions": preempt, "peak_running": peak_running})


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def summarize(reqs: list[Req], steps: int, extra: dict) -> dict:
    t0 = min(r.arrival for r in reqs)
    t1 = max(r.done_time for r in reqs)
    ttft = [r.token_times[0] - r.arrival for r in reqs]
    itl = [b - a for r in reqs for a, b in zip(r.token_times, r.token_times[1:])]
    e2e = [r.done_time - r.arrival for r in reqs]
    out_tokens = sum(r.output for r in reqs)
    return {**extra, "requests": len(reqs), "output_tokens": out_tokens, "steps": steps,
            "throughput_tok_s": out_tokens / ((t1 - t0) / 1000),
            "ttft_ms_p50": statistics.median(ttft), "ttft_ms_p95": pct(ttft, 95),
            "itl_ms_p50": statistics.median(itl), "itl_ms_p99": pct(itl, 99),
            "e2e_ms_p50": statistics.median(e2e), "e2e_ms_p95": pct(e2e, 95)}


def fresh(reqs):
    return [Req(r.rid, r.arrival, r.prompt, r.output) for r in reqs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200, help="requests")
    ap.add_argument("--rates", type=float, nargs="+", default=[2.0, 8.0, 32.0], help="arrivals per second")
    ap.add_argument("--batch", type=int, default=16, help="static batch size and continuous max_seqs")
    ap.add_argument("--chunk", type=int, default=512, help="token budget per step for chunked prefill")
    ap.add_argument("--kv-budget", type=int, default=16384, help="KV pool in tokens for the paged/reserve test")
    ap.add_argument("--max-len", type=int, default=2048, help="per-request reservation under kv=reserve")
    ap.add_argument("--seed", type=int, default=0)
    for f in Cost.__dataclass_fields__:
        ap.add_argument("--" + f.replace("_", "-"), type=float, default=getattr(Cost(), f))
    args = ap.parse_args()
    cost = Cost(**{f: getattr(args, f) for f in Cost.__dataclass_fields__})
    print(f"cost model: {cost}")
    cols = ["policy", "throughput_tok_s", "ttft_ms_p50", "ttft_ms_p95", "itl_ms_p50", "itl_ms_p99", "e2e_ms_p95"]
    for rate in args.rates:
        base = make_workload(args.n, rate, args.seed)
        print(f"\n=== {args.n} requests, Poisson {rate}/s, prompt 32-1024, output 16-384 tokens ===")
        print(f"{'policy':<40}{'tok/s':>8}{'TTFT p50':>10}{'TTFT p95':>10}{'ITL p50':>9}{'ITL p99':>9}"
              f"{'E2E p95':>10}{'peak':>6}{'preempt':>8}")
        runs = [simulate_static(fresh(base), cost, args.batch),
                simulate_continuous(fresh(base), cost, args.batch),
                simulate_continuous(fresh(base), cost, args.batch, chunk=args.chunk),
                simulate_continuous(fresh(base), cost, 64, args.chunk, args.kv_budget, "reserve", args.max_len),
                simulate_continuous(fresh(base), cost, 64, args.chunk, args.kv_budget, "paged")]
        for r in runs:
            print(f"{r['policy']:<40}{r['throughput_tok_s']:8.0f}" + "".join(f"{r[c]:10.0f}" if "e2e" in c or "ttft" in c
                  else f"{r[c]:9.1f}" for c in cols[2:]) + f"{r.get('peak_running', args.batch):6}{r.get('preemptions', 0):8}")


if __name__ == "__main__":
    main()

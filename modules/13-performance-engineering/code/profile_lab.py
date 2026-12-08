"""Lesson 13.3 -- Profiling lab: where does the time of one prefill and one decode step go?

Runs a manual prefill + N decode steps of a Hugging Face model (no generate() machinery, so every op is ours),
wrapped in torch.profiler.record_function AND NVTX ranges (so the same script is readable in Nsight Systems).
Prints:
  * top CUDA kernels in prefill vs decode
  * kernels launched per decode token, GPU busy time vs wall time per token (=> launch/CPU overhead share)
  * a Chrome/Perfetto trace file (open at https://ui.perfetto.dev)

Run (via the lock):
    python tools/gpu_lock_run.py python modules/13-performance-engineering/code/profile_lab.py
Nsight Systems (timeline incl. CPU threads, CUDA API, NVTX):
    nsys profile -t cuda,nvtx,osrt -o profile_lab --force-overwrite true python .../profile_lab.py --no-torch-profiler
Nsight Compute (per-kernel counters; may need admin on Windows, see Lesson 13.3):
    ncu --nvtx --nvtx-include "decode/" -k regex:gemv -c 3 python .../profile_lab.py --no-torch-profiler --steps 3
"""
from __future__ import annotations

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, DynamicCache

from llmlab import DEFAULT_MODEL
from llmlab.paths import results_dir


@torch.no_grad()
def run(model, prompt_len: int, steps: int):
    ids = torch.randint(1000, 30000, (1, prompt_len), device="cuda")
    cache = DynamicCache(config=model.config)
    with torch.profiler.record_function("prefill"):
        torch.cuda.nvtx.range_push("prefill")
        out = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        torch.cuda.nvtx.range_pop()
    nxt = out.logits[:, -1:].argmax(-1)
    for _ in range(steps):
        with torch.profiler.record_function("decode"):
            torch.cuda.nvtx.range_push("decode")
            out = model(nxt, past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1:].argmax(-1)
            torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt-len", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--no-torch-profiler", action="store_true", help="plain run (for nsys / ncu)")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("This lab profiles CUDA kernels; it needs an NVIDIA GPU.")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    run(model, 64, 2)  # warm-up
    if args.no_torch_profiler:
        t0 = time.perf_counter()
        run(model, args.prompt_len, args.steps)
        print(f"plain run: {time.perf_counter() - t0:.3f} s")
        return

    t0 = time.perf_counter()
    run(model, args.prompt_len, args.steps)          # unprofiled wall time (the profiler itself adds CPU overhead)
    plain = time.perf_counter() - t0
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        run(model, args.prompt_len, args.steps)
        wall = time.perf_counter() - t0
    trace = results_dir() / "m13_profile_lab_trace.json"
    prof.export_chrome_trace(str(trace))

    # Classify every GPU kernel by the region (prefill/decode) whose time window contains it.
    events = prof.events()
    regions = [(e.name, e.time_range.start, e.time_range.end) for e in events if e.name in ("prefill", "decode")]
    stats = {"prefill": {"n": 0, "us": 0.0, "wall_us": 0.0, "k": {}}, "decode": {"n": 0, "us": 0.0, "wall_us": 0.0, "k": {}}}
    for name, s, e in regions:
        stats[name]["wall_us"] += e - s
    # user annotations (record_function) also appear on the GPU timeline in recent PyTorch: exclude them
    kernels = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA and e.name not in ("prefill", "decode")]
    # GPU kernels run later than the CPU op that launched them; attribute by the launching op's correlation is
    # complex, so we use the simpler rule: decode kernels = all kernels after the first decode region starts.
    first_decode = min((s for n, s, _ in regions if n == "decode"), default=float("inf"))
    for k in kernels:
        bucket = "decode" if k.time_range.start >= first_decode else "prefill"
        st = stats[bucket]
        st["n"] += 1
        st["us"] += k.time_range.elapsed_us()
        st["k"][k.name] = st["k"].get(k.name, 0.0) + k.time_range.elapsed_us()
    print(f"model={args.model} bf16, prompt={args.prompt_len}, decode steps={args.steps}, wall={wall * 1e3:.1f} ms")
    for b in ("prefill", "decode"):
        st = stats[b]
        per = args.steps if b == "decode" else 1
        print(f"\n[{b}] kernels={st['n'] // per} per {'token' if b == 'decode' else 'pass'}; GPU kernel time "
              f"{st['us'] / per / 1e3:.2f} ms; CPU-side region wall {st['wall_us'] / per / 1e3:.2f} ms per "
              f"{'token' if b == 'decode' else 'pass'}")
        tot = sum(st["k"].values()) or 1
        for name, us in sorted(st["k"].items(), key=lambda kv: -kv[1])[:6]:
            print(f"   {100 * us / tot:5.1f}%  {us / per / 1e3:7.3f} ms  {name[:90]}")
    d = stats["decode"]
    tok_ms = d["wall_us"] / args.steps / 1e3
    busy = d["us"] / args.steps / 1e3
    print(f"\nunprofiled run: {plain * 1e3:.1f} ms total (profiled: {wall * 1e3:.1f} ms) -> profiler overhead "
          f"{100 * (wall / plain - 1):.0f}%; per-token numbers below come from the profiled run")
    print(f"decode: {tok_ms:.2f} ms/token wall, GPU busy {busy:.2f} ms ({100 * busy / tok_ms:.0f}%), "
          f"=> {tok_ms - busy:.2f} ms/token is launch/CPU/Python overhead (GPU idle)")
    print(f"trace written to {trace} (open in https://ui.perfetto.dev or chrome://tracing)")


if __name__ == "__main__":
    main()

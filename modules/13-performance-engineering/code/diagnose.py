"""Lesson 13.4 -- Bottleneck diagnosis: run probes on a model and print a verdict with evidence.

Probes (each is a measurement, not a guess):
  P1 placement      are any weights on CPU/disk (offload)?  -> PCIe-bound
  P2 ceilings       measured copy bandwidth (GB/s), bf16 matmul TFLOP/s, host->device PCIe GB/s
  P3 decode short   ms/token at a short context; compare to the bandwidth roofline (weights / bandwidth)
  P4 GPU busy       torch.profiler kernel time vs wall time per decode token -> launch/CPU overhead share
  P5 decode long    ms/token at a long context -> KV-cache growth / attention cost
  P6 prefill        tokens/s and achieved TFLOP/s for one long prompt -> compute-bound or not
  P7 memory         peak allocated vs total VRAM, allocator retries/OOMs -> VRAM capacity pressure

The verdict logic (`diagnose()`) is a pure function of the measurements so you can test it and reuse it.

Run (via the lock):
    python tools/gpu_lock_run.py python modules/13-performance-engineering/code/diagnose.py
    ... --model Qwen/Qwen2.5-1.5B-Instruct --long-context 4096
    ... --device-map auto --max-gpu-mem 1GiB      # force partial CPU offload to see the PCIe verdict
"""
from __future__ import annotations

import argparse
import time

THRESHOLDS = {
    "busy_frac_overhead": 0.60,     # GPU busy < 60% of decode wall time -> runtime/CPU overhead dominates
    "bw_frac_good": 0.50,           # decode reaching >= 50% of the bandwidth roofline is healthy
    "kv_slowdown": 1.30,            # long-context decode >= 30% slower than short -> KV/attention cost matters
    "prefill_compute_frac": 0.40,   # prefill >= 40% of peak TFLOP/s -> compute-bound (expected, healthy)
    "prefill_poor_frac": 0.10,      # prefill < 10% of peak -> something is wrong (attention backend, fp32, CPU)
    "vram_frac_pressure": 0.90,     # peak allocated >= 90% of VRAM -> capacity pressure
}


def diagnose(m: dict, th: dict = THRESHOLDS) -> list[tuple[str, str]]:
    """Return [(verdict, evidence)] ordered by priority. `m` keys (missing keys skip their rule):
    device, offload_frac, busy_frac, decode_bw_frac, kv_slowdown, prefill_tflops_frac, vram_frac,
    alloc_retries, ooms, pcie_gbs."""
    out = []
    if m.get("device") == "cpu":
        out.append(("CPU", "model runs on the CPU: decode is bound by system-RAM bandwidth, prefill by CPU FLOPs"))
    if m.get("offload_frac", 0) > 0:
        out.append(("PCIe transfers (weight offload)",
                    f"{100 * m['offload_frac']:.0f}% of weights live off-GPU and cross PCIe "
                    f"(~{m.get('pcie_gbs', float('nan')):.0f} GB/s) every forward pass"))
    if m.get("vram_frac", 0) >= th["vram_frac_pressure"] or m.get("alloc_retries", 0) or m.get("ooms", 0):
        out.append(("VRAM capacity", f"peak allocated {100 * m.get('vram_frac', 0):.0f}% of VRAM, allocator retries="
                    f"{m.get('alloc_retries', 0)}, OOMs={m.get('ooms', 0)}"))
    if m.get("busy_frac") is not None and m["busy_frac"] < th["busy_frac_overhead"]:
        out.append(("Runtime overhead (CPU / kernel launch)",
                    f"GPU busy only {100 * m['busy_frac']:.0f}% of each decode step; the rest is Python/launch gaps"))
    if m.get("kv_slowdown") is not None and m["kv_slowdown"] >= th["kv_slowdown"]:
        out.append(("KV-cache growth / attention",
                    f"decode at long context is {m['kv_slowdown']:.2f}x slower than at short context"))
    if m.get("decode_bw_frac") is not None:
        if m["decode_bw_frac"] >= th["bw_frac_good"]:
            out.append(("Memory bandwidth (decode at the roofline)",
                        f"decode moves weights at {100 * m['decode_bw_frac']:.0f}% of measured bandwidth: "
                        "only fewer bytes (quantization) or more tokens per read (batching/speculation) help"))
        elif not any(v.startswith(("Runtime", "PCIe", "CPU")) for v, _ in out):
            out.append(("Memory bandwidth, poorly used",
                        f"decode reaches only {100 * m['decode_bw_frac']:.0f}% of bandwidth without an obvious "
                        "overhead cause: check kernels (dequant, non-fused ops) with the profiler"))
    if m.get("prefill_tflops_frac") is not None:
        f = m["prefill_tflops_frac"]
        if f >= th["prefill_compute_frac"]:
            out.append(("GPU compute (prefill)", f"prefill runs at {100 * f:.0f}% of peak TFLOP/s: compute-bound, healthy"))
        elif f < th["prefill_poor_frac"]:
            out.append(("Prefill inefficiency (attention backend / dtype / tiny model)",
                        f"prefill reaches only {100 * f:.0f}% of peak TFLOP/s"))
    return out or [("No dominant bottleneck found", "all probes within thresholds")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    from llmlab import DEFAULT_MODEL
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--short-context", type=int, default=128)
    ap.add_argument("--long-context", type=int, default=4096)
    ap.add_argument("--prefill", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--device-map", default=None, help="e.g. 'auto' together with --max-gpu-mem to force offload")
    ap.add_argument("--max-gpu-mem", default=None, help="e.g. 1GiB (only with --device-map auto)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, DynamicCache

    from llmlab.hardware import measure_bandwidth_gbs
    from llmlab.measure import save_result
    if not torch.cuda.is_available():
        print(diagnose({"device": "cpu"}))
        raise SystemExit("No CUDA GPU: verdict is CPU-bound by definition; see Lesson 13.4 for CPU probes.")

    # P2 ceilings first (before the model occupies memory)
    bw = measure_bandwidth_gbs(512)
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        x @ x
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(); s.record()
    for _ in range(10):
        x @ x
    e.record(); torch.cuda.synchronize()
    peak = 10 * 2 * 4096**3 / (s.elapsed_time(e) / 1e3) / 1e12
    h = torch.empty(256 * 2**20, dtype=torch.uint8).pin_memory()
    d = torch.empty_like(h, device="cuda")
    torch.cuda.synchronize(); t0 = time.perf_counter(); d.copy_(h); torch.cuda.synchronize()
    pcie = h.numel() / (time.perf_counter() - t0) / 1e9
    del x, h, d
    torch.cuda.empty_cache()

    kw = {"dtype": torch.bfloat16, "use_kernels": False}  # transformers 5.x auto-applies Hub kernels if `kernels` is installed; they need triton
    if args.device_map:
        kw["device_map"] = args.device_map
        if args.max_gpu_mem:
            kw["max_memory"] = {0: args.max_gpu_mem, "cpu": "8GiB"}
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    if not args.device_map:
        model = model.to("cuda")
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    wbytes = sum(p.numel() * p.element_size() for p in model.parameters())
    dmap = getattr(model, "hf_device_map", None) or {}
    off = sum(p.numel() for n, p in model.named_parameters() if p.device.type != "cuda") / params
    torch.cuda.reset_peak_memory_stats()

    @torch.no_grad()
    def decode_ms(ctx: int, steps: int, profile: bool = False):
        ids = torch.randint(1000, 30000, (1, ctx), device="cuda")
        cache = DynamicCache(config=model.config)
        out = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        nxt = out.logits[:, -1:].argmax(-1)
        for _ in range(3):
            nxt = model(nxt, past_key_values=cache, use_cache=True).logits[:, -1:].argmax(-1)
        torch.cuda.synchronize()
        prof = None
        if profile:
            from torch.profiler import ProfilerActivity
            prof = torch.profiler.profile(activities=[ProfilerActivity.CUDA])
            prof.__enter__()
        t0 = time.perf_counter()
        for _ in range(steps):
            nxt = model(nxt, past_key_values=cache, use_cache=True).logits[:, -1:].argmax(-1)
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) / steps * 1e3
        busy = None
        if prof is not None:
            prof.__exit__(None, None, None)
            k = sum(ev.time_range.elapsed_us() for ev in prof.events()
                    if ev.device_type == torch.autograd.DeviceType.CUDA)
            busy = k / steps / 1e3
        return wall, busy

    short_ms, _ = decode_ms(args.short_context, args.steps)
    _, busy_ms = decode_ms(args.short_context, 8, profile=True)
    long_ms, _ = decode_ms(args.long_context, args.steps)
    with torch.no_grad():
        ids = torch.randint(1000, 30000, (1, args.prefill), device="cuda")
        model(ids[:, :128], logits_to_keep=1)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        model(ids, logits_to_keep=1)
        torch.cuda.synchronize(); pre_s = time.perf_counter() - t0
    stats = torch.cuda.memory_stats()
    total = torch.cuda.get_device_properties(0).total_memory
    roof_ms = wbytes / (bw * 1e9) * 1e3
    m = {"device": "cuda", "offload_frac": off, "busy_frac": busy_ms / short_ms if busy_ms else None,
         "decode_bw_frac": roof_ms / short_ms, "kv_slowdown": long_ms / short_ms,
         "prefill_tflops_frac": 2 * params * args.prefill / pre_s / 1e12 / peak,
         "vram_frac": stats["allocated_bytes.all.peak"] / total, "alloc_retries": stats.get("num_alloc_retries", 0),
         "ooms": stats.get("num_ooms", 0), "pcie_gbs": pcie}
    print(f"model={args.model} params={params / 1e6:.0f}M weights={wbytes / 2**30:.2f} GiB  offloaded={100 * off:.0f}%"
          f"{'  device_map=' + str(set(dmap.values())) if dmap else ''}")
    print(f"P2 ceilings: copy bandwidth {bw:.0f} GB/s | bf16 matmul {peak:.1f} TFLOP/s | pinned H2D {pcie:.1f} GB/s")
    print(f"P3 decode @{args.short_context}: {short_ms:.2f} ms/token ({1e3 / short_ms:.0f} tok/s); bandwidth roofline "
          f"{roof_ms:.2f} ms/token -> {100 * m['decode_bw_frac']:.0f}% of roofline")
    if busy_ms:
        print(f"P4 GPU busy per decode token: {busy_ms:.2f} ms of {short_ms:.2f} ms ({100 * m['busy_frac']:.0f}%)")
    print(f"P5 decode @{args.long_context}: {long_ms:.2f} ms/token -> {m['kv_slowdown']:.2f}x the short-context time")
    print(f"P6 prefill {args.prefill} tokens: {pre_s * 1e3:.1f} ms = {args.prefill / pre_s:.0f} tok/s, "
          f"~{2 * params * args.prefill / pre_s / 1e12:.1f} TFLOP/s ({100 * m['prefill_tflops_frac']:.0f}% of peak)")
    print(f"P7 memory: peak allocated {stats['allocated_bytes.all.peak'] / 2**30:.2f} GiB of {total / 2**30:.2f} GiB "
          f"({100 * m['vram_frac']:.0f}%), alloc retries={m['alloc_retries']}, OOMs={m['ooms']}")
    print("\nVERDICT (highest priority first):")
    for i, (v, ev) in enumerate(diagnose(m), 1):
        print(f"  {i}. {v}: {ev}")
    save_result("m13_diagnose", m, {"model": args.model, "dtype": "bf16", "device_map": args.device_map,
                                    "max_gpu_mem": args.max_gpu_mem, "short": args.short_context,
                                    "long": args.long_context, "prefill": args.prefill}, include_hardware=False)


if __name__ == "__main__":
    main()

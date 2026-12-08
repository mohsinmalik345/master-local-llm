"""Command-line front end of the optimization platform.

Examples:
  python cli.py --model Llama-3.1-8B --hw nvidia --vram 8 --gpu-bandwidth 272 --ram 32 --ram-bandwidth 60
  python cli.py --model Qwen/Qwen2.5-7B-Instruct --hw nvidia --vram 24 --gpu-bandwidth 936 --users 8
  python cli.py --hw auto --gpu-bandwidth 134          # this machine (bandwidth is not auto-detectable)
"""
import argparse
import json
import sys

import llmlab
from llmlab import hardware

from platform_core import KV_DTYPES, Hardware, analyze, detect_hardware, load_measured, load_model_spec


def build_hardware(a) -> Hardware:
    if a.hw == "auto":
        hw = detect_hardware(hardware.collect())
        if a.measure_bandwidth:
            hw.gpu_bandwidth_gbs = hardware.measure_bandwidth_gbs()  # needs CUDA; run via tools/gpu_lock_run.py
        for field, val in [("gpu_vram_gib", a.vram), ("n_gpus", a.n_gpus), ("gpu_bandwidth_gbs", a.gpu_bandwidth),
                           ("ram_gib", a.ram), ("ram_bandwidth_gbs", a.ram_bandwidth), ("os", a.os),
                           ("compute_capability", a.cc)]:
            if val is not None:
                setattr(hw, field, val)
        return hw
    return Hardware(a.hw, a.vram or 0.0, a.n_gpus or 1, a.gpu_bandwidth, a.ram or 32.0, a.ram_bandwidth,
                    a.os or "linux", a.cc, "custom")


def print_report(r: dict, measured: dict) -> None:
    m, hw, q = r["model"], r["hardware"], r["request"]
    print(f"MODEL     {m['name']}  params={m['params'] / 1e9:.2f}B layers={m['layers']} kv_heads={m['kv_heads']} "
          f"native_ctx={m['native_ctx']}")
    print(f"HARDWARE  {hw['name']} kind={hw['kind']} {hw['n_gpus']}x{hw['gpu_vram_gib']:.1f} GiB "
          f"gpu_bw={hw['gpu_bandwidth_gbs']} GB/s ram={hw['ram_gib']:.0f} GiB ram_bw={hw['ram_bandwidth_gbs']} GB/s "
          f"os={hw['os']}")
    print(f"REQUEST   context={q['context']} users={q['users']} kv={q['kv_dtype']} use={q['use_case']}\n")
    for k, v in r["answers"].items():
        print(f"{k.replace('_', ' ').upper():<20} {v}")
    print("\nRANKED FORMATS (quality tier first, then speed; decode = THEORETICAL upper bound, real engines reach "
          "~50-85%)")
    print(f"{'format':<15}{'quality':<17}{'placement':<14}{'weights':>8}{'KV':>7}{'total':>8}{'budget':>8}"
          f"{'max_ctx':>9}  decode tok/s bound")
    for x in r["quants"]:
        b = ", ".join(f"{k}={v}" for k, v in x["decode_tok_s_upper_bound"].items()) or "-"
        place = x["placement"] + (f" ngl={x['ngl']}" if x["ngl"] is not None else "")
        print(f"{x['format']:<15}{x['quality']:<17}{place:<14}{x['weights_gib']:>8.2f}{x['kv_gib']:>7.2f}"
              f"{x['total_gib']:>8.2f}{x['budget_gib'] if x['budget_gib'] else '-':>8}{x['max_context']:>9}  {b}")
    print(f"\nKV CACHE (GiB, {q['users']} user(s))   " + "".join(f"{d:>9}" for d in KV_DTYPES))
    for row in r["kv_table"]:
        print(f"  {row['context']:>8} tokens            " + "".join(f"{row[d + '_gib']:>9.3f}" for d in KV_DTYPES))
    print("\nBENCHMARK PLAN")
    for i, s in enumerate(r["bench_plan"], 1):
        print(f"  {i}. {s['step']}\n     {s['cmd']}")
    print("\nMEASURED RESULTS (from ~/llm-lab/results)")
    for name, recs in measured.items():
        print(f"  {name}: {len(recs)} record(s)")
        for rec in recs[-3:]:
            print("    " + json.dumps({k: v for k, v in rec.items() if k.startswith("result.")})[:200])
    for w in r["warnings"]:
        print(f"WARNING: {w}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=llmlab.DEFAULT_MODEL, help="llmlab.vram.EXAMPLES name or HF repo id")
    p.add_argument("--manual", help="JSON ModelSpec fields, e.g. '{\"name\":\"x\",\"params\":7e9,...}'")
    p.add_argument("--hw", choices=["auto", "nvidia", "apple", "cpu"], default="auto")
    p.add_argument("--vram", type=float, help="GiB per GPU (apple: GPU-usable share; default 70%% of --ram)")
    p.add_argument("--n-gpus", type=int)
    p.add_argument("--gpu-bandwidth", type=float, help="GB/s per GPU (datasheet or measured)")
    p.add_argument("--measure-bandwidth", action="store_true", help="auto: measure GPU copy bandwidth (uses GPU)")
    p.add_argument("--ram", type=float, help="system RAM GiB")
    p.add_argument("--ram-bandwidth", type=float, help="system RAM GB/s (CPU decode / partial offload bound)")
    p.add_argument("--os", choices=["linux", "windows", "wsl", "mac"])
    p.add_argument("--cc", type=float, help="CUDA compute capability, e.g. 8.9")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--users", type=int, default=1, help="concurrent sequences sharing the GPU")
    p.add_argument("--kv-dtype", choices=list(KV_DTYPES) + ["fp8"], default="fp16")
    p.add_argument("--use-case", choices=["chat", "serve", "finetune"], default="chat")
    p.add_argument("--json", action="store_true", help="print the full analysis as JSON")
    a = p.parse_args(argv)
    try:
        spec, native = load_model_spec(a.model, json.loads(a.manual) if a.manual else None)
        hw = build_hardware(a)
        r = analyze(spec, hw, a.context, a.users, a.kv_dtype, a.use_case, native)
    except (ValueError, RuntimeError, TypeError) as e:
        sys.exit(f"error: {e}")
    measured = load_measured(spec.name)
    if a.json:
        print(json.dumps({**r, "measured": measured}, indent=1, default=str))
    else:
        print_report(r, measured)


if __name__ == "__main__":
    main()

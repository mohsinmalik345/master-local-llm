"""Lesson 3.3/3.4: profile one prefill forward and one decode step of a small model with torch.profiler.

Prints the top operators by GPU time, counts how many GPU kernels one decode step launches, and writes a
Chrome/Perfetto trace you can open at https://ui.perfetto.dev (or chrome://tracing).

Run:  python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/profile_forward.py
"""
import argparse
import sys

try:
    import torch
    from torch.profiler import ProfilerActivity, profile
    from transformers import AutoModelForCausalLM
except ImportError as e:
    sys.exit(f"Missing package ({e.name}): pip install torch transformers")

from llmlab import DEFAULT_MODEL
from llmlab.paths import results_dir


def kernels_in(prof):
    return [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt-tokens", type=int, default=256)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU: this profile is about GPU kernels. On CPU use ProfilerActivity.CPU only.")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to("cuda").eval()
    ids = torch.randint(100, 20000, (1, args.prompt_tokens), device="cuda")
    with torch.no_grad():
        out = model(ids, use_cache=True)  # warm-up (cuBLAS handles, algorithm selection)
        torch.cuda.synchronize()

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof_prefill:
            out = model(ids, use_cache=True)
            torch.cuda.synchronize()
        nxt = out.logits[:, -1:].argmax(-1)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof_decode:
            model(nxt, past_key_values=out.past_key_values, use_cache=True)
            torch.cuda.synchronize()

    for name, prof in [("PREFILL", prof_prefill), ("DECODE (1 token)", prof_decode)]:
        ks = kernels_in(prof)
        gpu_us = sum(k.device_time for k in ks)
        print(f"\n===== {name}: {len(ks)} GPU kernels, total kernel time {gpu_us / 1e3:.2f} ms =====")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12, max_name_column_width=40))
    trace = results_dir() / "m03_profile_decode_trace.json"
    prof_decode.export_chrome_trace(str(trace))
    print(f"Chrome trace of the decode step: {trace}")


if __name__ == "__main__":
    main()

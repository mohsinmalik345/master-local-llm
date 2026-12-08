"""Lesson 9.4 -- profile Transformers decode with torch.profiler: where do the ~40 ms per token go?

Run (through the lab lock):
  ~/llm-lab/venv/Scripts/python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python \
      modules/09-runtimes/code/hf_profile_decode.py --steps 16

Prints wall time per decode step, total GPU kernel time per step, kernel launches per step, and the top operators.
If GPU time per step << wall time per step, the GPU is idle most of the time: decode is CPU/launch-bound.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from llmlab import DEFAULT_MODEL  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--trace", help="optional path for a Chrome/Perfetto trace (.json)")
    args = ap.parse_args()
    import torch
    from torch.profiler import ProfilerActivity, profile
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        sys.exit("This profile needs a CUDA GPU (it compares GPU kernel time with wall time).")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    enc = tok.apply_chat_template([{"role": "user", "content": "Tell me about GPUs."}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to("cuda")
    greedy = dict(do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)
    model.generate(**enc, max_new_tokens=8, **greedy)  # warm-up

    n = args.steps
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = model.generate(**enc, max_new_tokens=n, min_new_tokens=n, **greedy)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t
    events = prof.key_averages()
    # Count only device-side kernel events: CPU ops also carry their kernels' time, so summing all events double-counts.
    gpu_us = sum(e.self_device_time_total for e in events
                 if e.device_type == torch.autograd.DeviceType.CUDA and not getattr(e, "is_user_annotation", False))
    launches = sum(e.count for e in events if e.key in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC"))
    print(f"{out.shape[1] - enc['input_ids'].shape[1]} new tokens (1 prefill + {n - 1} decode steps)")
    print(f"wall time per token      : {wall / n * 1e3:.1f} ms  ({n / wall:.1f} tok/s)")
    print(f"GPU kernel time per token: {gpu_us / n / 1e3:.2f} ms  -> GPU busy {100 * gpu_us / 1e6 / wall:.0f}% of the time")
    print(f"kernel launches per token: {launches / n:.0f}")
    print("\nTop operators by self CPU time:")
    print(events.table(sort_by="self_cpu_time_total", row_limit=8, max_name_column_width=40))
    if args.trace:
        prof.export_chrome_trace(args.trace)
        print("trace written to", args.trace, "(open in https://ui.perfetto.dev)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()

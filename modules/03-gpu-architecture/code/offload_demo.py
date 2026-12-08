"""Lesson 3.5: what CPU offloading costs. Same model, same prompt, three placements:

  gpu      all weights in VRAM
  split    Accelerate big-model inference: max_memory caps the GPU, remaining layers live in CPU RAM and are
           copied to the GPU over PCIe on every forward pass (Transformers/Accelerate behaviour)
  cpu      everything on the CPU (no PCIe traffic, CPU RAM bandwidth + CPU FLOPS)

Run:  python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/offload_demo.py
"""
import argparse
import sys

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as e:
    sys.exit(f"Missing package ({e.name}): pip install torch transformers accelerate")

from llmlab import DEFAULT_MODEL
from llmlab.measure import cuda_memory, save_result, time_generate


def run(model_name, placement, gpu_mib, tok, new_tokens):
    # use_kernels=False: transformers 5.x otherwise tries Hub kernels (liger) when device_map is given, and those
    # need Triton, which is not available on Windows.
    kw = {"dtype": torch.bfloat16, "use_kernels": False}
    if placement == "gpu":
        kw["device_map"] = {"": 0}
    elif placement == "split":
        kw.update(device_map="auto", max_memory={0: f"{gpu_mib}MiB", "cpu": "6GiB"})
    else:
        kw["device_map"] = {"": "cpu"}
    with cuda_memory() as mem:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()
    devmap = getattr(model, "hf_device_map", {"": next(model.parameters()).device})
    on_cpu = sum(1 for v in devmap.values() if str(v) == "cpu")
    dev = "cuda" if placement != "cpu" else "cpu"
    enc = tok("Explain what a GPU memory hierarchy is.", return_tensors="pt").to(dev)
    time_generate(model, enc.input_ids, enc.attention_mask, max_new_tokens=4, do_sample=False)  # warm-up
    r = time_generate(model, enc.input_ids, enc.attention_mask, max_new_tokens=new_tokens,
                      min_new_tokens=new_tokens, do_sample=False)
    vram_gib = mem.get("end_gb", 0.0)
    print(f"{placement:6s} modules on CPU: {on_cpu:3d}/{len(devmap):3d}  weights in VRAM {vram_gib:5.2f} GiB  "
          f"TTFT {r['ttft_s'] * 1e3:7.1f} ms  decode {r['decode_tok_s']:6.1f} tok/s")
    del model
    torch.cuda.empty_cache()
    return {"placement": placement, "cpu_modules": on_cpu, "vram_gib": vram_gib, **r}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--gpu-mib", type=int, default=500, help="GPU budget for the 'split' run")
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--placements", default="gpu,split,cpu")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU: offloading moves weights between CPU and GPU, so it needs a GPU.")
    try:
        import accelerate  # noqa: F401  (device_map='auto' needs it)
    except ImportError:
        sys.exit("device_map='auto' needs accelerate: pip install accelerate")
    tok = AutoTokenizer.from_pretrained(args.model)
    for p in args.placements.split(","):
        r = run(args.model, p, args.gpu_mib, tok, args.new_tokens)
        save_result("m03_offload", r, {"model": args.model, "dtype": "bf16", "gpu_mib": args.gpu_mib,
                                       "new_tokens": args.new_tokens, "framework": "transformers+accelerate"})


if __name__ == "__main__":
    main()

"""Lesson 6.3: measure real VRAM of a Transformers model at several context lengths and compare every term with
llmlab.vram.estimate.

What is measured (all on GPU 0):
  other_gib       memory used by OTHER processes before we start (nvidia-smi), subtracted from everything
  context_gib     CUDA context + lazily loaded kernels/libraries = device used - other - PyTorch reserved
  weights_gib     torch.cuda.memory_allocated() right after loading the model
  kv_gib          exact bytes of the K/V tensors inside the returned DynamicCache
  act_peak_gib    peak allocated during prefill - weights - kv  (transient activations + temporaries)
  reserved_gib    what PyTorch's caching allocator holds (allocated + cached free blocks = fragmentation/caching)
  device_gib      total this process uses on the device (what nvidia-smi would attribute to us)

Run it through the lab lock:
    python tools/gpu_lock_run.py python modules/06-vram-calculation/code/calibrate_transformers.py
"""
import argparse
import gc
import subprocess

import llmlab
from llmlab import vram
from llmlab.measure import save_result

GiB = 2**30


def repeat_kv_for_sdpa() -> None:
    """Windows torch wheels ship no FlashAttention kernel. Transformers asks SDPA for native GQA (enable_gqa=True),
    which the memory-efficient kernel does not support, so SDPA falls back to the MATH kernel and materialises a
    heads x n x n score matrix (2.2 GiB extra at 4K tokens for Qwen2.5-0.5B, measured in Lesson 6.3). Repeating the
    K/V heads first lets SDPA use the memory-efficient kernel. Harmless on Linux."""
    import transformers.integrations.sdpa_attention as sdpa
    sdpa.use_gqa_in_sdpa = lambda *args, **kwargs: False


def nvidia_smi_used_gib() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return float(out.split()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def kv_bytes(cache) -> int:
    """Bytes held by every K and V tensor of a transformers 5.x Cache object."""
    total = 0
    for layer in cache.layers:
        for t in (getattr(layer, "keys", None), getattr(layer, "values", None)):
            if t is not None and hasattr(t, "numel"):
                total += t.numel() * t.element_size()
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=llmlab.DEFAULT_MODEL)
    p.add_argument("--contexts", nargs="+", type=int, default=[1024, 4096, 8192, 16384, 32768])
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    p.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--native-gqa", action="store_true",
                   help="keep Transformers' enable_gqa SDPA path (math-kernel fallback on Windows)")
    a = p.parse_args()
    if not a.native_gqa:
        repeat_kv_for_sdpa()

    other = nvidia_smi_used_gib()  # read BEFORE torch creates a CUDA context
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("This calibration needs a CUDA GPU (torch.cuda.is_available() is False). "
                         "On CPU/Apple, use the llama.cpp calibration (calibrate_llamacpp.py) instead.")
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.zeros(1, device="cuda")  # create the context
    free, total = torch.cuda.mem_get_info()
    other = other if other is not None else 0.0
    bare_context = (total - free) / GiB - other - torch.cuda.memory_reserved() / GiB
    smi = nvidia_smi_used_gib()  # cross-check: the driver's view of the same moment
    if smi is not None:
        print(f"nvidia-smi after context creation: {smi - other:.3f} GiB above the other processes")

    dtype = getattr(torch, a.dtype)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, attn_implementation=a.attn).to("cuda").eval()
    weights = torch.cuda.memory_allocated() / GiB
    spec = vram.from_hf_config(AutoConfig.from_pretrained(a.model).to_dict(), name=a.model,
                               params=sum(p.numel() for p in model.parameters()))
    print(f"GPU: {torch.cuda.get_device_name()}  total {total / GiB:.2f} GiB, other processes {other:.2f} GiB")
    print(f"bare CUDA context: {bare_context:.3f} GiB   weights allocated: {weights:.3f} GiB "
          f"(predicted {vram.weight_bytes(spec, 'bf16') / GiB:.3f})\n")

    hdr = (f"{'ctx':>6} | {'KV meas':>8} {'KV pred':>8} | {'act meas':>8} {'act pred':>8} | {'reserved':>8} | "
           f"{'non-torch':>9} | {'device':>7} {'pred':>6} {'err%':>6}")
    print(hdr + "\n" + "-" * len(hdr))
    gen = torch.Generator().manual_seed(0)
    for ctx in a.contexts:
        ids = torch.randint(0, spec.vocab - 1000, (1, ctx), generator=gen).to("cuda")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.inference_mode():
                out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
                # one decode step so the measurement includes the first generated token's KV append
                nxt = out.logits[:, -1:].argmax(-1)
                out = model(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True)
        except torch.OutOfMemoryError:
            print(f"{ctx:>6} | OOM")
            break
        torch.cuda.synchronize()
        kv = kv_bytes(out.past_key_values) / GiB
        peak = torch.cuda.max_memory_allocated() / GiB
        reserved = torch.cuda.max_memory_reserved() / GiB
        free, _ = torch.cuda.mem_get_info()
        device = (total - free) / GiB - other
        non_torch = device - torch.cuda.memory_reserved() / GiB
        act = peak - weights - kv
        est = vram.estimate(spec, "bf16", context=ctx + 1, kv_dtype="bf16", runtime_overhead_gib=0.6,
                            attention=a.attn)
        act_pred = vram.activation_bytes(spec, ctx, attention=a.attn) / GiB
        # 'device' can only be read after the step; PyTorch keeps the peak reserved pool, so device ~ peak footprint
        err = 100 * (est.total_gib - device) / device
        print(f"{ctx:>6} | {kv:8.3f} {est.kv_cache_gib:8.3f} | {act:8.3f} {act_pred:8.3f} | {reserved:8.3f} | "
              f"{non_torch:9.3f} | {device:7.3f} {est.total_gib:6.2f} {err:+6.1f}")
        if not a.no_save:
            save_result("vram_calibration", {
                "kv_gib": kv, "kv_pred_gib": est.kv_cache_gib, "act_peak_gib": act, "act_pred_gib": act_pred,
                "weights_gib": weights, "peak_alloc_gib": peak, "reserved_gib": reserved, "non_torch_gib": non_torch,
                "bare_context_gib": bare_context, "device_gib": device, "pred_total_gib": est.total_gib,
                "error_pct": err}, {"framework": "transformers", "model": a.model, "dtype": a.dtype, "attn": a.attn,
                                    "native_gqa_sdpa": a.native_gqa,
                                    "context": ctx, "batch": 1, "kv_dtype": a.dtype})
        del out, ids
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

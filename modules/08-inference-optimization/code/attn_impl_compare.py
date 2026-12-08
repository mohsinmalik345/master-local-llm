"""Lesson 8.1 -- Hugging Face `attn_implementation` options on a real model, with torch.profiler.

Loads the model once and switches attention with model.set_attn_implementation(), then for each option measures
prefill latency at several prompt lengths, decode speed and peak memory, and (with --profile) shows which CUDA
kernels actually ran. Options that cannot run here (flash_attention_2/3/4 need the flash-attn package and
a supported GPU/OS; flex_attention needs torch.compile with Triton) are reported, not hidden.

Run (via the lock):
    python tools/gpu_lock_run.py python modules/08-inference-optimization/code/attn_impl_compare.py
    ... --impls eager sdpa --profile
"""
from __future__ import annotations

import argparse
import contextlib

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AttentionInterface, AttentionMaskInterface, AutoModelForCausalLM
from transformers.integrations.sdpa_attention import repeat_kv
from transformers.masking_utils import sdpa_mask

from llmlab import DEFAULT_MODEL
from llmlab.measure import cuda_memory, save_result, time_generate, timer

IMPLS = ["eager", "sdpa", "sdpa_repeat_kv", "sdpa_cudnn", "flex_attention", "flash_attention_2",
         "flash_attention_3", "flash_attention_4"]


def _sdpa_repeat_kv(module, query, key, value, attention_mask, dropout=0.0, scaling=None, backend=None, **kwargs):
    """Custom attention for the AttentionInterface: expand GQA KV heads ourselves, then call SDPA WITHOUT
    enable_gqa. On CUDA, Transformers' "sdpa" passes enable_gqa=True when there is no mask; in torch 2.8 only the
    flash and math backends accept that, and flash is not compiled into Windows wheels -> math. Repeating KV costs
    memory (n_rep x the K/V tensors of one layer) but unlocks the efficient / cuDNN kernels."""
    n_rep = query.shape[1] // key.shape[1]
    k, v = repeat_kv(key, n_rep), repeat_kv(value, n_rep)
    causal = attention_mask is None and query.shape[2] > 1
    ctx = sdpa_kernel(backend) if backend is not None else contextlib.nullcontext()
    with ctx:
        out = F.scaled_dot_product_attention(query, k, v, attn_mask=attention_mask, is_causal=causal, scale=scaling)
    return out.transpose(1, 2).contiguous(), None


AttentionInterface.register("sdpa_repeat_kv", _sdpa_repeat_kv)
AttentionInterface.register("sdpa_cudnn", lambda *a, **k: _sdpa_repeat_kv(*a, backend=SDPBackend.CUDNN_ATTENTION, **k))
AttentionMaskInterface.register("sdpa_repeat_kv", sdpa_mask)
AttentionMaskInterface.register("sdpa_cudnn", sdpa_mask)


def pick_device(arg):
    if arg != "auto":
        return arg
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--impls", nargs="+", default=IMPLS)
    ap.add_argument("--prompt-lens", type=int, nargs="+", default=[512, 2048, 8192])
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--profile", action="store_true", help="torch.profiler table of a 2048-token prefill")
    args = ap.parse_args()
    device = pick_device(args.device)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    print(f"model={args.model} device={device} dtype={dtype} default attn={model.config._attn_implementation}")
    vocab = model.config.vocab_size
    print(f"{'impl':<18}{'prompt':>7}{'prefill ms':>11}{'prefill tok/s':>14}{'peak GiB':>9}{'decode tok/s':>13}")
    for impl in args.impls:
        try:
            model.set_attn_implementation(impl)
        except (ValueError, ImportError, RuntimeError) as e:
            print(f"{impl:<18} unavailable: {str(e).splitlines()[0][:110]}")
            continue
        for n in args.prompt_lens:
            ids = torch.randint(1000, vocab - 1000, (1, n), device=device)
            try:
                with torch.no_grad():
                    model(ids[:, :64])                         # warm-up kernels for this impl
                    with cuda_memory() as mem, timer() as t:
                        model(ids, logits_to_keep=1)           # prefill only; logits for the last position
                    g = time_generate(model, ids, torch.ones_like(ids), max_new_tokens=args.new_tokens,
                                      do_sample=False, min_new_tokens=args.new_tokens)
            except (RuntimeError, torch.OutOfMemoryError) as e:   # OOM / kernel errors (flex without triton...)
                print(f"{impl:<18}{n:>7}  failed: {str(e).splitlines()[0][:90]}")
                torch.cuda.empty_cache() if device == "cuda" else None
                continue
            peak = mem.get("peak_gb", float("nan"))
            print(f"{impl:<18}{n:>7}{t['s'] * 1e3:11.1f}{n / t['s']:14.0f}{peak:9.2f}{g['decode_tok_s']:13.1f}")
            save_result("m08_attn_impl", {"prefill_ms": t["s"] * 1e3, "peak_gb": peak, "decode_tok_s": g["decode_tok_s"]},
                        {"model": args.model, "impl": impl, "prompt": n, "dtype": str(dtype), "batch": 1,
                         "new_tokens": args.new_tokens, "kv": "DynamicCache bf16", "greedy": True}, include_hardware=False)
    if args.profile and device == "cuda":
        from torch.profiler import ProfilerActivity, profile
        ids = torch.randint(1000, vocab - 1000, (1, 2048), device=device)
        for impl in ("eager", "sdpa", "sdpa_cudnn"):
            model.set_attn_implementation(impl)
            with torch.no_grad():
                model(ids, logits_to_keep=1)
                torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    model(ids, logits_to_keep=1)
                    torch.cuda.synchronize()
            print(f"\n--- {impl}: 2048-token prefill, top CUDA ops ---")
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=8, max_name_column_width=50))


if __name__ == "__main__":
    main()

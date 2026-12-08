"""Prefill vs decode on a real model: time-to-first-token grows with the prompt, per-token decode speed barely
moves -- and the KV cache grows linearly.  Lesson 2.5.

Run (loads the model, so use the lab lock):
  python tools/gpu_lock_run.py python modules/02-transformer-architecture/code/prefill_vs_decode.py
  ... --attn sdpa_repeat_kv     # work around the Windows-wheel GQA fallback described in Lesson 2.5
"""
from __future__ import annotations

import argparse
import sys

import torch

import llmlab
from llmlab import vram
from llmlab.measure import cuda_memory, save_result, time_generate


def sdpa_repeat_kv(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Attention for transformers' AttentionInterface: repeat the K/V heads explicitly, then call SDPA WITHOUT
    enable_gqa. transformers' built-in 'sdpa' path passes enable_gqa=True when there is no mask; on PyTorch builds
    without the FlashAttention kernel (e.g. the Windows wheels) that forces the O(n^2)-memory math backend, while
    the memory-efficient kernel accepts repeated heads.  query: [B, H, T, d]; key/value: [B, H_kv, S, d]."""
    from transformers.integrations.sdpa_attention import repeat_kv
    key, value = repeat_kv(key, module.num_key_value_groups), repeat_kv(value, module.num_key_value_groups)
    causal = attention_mask is None and query.shape[2] > 1      # prefill without padding; decode needs no mask
    out = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask,
                                                           is_causal=causal, scale=scaling)
    return out.transpose(1, 2).contiguous(), None              # [B, T, H, d], as transformers expects


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=llmlab.DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--prompt-lengths", type=int, nargs="+", default=[32, 256, 1024, 4096, 8192])
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager", "sdpa_repeat_kv"])
    args = ap.parse_args()
    try:
        from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
        from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    except ImportError:
        sys.exit("pip install transformers")
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print("note: running on CPU; numbers will be much slower but the prefill/decode pattern is the same")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.attn == "sdpa_repeat_kv":
        AttentionInterface.register("sdpa_repeat_kv", sdpa_repeat_kv)
        AttentionMaskInterface.register("sdpa_repeat_kv", sdpa_mask)   # build masks exactly like 'sdpa'
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation=args.attn).to(device).eval()
    spec = vram.from_hf_config(model.config.to_dict())
    filler = "The quick brown fox jumps over the lazy dog. " * 2000
    base = tok(filler, return_tensors="pt").input_ids

    time_generate(model, base[:, :32].to(device), max_new_tokens=8, do_sample=False)  # warm-up (CUDA init, kernels)
    print(f"{args.model} ({dtype}, {device}, attn '{model.config._attn_implementation}'), "
          f"{args.new_tokens} new tokens, greedy")
    print(f"{'prompt':>7} {'TTFT ms':>8} {'prefill tok/s':>13} {'decode tok/s':>12} {'ms/token':>9} {'KV cache MiB':>12} {'peak GiB':>9}")
    for n in args.prompt_lengths:
        ids = base[:, :n].to(device)
        with cuda_memory() as mem:  # peak tensor memory during the call (empty dict on CPU)
            r = time_generate(model, ids, torch.ones_like(ids), max_new_tokens=args.new_tokens, do_sample=False,
                              min_new_tokens=args.new_tokens)
        r["peak_gib"] = mem.get("peak_gb", 0.0)
        kv_mib = vram.kv_cache_bytes(spec, n + args.new_tokens, "bf16") / 2**20
        print(f"{n:7d} {r['ttft_s'] * 1e3:8.1f} {r['prefill_tok_s']:13,.0f} {r['decode_tok_s']:12.1f} "
              f"{1e3 / r['decode_tok_s']:9.2f} {kv_mib:12.1f} {r['peak_gib']:9.2f}")
        save_result("m02_prefill_vs_decode", r, {"model": args.model, "revision": "main", "dtype": str(dtype),
                    "device": device, "framework": "transformers", "prompt_tokens": n, "new_tokens": args.new_tokens,
                    "batch": 1, "kv_dtype": "bf16", "decoding": "greedy", "attn": args.attn}, include_hardware=(n == args.prompt_lengths[0]))


if __name__ == "__main__":
    main()

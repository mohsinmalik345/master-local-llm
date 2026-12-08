"""Lesson 8.3 -- Static KV cache, torch.compile and CUDA graphs in Hugging Face generate().

Decode of a small model at batch 1 is dominated by *launch overhead*: hundreds of tiny kernels per token,
each launched by Python. Two fixes:
  * CUDA graphs: record the kernel sequence once, replay it with one launch. Needs static shapes and static
    memory addresses -> a pre-allocated StaticCache instead of the growing DynamicCache.
  * torch.compile (Inductor): fuses elementwise ops into fewer, generated Triton kernels; mode="reduce-overhead"
    also wraps the result in CUDA graphs. Inductor on GPU needs the `triton` package.

Variants measured (each prints its error honestly if this platform cannot run it):
  dynamic                 DynamicCache, eager PyTorch (the default)
  static                  StaticCache, compilation disabled
  static+inductor         StaticCache + generate()'s automatic torch.compile (inductor, reduce-overhead)
  static+cudagraphs       StaticCache + torch.compile(backend="cudagraphs"): CUDA graphs only, no Triton needed

Run (via the lock):
    python tools/gpu_lock_run.py python modules/08-inference-optimization/code/compile_static_cache.py
"""
from __future__ import annotations

import argparse
import importlib.util
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.configuration_utils import CompileConfig

from llmlab import DEFAULT_MODEL
from llmlab.measure import save_result, time_generate


def run(model, ids, mask, new_tokens, reps, **kw):
    first = time.perf_counter()
    out = time_generate(model, ids, mask, max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False, **kw)
    first = time.perf_counter() - first                    # includes compilation / graph capture
    best = max((time_generate(model, ids, mask, max_new_tokens=new_tokens, min_new_tokens=new_tokens,
                              do_sample=False, **kw) for _ in range(reps)), key=lambda r: r["decode_tok_s"])
    return first, best, out["output_ids"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--variants", nargs="+", default=["dynamic", "static", "static+inductor", "static+cudagraphs"])
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA graphs and generate()'s auto-compile need a CUDA GPU; on CPU only 'dynamic'/'static' apply.")
    print(f"torch {torch.__version__}; triton installed: {importlib.util.find_spec('triton') is not None}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    msgs = [{"role": "user", "content": "Explain in three sentences why GPUs are good at matrix multiplication."}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
    ids, mask = enc["input_ids"], enc["attention_mask"]
    ref = None
    print(f"prompt tokens={ids.shape[1]} new tokens={args.new_tokens} (greedy)")
    print(f"{'variant':<20}{'1st call s':>11}{'TTFT ms':>9}{'decode tok/s':>13}  same tokens as dynamic?")
    for v in args.variants:
        kw = {}
        if v.startswith("static"):
            kw["cache_implementation"] = "static"
            kw["max_cache_len"] = 512
        if v == "static":
            kw["disable_compile"] = True
        if v == "static+cudagraphs":
            kw["compile_config"] = CompileConfig(backend="cudagraphs", mode=None, fullgraph=False)
        try:
            first, best, out = run(model, ids, mask, args.new_tokens, args.reps, **kw)
        except Exception as e:  # noqa: BLE001 -- compile failures surface as many exception types
            print(f"{v:<20} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:100]}")
            torch._dynamo.reset()
            continue
        same = "-" if ref is None else str(torch.equal(out, ref))
        ref = out if ref is None else ref
        print(f"{v:<20}{first:11.2f}{best['ttft_s'] * 1e3:9.1f}{best['decode_tok_s']:13.1f}  {same}")
        save_result("m08_compile_static", {"first_call_s": first, "ttft_s": best["ttft_s"],
                                           "decode_tok_s": best["decode_tok_s"]},
                    {"model": args.model, "variant": v, "dtype": "bf16", "batch": 1, "prompt": ids.shape[1],
                     "new_tokens": args.new_tokens}, include_hardware=False)
        torch._dynamo.reset()


if __name__ == "__main__":
    main()

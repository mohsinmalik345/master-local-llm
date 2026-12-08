"""P4 / Lesson 7.5 -- KV-cache experiments in Hugging Face Transformers. Results go to
~/llm-lab/results/kv_cache_experiment.jsonl via llmlab.measure.save_result.

Parts (run them separately to keep each locked GPU job short):
  context   KV bytes (measured from the cache tensors vs predicted), peak memory, prefill time and decode tok/s
            at 1K..32K tokens of context
  kvdtype   accuracy cost of a lower-precision KV cache: teacher-forced next-token log-probs on wikitext-2 with a
            BF16 cache vs QuantizedCache (fp8 / quanto int4 / int2 / hqq int4): KL divergence, top-1 agreement, PPL
  batch     batched generation: aggregate tokens/s and memory vs batch size

    python tools/gpu_lock_run.py python projects/p4-kv-cache-experiment/kv_experiment_hf.py --part context
    python tools/gpu_lock_run.py python projects/p4-kv-cache-experiment/kv_experiment_hf.py --part kvdtype
    python tools/gpu_lock_run.py python projects/p4-kv-cache-experiment/kv_experiment_hf.py --part batch
"""
from __future__ import annotations

import argparse
import gc
import math

import torch
import torch.nn.functional as F

import llmlab
from llmlab import vram
from llmlab.measure import cuda_memory, save_result, time_generate, timer
from llmlab.paths import lab_home

NAME = "kv_cache_experiment"


def repeat_kv_for_sdpa() -> None:
    """Windows torch wheels ship no FlashAttention kernel. Transformers asks SDPA for native GQA (enable_gqa=True),
    which the memory-efficient kernel does not support, so SDPA falls back to the MATH kernel and materialises a
    heads x n x n score matrix (2.2 GiB extra at 4K tokens for Qwen2.5-0.5B, measured in Lesson 6.3). Repeating the
    K/V heads first lets SDPA use the memory-efficient kernel. Harmless on Linux."""
    import transformers.integrations.sdpa_attention as sdpa
    sdpa.use_gqa_in_sdpa = lambda *args, **kwargs: False


def text_ids(tok, n: int) -> torch.Tensor:
    path = lab_home() / "data" / "wikitext-2-raw-test.txt"
    if not path.exists():
        raise SystemExit(f"missing {path} (wikitext-2 raw test split as plain text; see ENVIRONMENT_SETUP)")
    ids = tok(path.read_text(encoding="utf-8"), return_tensors="pt").input_ids
    reps = math.ceil(n / ids.shape[1])
    return ids.repeat(1, reps)[:, :n]  # shortcut: repeats the 290K-token text only if n exceeds it


def cache_tensor_bytes(cache) -> int:
    total = 0
    for layer in cache.layers:
        for t in (getattr(layer, "keys", None), getattr(layer, "values", None)):
            if isinstance(t, torch.Tensor):
                total += t.numel() * t.element_size()
    return total


def part_context(model, tok, spec, a):
    from transformers import DynamicCache
    print(f"{'ctx':>6} | {'KV meas MiB':>11} {'KV pred MiB':>11} | {'peak alloc GiB':>14} | {'prefill tok/s':>13} | "
          f"{'decode tok/s':>12}")
    for ctx in a.contexts:
        ids = text_ids(tok, ctx).to("cuda")
        gc.collect()
        torch.cuda.empty_cache()
        try:
            cache = DynamicCache(config=model.config)
            with cuda_memory() as mem:
                r = time_generate(model, ids, torch.ones_like(ids), max_new_tokens=a.new_tokens,
                                  min_new_tokens=a.new_tokens, do_sample=False, cache=cache)
        except torch.OutOfMemoryError:
            print(f"{ctx:>6} | OOM")
            break
        kv = cache_tensor_bytes(cache)
        pred = vram.kv_cache_bytes(spec, ctx + a.new_tokens - 1, "bf16")
        print(f"{ctx:>6} | {kv / 2**20:11.1f} {pred / 2**20:11.1f} | {mem['peak_gb']:14.3f} | "
              f"{r['prefill_tok_s']:13.0f} | {r['decode_tok_s']:12.1f}")
        save_result(NAME, {"part": "context", "kv_bytes": kv, "kv_pred_bytes": pred, "peak_alloc_gib": mem["peak_gb"],
                           "reserved_gib": mem["reserved_gb"], "ttft_s": r["ttft_s"], "prefill_tok_s": r["prefill_tok_s"],
                           "decode_tok_s": r["decode_tok_s"]},
                    {"framework": "transformers", "model": a.model, "dtype": "bfloat16", "attn": a.attn,
                     "context": ctx, "new_tokens": a.new_tokens, "batch": 1, "kv_dtype": "bf16", "greedy": True})
        del r, ids, cache


@torch.inference_mode()
def eval_with_cache(model, ids: torch.Tensor, prefix: int, cache) -> torch.Tensor:
    """Prefill `prefix` tokens into `cache`, then feed the rest ONE token at a time (as decode does) so every
    prediction reads K/V from the (possibly quantized) cache. Returns log-probs [n_eval, vocab] in fp32."""
    out = model(input_ids=ids[:, :prefix], cache=cache, use_cache=True, logits_to_keep=1)
    logps = [F.log_softmax(out.logits[0, -1].float(), -1)]
    for t in range(prefix, ids.shape[1] - 1):
        out = model(input_ids=ids[:, t:t + 1], cache=out.past_key_values, use_cache=True)
        logps.append(F.log_softmax(out.logits[0, -1].float(), -1))
    return torch.stack(logps)


def part_kvdtype(model, tok, a):
    from transformers import DynamicCache, QuantizedCache
    variants = {"bf16": lambda: DynamicCache(config=model.config),
                "fp8": lambda: QuantizedCache("fp8", model.config),
                "quanto-int4": lambda: QuantizedCache("quanto", model.config, nbits=4),
                "quanto-int2": lambda: QuantizedCache("quanto", model.config, nbits=2),
                "hqq-int4": lambda: QuantizedCache("hqq", model.config, nbits=4, axis_key=1, axis_value=1)}
    n = a.prefix + a.eval_tokens
    windows = [text_ids(tok, n * a.windows)[:, i * n:(i + 1) * n].to("cuda") for i in range(a.windows)]
    targets = [w[0, a.prefix:] for w in windows]
    ref = [eval_with_cache(model, w, a.prefix, variants["bf16"]()) for w in windows]
    print(f"prefix {a.prefix} tokens in cache, then {a.eval_tokens} teacher-forced decode steps x {a.windows} windows")
    print(f"{'KV cache':12s} | {'PPL':>7} | {'mean KL vs bf16':>15} | {'top-1 agree':>11} | {'s':>5}")
    for name, make in variants.items():
        try:
            with timer() as t:
                lps = [eval_with_cache(model, w, a.prefix, make()) for w in windows]
        except (ImportError, ValueError, RuntimeError) as e:
            print(f"{name:12s} | unavailable: {str(e).splitlines()[0][:100]}")
            continue
        nll = torch.cat([-lp.gather(1, tg[:, None])[:, 0] for lp, tg in zip(lps, targets)]).mean().item()
        kl = torch.cat([(r.exp() * (r - lp)).sum(-1) for r, lp in zip(ref, lps)]).mean().item()
        agree = torch.cat([(r.argmax(-1) == lp.argmax(-1)).float() for r, lp in zip(ref, lps)]).mean().item()
        print(f"{name:12s} | {math.exp(nll):7.3f} | {kl:15.5f} | {100 * agree:10.1f}% | {t['s']:5.1f}")
        save_result(NAME, {"part": "kvdtype", "ppl": math.exp(nll), "mean_kl_vs_bf16": kl, "top1_agree": agree},
                    {"framework": "transformers", "model": a.model, "dtype": "bfloat16", "kv_cache": name,
                     "prefix": a.prefix, "eval_tokens": a.eval_tokens, "windows": a.windows,
                     "dataset": "wikitext-2-raw test", "residual_length": 128 if "int" in name else None})


def part_batch(model, tok, spec, a):
    tok.padding_side = "left"
    print(f"prompt {a.batch_prompt} tokens/sequence, {a.new_tokens} new tokens")
    print(f"{'batch':>5} | {'KV pred MiB':>11} | {'peak alloc GiB':>14} | {'total s':>7} | {'aggregate tok/s':>15} | "
          f"{'per-seq tok/s':>13}")
    base = text_ids(tok, a.batch_prompt * max(a.batches))
    for b in a.batches:
        ids = torch.cat([base[:, i * a.batch_prompt:(i + 1) * a.batch_prompt] for i in range(b)]).to("cuda")
        gc.collect()
        torch.cuda.empty_cache()
        try:
            with cuda_memory() as mem, timer() as t:
                out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=a.new_tokens,
                                     min_new_tokens=a.new_tokens, do_sample=False)
        except torch.OutOfMemoryError:
            print(f"{b:>5} | OOM")
            break
        new = (out.shape[1] - ids.shape[1]) * b
        pred = vram.kv_cache_bytes(spec, a.batch_prompt + a.new_tokens, "bf16", batch=b)
        print(f"{b:>5} | {pred / 2**20:11.1f} | {mem['peak_gb']:14.3f} | {t['s']:7.2f} | {new / t['s']:15.1f} | "
              f"{new / b / t['s']:13.1f}")
        save_result(NAME, {"part": "batch", "kv_pred_bytes": pred, "peak_alloc_gib": mem["peak_gb"], "total_s": t["s"],
                           "aggregate_tok_s": new / t["s"], "per_seq_tok_s": new / b / t["s"]},
                    {"framework": "transformers", "model": a.model, "dtype": "bfloat16", "batch": b,
                     "prompt_tokens": a.batch_prompt, "new_tokens": a.new_tokens, "kv_dtype": "bf16", "greedy": True})
        del out, ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["context", "kvdtype", "batch"])
    ap.add_argument("--model", default=llmlab.DEFAULT_MODEL)
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--contexts", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--prefix", type=int, default=1024, help="kvdtype: tokens prefilled into the cache")
    ap.add_argument("--eval-tokens", type=int, default=256, help="kvdtype: decode steps scored per window")
    ap.add_argument("--windows", type=int, default=4, help="kvdtype: independent text windows")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--batch-prompt", type=int, default=512)
    ap.add_argument("--native-gqa", action="store_true",
                    help="keep Transformers' enable_gqa SDPA path (math-kernel fallback on Windows)")
    a = ap.parse_args()
    if not a.native_gqa:
        repeat_kv_for_sdpa()
    if not torch.cuda.is_available():
        raise SystemExit("These experiments measure GPU memory and need CUDA. CPU users: run the llama.cpp script "
                         "with -ngl 0, or read the reference results in the README.")
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation=a.attn)
    model = model.to("cuda").eval()
    spec = vram.from_hf_config(AutoConfig.from_pretrained(a.model).to_dict(), a.model)
    print(f"{a.model} on {torch.cuda.get_device_name()}, attn={a.attn}, KV/token = "
          f"{vram.kv_cache_bytes(spec, 1, 'bf16'):,.0f} bytes")
    {"context": lambda: part_context(model, tok, spec, a), "kvdtype": lambda: part_kvdtype(model, tok, a),
     "batch": lambda: part_batch(model, tok, spec, a)}[a.part]()


if __name__ == "__main__":
    main()

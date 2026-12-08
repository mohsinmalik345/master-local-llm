"""Lessons 7.3/7.4: the Transformers 5.x cache classes side by side on the same prompt.

For each cache implementation: GPU memory held by the cache after generation, decode speed, and whether greedy
output matches the default DynamicCache.

  dynamic            DynamicCache: grows with torch.cat every step (default)
  static             StaticCache: pre-allocated to max length; fixed shapes (what torch.compile / CUDA graphs need)
  offloaded          DynamicCache(offloading=True): non-current layers live in CPU RAM, prefetched layer by layer
  quantized-fp8      QuantizedCache(backend="fp8"): float8_e4m3 per-tensor scale; no extra package
  quantized-quanto4  QuantizedCache(backend="quanto", nbits=4)   needs: pip install optimum-quanto
  quantized-hqq4     QuantizedCache(backend="hqq",    nbits=4)   needs: pip install hqq

    python tools/gpu_lock_run.py python modules/07-kv-cache/code/hf_cache_demo.py --prompt-tokens 4096
"""
import argparse
import gc

import torch

import llmlab
from llmlab.measure import save_result, time_generate
from llmlab.paths import lab_home

def make_cache(name: str, config, max_len: int):
    """Build the cache object explicitly (what generate() builds from cache_implementation=...)."""
    from transformers import DynamicCache, QuantizedCache, StaticCache
    return {
        "dynamic": lambda: DynamicCache(config=config),
        "static": lambda: StaticCache(config=config, max_cache_len=max_len),
        "offloaded": lambda: DynamicCache(config=config, offloading=True),
        "quantized-fp8": lambda: QuantizedCache("fp8", config),
        "quantized-quanto4": lambda: QuantizedCache("quanto", config, nbits=4),
        "quantized-hqq4": lambda: QuantizedCache("hqq", config, nbits=4, axis_key=1, axis_value=1),
    }[name]()


VARIANTS = ["dynamic", "static", "offloaded", "quantized-fp8", "quantized-quanto4", "quantized-hqq4"]


def repeat_kv_for_sdpa() -> None:
    """Windows torch wheels ship no FlashAttention kernel. Transformers asks SDPA for native GQA (enable_gqa=True),
    which the memory-efficient kernel does not support, so SDPA falls back to the MATH kernel and materialises a
    heads x n x n score matrix (2.2 GiB extra at 4K tokens for Qwen2.5-0.5B, measured in Lesson 6.3). Repeating the
    K/V heads first lets SDPA use the memory-efficient kernel. Harmless on Linux."""
    import transformers.integrations.sdpa_attention as sdpa
    sdpa.use_gqa_in_sdpa = lambda *args, **kwargs: False


def load_text_ids(tok, n_tokens: int):
    path = lab_home() / "data" / "wikitext-2-raw-test.txt"
    if not path.exists():
        raise SystemExit(f"missing {path}: see ENVIRONMENT_SETUP (wikitext-2 raw test split as plain text)")
    ids = tok(path.read_text(encoding="utf-8")[: n_tokens * 8], return_tensors="pt").input_ids[:, :n_tokens]
    if ids.shape[1] < n_tokens:
        raise SystemExit(f"text too short for {n_tokens} tokens")
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=llmlab.DEFAULT_MODEL)
    ap.add_argument("--prompt-tokens", type=int, default=4096)
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--compile", action="store_true",
                    help="let generate() auto-compile with StaticCache (needs Triton: Linux/WSL2, not Windows)")
    ap.add_argument("--native-gqa", action="store_true",
                    help="keep Transformers' enable_gqa SDPA path (math-kernel fallback on Windows)")
    a = ap.parse_args()
    if not a.native_gqa:
        repeat_kv_for_sdpa()
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA: the point is GPU memory. On CPU, read the lesson's reference output.")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
    ids = load_text_ids(tok, a.prompt_tokens).to("cuda")
    mask = torch.ones_like(ids)
    cfg = model.config
    pred = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * (cfg.hidden_size // cfg.num_attention_heads) * 2 \
        * (a.prompt_tokens + a.new_tokens)
    print(f"{a.model}, prompt {a.prompt_tokens} tokens + {a.new_tokens} new; bf16 KV predicted {pred / 2**20:.1f} MiB\n")
    print(f"{'variant':18s} | {'cache MiB on GPU':>16} | {'peak MiB':>8} | {'decode tok/s':>12} | {'ttft s':>6} | same as dynamic")
    ref = None
    for name in a.variants:
        gc.collect()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        try:
            cache = make_cache(name, model.config, a.prompt_tokens + a.new_tokens)
            r = time_generate(model, ids, mask, max_new_tokens=a.new_tokens, min_new_tokens=a.new_tokens,
                              do_sample=False, cache=cache, disable_compile=not a.compile)
        except (ImportError, ValueError, RuntimeError) as e:
            print(f"{name:18s} | unavailable: {str(e).splitlines()[0][:110]}")
            continue
        peak = (torch.cuda.max_memory_allocated() - before) / 2**20
        alive = torch.cuda.memory_allocated()
        del cache
        gc.collect()
        held = (alive - torch.cuda.memory_allocated()) / 2**20     # GPU memory released by dropping the cache
        seq = r["output_ids"][0, ids.shape[1]:]
        same = "reference" if ref is None else \
            ("yes" if torch.equal(seq, ref) else f"no, first diff at new token {int((seq != ref).nonzero()[0])}")
        ref = seq if ref is None else ref
        print(f"{name:18s} | {held:16.1f} | {peak:8.1f} | {r['decode_tok_s']:12.1f} | {r['ttft_s']:6.3f} | {same}")
        if not a.no_save:
            save_result("kv_cache_experiment", {"part": "hf_cache_classes", "cache_gpu_mib": held, "peak_mib": peak,
                                                "decode_tok_s": r["decode_tok_s"], "ttft_s": r["ttft_s"],
                                                "same_as_dynamic": same},
                        {"framework": "transformers", "model": a.model, "dtype": "bfloat16", "variant": name,
                         "context": a.prompt_tokens + a.new_tokens, "batch": 1, "greedy": True})
        del r
    print("\n'cache MiB on GPU' = GPU memory released when the cache object is deleted after generate().")


if __name__ == "__main__":
    main()

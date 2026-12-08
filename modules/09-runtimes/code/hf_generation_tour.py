"""Lesson 9.4 -- Transformers as a runtime: GenerationConfig, attention backends and KV-cache implementations.

Run (through the lab lock):
  ~/llm-lab/venv/Scripts/python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python \
      modules/09-runtimes/code/hf_generation_tour.py --max-new-tokens 64

Prints the generation defaults the model repo ships, then times greedy generation for several
(attn_implementation, cache_implementation) pairs on the same prompt and logs each to results/hf_generation_tour.jsonl.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from llmlab import DEFAULT_MODEL  # noqa: E402
from llmlab.measure import cuda_memory, save_result, time_generate, timer  # noqa: E402

COMBOS = [("sdpa", "dynamic"), ("eager", "dynamic"), ("sdpa", "static"), ("sdpa", "offloaded")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=None, help="pin a commit hash for reproducibility")
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: auto)")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        sys.exit(f"Missing package ({e}). pip install torch transformers accelerate")
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    with cuda_memory() as mem, timer() as t:
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype,
                                                     attn_implementation="sdpa").to(device).eval()
    print(f"loaded {args.model} ({sum(p.numel() for p in model.parameters()) / 1e6:.1f} M params, {args.dtype}) "
          f"on {device} in {t['s']:.2f} s; weights {mem.get('end_gb', 0):.3f} GiB")
    gc = model.generation_config
    print("generation_config.json defaults:", {k: getattr(gc, k) for k in
          ("do_sample", "temperature", "top_p", "top_k", "repetition_penalty", "eos_token_id", "max_length")})

    msgs = [{"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Explain in two sentences what a KV cache is."}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(device)
    greedy = dict(do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)

    # What the repo defaults would do (sampling + repetition penalty) vs pure greedy
    torch.manual_seed(0)
    out = model.generate(**enc, max_new_tokens=40)
    print("\nrepo defaults (sampled):", repr(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)))
    out = model.generate(**enc, max_new_tokens=40, **greedy)
    print("greedy                 :", repr(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)))

    import importlib.util
    has_triton = importlib.util.find_spec("triton") is not None
    print(f"\ntriton installed: {has_triton} (static cache is auto-compiled with torch.compile only if it is)")
    print(f"\n{'attn':<7}{'cache':<11}{'TTFT ms':>9}{'decode tok/s':>14}{'peak GiB':>10}  first words")
    for attn, cache in COMBOS:
        model.set_attn_implementation(attn)
        kw = dict(greedy, cache_implementation=cache)
        if cache == "static" and not has_triton:
            # generate() auto-compiles the forward pass with a static cache on CUDA; torch.compile needs Triton,
            # which has no official Windows wheel -> without this flag the call crashes with TritonMissing.
            kw["disable_compile"] = True
        time_generate(model, enc["input_ids"], enc["attention_mask"], max_new_tokens=8, **kw)  # warm-up
        with cuda_memory() as m:
            r = time_generate(model, enc["input_ids"], enc["attention_mask"], max_new_tokens=args.max_new_tokens,
                              **kw)
        text = tok.decode(r["output_ids"][0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"{attn:<7}{cache:<11}{r['ttft_s'] * 1e3:>9.1f}{r['decode_tok_s'] or 0:>14.1f}"
              f"{m.get('peak_gb', 0):>10.3f}  {text[:40]!r}")
        save_result("hf_generation_tour", r, {
            "model": args.model, "revision": args.revision, "dtype": args.dtype, "framework": "transformers",
            "transformers": transformers.__version__, "device": device, "attn_implementation": attn,
            "cache_implementation": cache, "batch": 1, "kv_dtype": args.dtype, "decoding": "greedy",
            "max_new_tokens": args.max_new_tokens, "prompt_tokens": r["prompt_tokens"]})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # model text on a cp1252 console
    main()

"""Project 6, Transformers track -- run ONE optimization step under the enforced GPU budget and record
quality (perplexity), speed (TTFT, prefill/decode tok/s) and memory.

Steps (run each as its own process so memory starts clean):
  reference   bf16, NO budget (the quality/speed yardstick; fits the 6 GiB GPU)
  bf16        bf16 under the budget                      -> expected: OOM while loading
  int8        bitsandbytes LLM.int8() under the budget   -> estimate says 1.65 GiB of weights: expected OOM
  nf4         bitsandbytes NF4 + double quant, bf16 compute, SDPA attention
  nf4-eager   same with attn_implementation="eager"
  nf4-sdpafix same with the custom GQA-expanding SDPA attention from Lesson 8.1 (avoids the math-attention fallback
              of Transformers' "sdpa" on Windows wheels without FlashAttention)
  offload     bf16 with accelerate CPU offload: GPU share capped at 1.0 GiB, rest in system RAM

Run (via the lock), e.g.:
    python tools/gpu_lock_run.py python projects/p6-limited-gpu-optimization/hf_steps.py --step nf4
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BUDGET_GIB, MODEL_ID, PPL_CHUNKS, PPL_CTX, eval_text_path, ppl_windows  # noqa: E402

STEPS = ["reference", "bf16", "int8", "nf4", "nf4-eager", "nf4-sdpafix", "offload"]


def load(step: str, model_id: str):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kw = {"dtype": torch.bfloat16, "use_kernels": False}  # Hub kernels (if `kernels` is installed) need triton
    if step == "int8":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif step.startswith("nf4"):
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                        bnb_4bit_use_double_quant=True,
                                                        bnb_4bit_compute_dtype=torch.bfloat16)
    if step == "nf4-eager":
        kw["attn_implementation"] = "eager"
    if step == "nf4-sdpafix":
        m08 = Path(__file__).resolve().parents[2] / "modules" / "08-inference-optimization" / "code"
        sys.path.insert(0, str(m08))
        import attn_impl_compare  # noqa: F401  (registers "sdpa_repeat_kv" with Transformers' AttentionInterface)
        kw["attn_implementation"] = "sdpa_repeat_kv"
    if step == "offload":
        kw["device_map"] = "auto"
        kw["max_memory"] = {0: "1.0GiB", "cpu": "6GiB"}
    else:
        kw["device_map"] = "cuda"
    return AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()


def perplexity(model, ids, logit_chunk: int = 64) -> float:
    """Same protocol as llama-perplexity: 512-token windows, score the second half of each window.
    Logits are produced `logit_chunk` positions at a time: a full [256 x 151,936] fp32 logit block is 148 MiB,
    which alone broke the 1.5 GiB budget in the first NF4 attempt (see README, step 4)."""
    import torch
    nll, count = 0.0, 0
    half = PPL_CTX // 2
    for s, e in ppl_windows(ids.numel(), PPL_CTX, PPL_CHUNKS):
        x = ids[s:e].unsqueeze(0).to(model.device)
        with torch.no_grad():
            h = model.model(x).last_hidden_state[0, half:-1]          # positions that predict tokens half+1 .. end
            target = x[0, half + 1:]
            for i in range(0, h.shape[0], logit_chunk):
                logits = model.lm_head(h[i:i + logit_chunk]).float()
                nll += torch.nn.functional.cross_entropy(logits, target[i:i + logit_chunk], reduction="sum").item()
        count += target.numel()
    return math.exp(nll / count)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=STEPS, required=True)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--budget", type=float, default=BUDGET_GIB)
    ap.add_argument("--prompt", type=int, default=2048, help="prompt tokens for the speed test")
    ap.add_argument("--new-tokens", type=int, default=64)
    args = ap.parse_args()
    import torch
    from transformers import AutoTokenizer

    from llmlab.measure import save_result, time_generate
    if not torch.cuda.is_available():
        raise SystemExit("This project enforces a GPU memory budget; it needs a CUDA GPU.")
    total = torch.cuda.get_device_properties(0).total_memory
    budget = None if args.step == "reference" else args.budget
    if budget:
        torch.cuda.set_per_process_memory_fraction(budget * 2**30 / total)
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(eval_text_path().read_text(encoding="utf-8"), return_tensors="pt")["input_ids"][0]
    cfg = {"model": args.model, "step": args.step, "budget_gib": budget, "framework": "transformers",
           "ppl": f"wikitext2-test {PPL_CHUNKS}x{PPL_CTX} second-half", "prompt": args.prompt,
           "new_tokens": args.new_tokens, "kv": "DynamicCache bf16", "batch": 1, "greedy": True}
    rec = {"status": "ok"}
    t0 = time.perf_counter()
    try:
        model = load(args.step, args.model)
        rec["load_s"] = time.perf_counter() - t0
        rec["weights_gib"] = model.get_memory_footprint() / 2**30
        torch.cuda.reset_peak_memory_stats()
        rec["ppl"] = perplexity(model, ids)
        prompt = ids[:args.prompt].unsqueeze(0).to("cuda")
        time_generate(model, prompt[:, :32], max_new_tokens=4, do_sample=False)      # warm-up
        g = time_generate(model, prompt, torch.ones_like(prompt), max_new_tokens=args.new_tokens,
                          min_new_tokens=args.new_tokens, do_sample=False)
        rec.update(ttft_s=g["ttft_s"], prefill_tok_s=g["prefill_tok_s"], decode_tok_s=g["decode_tok_s"])
        rec["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
        rec["reserved_gib"] = torch.cuda.memory_reserved() / 2**30
        dmap = getattr(model, "hf_device_map", {}) or {}
        rec["offloaded_modules"] = sum(1 for v in dmap.values() if v in ("cpu", "disk"))
    except torch.OutOfMemoryError as e:
        rec = {"status": "OOM", "error": str(e).splitlines()[0][:160], "after_s": time.perf_counter() - t0,
               "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30}
    free, _ = torch.cuda.mem_get_info()
    rec["device_used_gib"] = (total - free) / 2**30
    print(f"step={args.step} budget={budget} GiB model={args.model}")
    for k, v in rec.items():
        print(f"  {k:<18} {v:.3f}" if isinstance(v, float) else f"  {k:<18} {v}")
    save_result("p6_steps", rec, cfg)


if __name__ == "__main__":
    main()

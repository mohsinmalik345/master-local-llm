"""Lesson 8.2 -- Real static vs continuous batching in Hugging Face Transformers 5.x.

Same 32 chat prompts, whose answers naturally differ in length (one word ... a paragraph), served three ways:
  sequential   one generate() call per prompt (batch 1)
  static       generate() on padded batches of --batch prompts; a batch ends when its LONGEST answer ends
  continuous   model.generate_batch(): paged KV cache + per-step scheduling (Transformers' continuous batching)
All greedy, max_new_tokens fixed. Reports wall time, generated tokens and useful tokens/s.

Run (via the lock):
    python tools/gpu_lock_run.py python modules/08-inference-optimization/code/hf_batching_compare.py
"""
from __future__ import annotations

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from llmlab import DEFAULT_MODEL
from llmlab.measure import save_result, sync

ASKS = ["Answer with one word: what colour is the sky?",
        "Give a one-sentence definition of a GPU.",
        "List three prime numbers, comma separated, nothing else.",
        "Write a paragraph of about 80 words on why caching matters in computing.",
        "Say yes or no: is water wet?",
        "Explain in four sentences what a compiler does.",
        "Translate 'good morning' to French. Reply with the translation only.",
        "Describe a bicycle to a child in about 60 words."]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--skip-sequential", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Needs a CUDA GPU (generate_batch's paged cache targets CUDA).")
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    prompts = [tok.apply_chat_template([{"role": "user", "content": ASKS[i % len(ASKS)]}], add_generation_prompt=True,
                                       tokenize=False) for i in range(args.n)]
    ids = [tok(p)["input_ids"] for p in prompts]
    gcfg = GenerationConfig(max_new_tokens=args.max_new_tokens, do_sample=False, eos_token_id=tok.eos_token_id,
                            pad_token_id=tok.pad_token_id)
    results = {}

    def useful(out_rows, prompt_lens):
        """Tokens up to and including the first EOS (padding after EOS is not useful work)."""
        n = 0
        for row, pl in zip(out_rows, prompt_lens):
            gen = row[pl:].tolist()
            n += gen.index(tok.eos_token_id) + 1 if tok.eos_token_id in gen else len(gen)
        return n

    model.generate(**tok(prompts[:2], return_tensors="pt", padding=True).to("cuda"), generation_config=gcfg)  # warm-up
    if not args.skip_sequential:
        sync(); t = time.perf_counter(); n = 0
        for p in ids:
            x = torch.tensor([p], device="cuda")
            out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=gcfg)
            n += useful(out, [len(p)])
        sync(); results["sequential (b=1)"] = (time.perf_counter() - t, n, n)

    sync(); t = time.perf_counter(); n = computed = 0
    for i in range(0, args.n, args.batch):
        enc = tok(prompts[i:i + args.batch], return_tensors="pt", padding=True).to("cuda")
        out = model.generate(**enc, generation_config=gcfg)
        pl = enc["input_ids"].shape[1]
        n += useful(out, [pl] * out.shape[0])
        computed += (out.shape[1] - pl) * out.shape[0]
    sync(); results[f"static (b={args.batch})"] = (time.perf_counter() - t, n, computed)

    try:
        model.generate_batch(ids[:2], generation_config=gcfg)  # warm-up (allocates the paged cache)
        sync(); t = time.perf_counter()
        outs = model.generate_batch(ids, generation_config=gcfg)
        sync(); dt = time.perf_counter() - t
        n = sum(len(o.generated_tokens) for o in outs.values())
        results["continuous (generate_batch)"] = (dt, n, n)
    except Exception as e:  # noqa: BLE001
        print(f"generate_batch failed: {type(e).__name__}: {str(e).splitlines()[0][:120]}")

    print(f"model={args.model} prompts={args.n} max_new_tokens={args.max_new_tokens} greedy bf16")
    print(f"{'mode':<30}{'wall s':>8}{'useful tok':>11}{'computed tok':>13}{'useful tok/s':>13}")
    for k, (dt, n, comp) in results.items():
        print(f"{k:<30}{dt:8.2f}{n:11}{comp:13}{n / dt:13.1f}")
        save_result("m08_hf_batching", {"wall_s": dt, "useful_tokens": n, "computed_tokens": comp, "tok_s": n / dt},
                    {"model": args.model, "mode": k, "n": args.n, "max_new_tokens": args.max_new_tokens,
                     "dtype": "bf16"}, include_hardware=False)


if __name__ == "__main__":
    main()

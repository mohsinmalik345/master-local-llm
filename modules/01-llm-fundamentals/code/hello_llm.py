"""Your first local LLM call, instrumented: what goes in, what comes out, how long and how much memory.
Lesson 1.1.

Run (loads a model, so use the lab lock):
  python tools/gpu_lock_run.py python modules/01-llm-fundamentals/code/hello_llm.py
  python tools/gpu_lock_run.py python modules/01-llm-fundamentals/code/hello_llm.py --device cpu
"""
import argparse

import torch

import llmlab
from common import load_model, pick_device
from llmlab.measure import cuda_memory, time_generate, timer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=llmlab.DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--question", default="In two sentences, what is a large language model?")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()
    device = pick_device(args.device)

    with timer() as t_load, cuda_memory() as mem:
        tok, model = load_model(args.model, device)
    n_params = sum(p.numel() for p in model.parameters())
    dtype = next(model.parameters()).dtype
    print(f"loaded {args.model} on {device} ({dtype}) in {t_load['s']:.1f} s: {n_params / 1e6:.1f} M parameters, "
          f"{n_params * dtype.itemsize / 2**30:.2f} GiB of weights")
    if mem:
        print(f"GPU memory after load: {mem['end_gb']:.2f} GiB allocated by tensors, "
              f"{mem['device_used_gb']:.2f} GiB used on the device (includes CUDA context)")

    enc = tok.apply_chat_template([{"role": "user", "content": args.question}], add_generation_prompt=True,
                                  return_tensors="pt").to(device)
    print(f"prompt -> {enc['input_ids'].shape[1]} tokens")
    time_generate(model, enc["input_ids"], enc["attention_mask"], max_new_tokens=4, do_sample=False)  # warm-up
    r = time_generate(model, enc["input_ids"], enc["attention_mask"], max_new_tokens=args.max_new_tokens,
                      do_sample=False)
    answer = tok.decode(r["output_ids"][0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"\nanswer: {answer}\n")
    print(f"new tokens {r['new_tokens']}, time to first token {r['ttft_s'] * 1000:.0f} ms, "
          f"decode {r['decode_tok_s']:.1f} tokens/s, total {r['total_s']:.2f} s")


if __name__ == "__main__":
    torch.manual_seed(0)
    main()

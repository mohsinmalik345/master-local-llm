"""Compare decoding strategies on a real model with our own sampler (sampling.py).  Lesson 1.5.

For each strategy: generate several samples with different seeds and report how diverse and how repetitive
they are, so you see the trade-off rather than read about it.

Run (loads a model, so use the lab lock):
  python tools/gpu_lock_run.py python modules/01-llm-fundamentals/code/decoding_demo.py
"""
import argparse

import torch

import llmlab
from common import load_model, pick_device
from sampling import generate

STRATEGIES = {
    "greedy": dict(greedy=True),
    "T=0.7": dict(temperature=0.7),
    "T=1.5": dict(temperature=1.5),
    "top-k=20, T=1.0": dict(top_k=20),
    "top-p=0.8, T=1.0": dict(top_p=0.8),
    "Qwen default (T=0.7,k=20,p=0.8,rep=1.1)": dict(temperature=0.7, top_k=20, top_p=0.8, repetition_penalty=1.1),
    "greedy + rep=1.3": dict(greedy=True, repetition_penalty=1.3),
}


def distinct_2(texts):
    """Fraction of word bigrams that are unique across all samples (higher = more diverse)."""
    bigrams = [tuple(w[i:i + 2]) for t in texts for w in [t.split()] for i in range(len(w) - 1)]
    return len(set(bigrams)) / max(len(bigrams), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=llmlab.DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--prompt", default="Write one sentence about the sea.")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=40)
    args = ap.parse_args()
    device = pick_device(args.device)
    tok, model = load_model(args.model, device)
    prompt_ids = tok.apply_chat_template([{"role": "user", "content": args.prompt}],
                                         add_generation_prompt=True)["input_ids"]
    stop_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}

    @torch.no_grad()
    def next_logits(ids):
        return model(torch.tensor([ids], device=device)).logits[0, -1].float()

    for name, kw in STRATEGIES.items():
        texts = []
        for seed in range(args.samples):
            g = torch.Generator(device=device).manual_seed(seed)
            out = generate(next_logits, prompt_ids, args.max_new_tokens, stop_ids=stop_ids, generator=g, **kw)
            texts.append(tok.decode(out, skip_special_tokens=True).replace("\n", " "))
        print(f"\n=== {name}  | distinct samples {len(set(texts))}/{len(texts)}, distinct-2 {distinct_2(texts):.2f}")
        for t in texts:
            print(f"  - {t}")

    # Repetition: a prompt that invites loops, greedy with and without a penalty.
    loop_ids = tok("one two three one two three one two three", add_special_tokens=False)["input_ids"]
    for pen in (1.0, 1.3):
        out = generate(next_logits, loop_ids, 15, stop_ids=stop_ids, greedy=True, repetition_penalty=pen)
        print(f"\nraw continuation, greedy, repetition_penalty={pen}: {tok.decode(out)!r}")


if __name__ == "__main__":
    main()

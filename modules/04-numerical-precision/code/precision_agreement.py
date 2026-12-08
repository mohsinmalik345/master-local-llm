"""Lesson 4.3: does the compute dtype change what the model says? fp32 vs bf16 vs fp16 on the lab model.

For each prompt:
  1. fp32 greedily generates N tokens (the reference continuation).
  2. Every dtype scores prompt + reference continuation in ONE teacher-forced forward pass, so all dtypes
     are compared on identical inputs: top-1 agreement with fp32, mean KL(fp32 || dtype), max |logit diff|.
  3. Every dtype also generates greedily on its own; we report the first token where it diverges from fp32.
Also reports the largest hidden-state magnitude (how close the activations get to fp16's 65504 limit).

Run:  python tools/gpu_lock_run.py python modules/04-numerical-precision/code/precision_agreement.py
"""
import argparse
import sys

try:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as e:
    sys.exit(f"Missing package ({e.name}): pip install torch transformers")

from llmlab import DEFAULT_MODEL
from llmlab.measure import save_result

PROMPTS = [
    "The capital of Australia is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Explain in two sentences why the sky is blue.",
    "Q: A train travels 120 km in 1.5 hours. What is its average speed?\nA:",
    "Les avantages de l'énergie solaire sont",
]


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def score(model, seqs):
    """Teacher-forced logits (float32) + max |hidden state| for each sequence."""
    out = []
    for ids in seqs:
        o = model(ids, output_hidden_states=True)
        hmax = max(float(h.float().abs().max()) for h in o.hidden_states)
        out.append((o.logits[0].float(), hmax))
    return out


@torch.no_grad()
def greedy(model, ids, n):
    return model.generate(ids, max_new_tokens=n, min_new_tokens=n, do_sample=False)[0, ids.shape[1]:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--new-tokens", type=int, default=48)
    args = ap.parse_args()
    dev = pick_device(args.device)
    if dev == "cpu":
        print("No GPU found: running on CPU (fp16 matmuls on CPU are slow but work in torch 2.x).")
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [tok(p, return_tensors="pt").input_ids.to(dev) for p in PROMPTS]

    ref_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev).eval()
    conts = [greedy(ref_model, p, args.new_tokens) for p in prompts]
    seqs = [torch.cat([p[0], c]).unsqueeze(0) for p, c in zip(prompts, conts)]
    ref = score(ref_model, seqs)
    del ref_model
    if dev == "cuda":
        torch.cuda.empty_cache()

    results = {}
    print(f"model {args.model}, device {dev}, {len(PROMPTS)} prompts, {args.new_tokens} reference tokens each\n")
    print(f"fp32 max |hidden state| over all layers/prompts: {max(h for _, h in ref):.1f}\n")
    print(f"{'dtype':9s} {'top-1 agree':>11s} {'mean KL':>10s} {'max |dlogit|':>12s} {'max|hidden|':>11s}  "
          f"first greedy divergence (token index per prompt)")
    for name, dt in [("bfloat16", torch.bfloat16), ("float16", torch.float16)]:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to(dev).eval()
        got = score(model, seqs)
        agree = total = 0
        kls, maxdiff, hmax = [], 0.0, 0.0
        for (lr, _), (lq, h), p in zip(ref, got, prompts):
            sl = slice(p.shape[1] - 1, -1)  # positions that predict the continuation tokens
            a, b = lr[sl], lq[sl]
            agree += int((a.argmax(-1) == b.argmax(-1)).sum())
            total += a.shape[0]
            kls.append(float(F.kl_div(F.log_softmax(b, -1), F.log_softmax(a, -1), log_target=True,
                                      reduction="batchmean")))
            maxdiff = max(maxdiff, float((a - b).abs().max()))
            hmax = max(hmax, h)
        div = []
        for p, c in zip(prompts, conts):
            g = greedy(model, p, args.new_tokens)
            same = (g == c).tolist()
            div.append(same.index(False) if False in same else "none")
        kl = sum(kls) / len(kls)
        results[name] = {"top1_agree": agree / total, "mean_kl": kl, "max_logit_diff": maxdiff,
                         "max_hidden": hmax, "divergence": div}
        print(f"{name:9s} {100 * agree / total:10.1f}% {kl:10.2e} {maxdiff:12.3f} {hmax:11.1f}  {div}")
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()

    print("\nfp32 continuation of prompt 1:", repr(tok.decode(conts[0][:20])))
    save_result("m04_precision_agreement", results, {"model": args.model, "device": dev,
                                                     "new_tokens": args.new_tokens, "prompts": len(PROMPTS),
                                                     "decoding": "greedy", "framework": "transformers"})


if __name__ == "__main__":
    main()

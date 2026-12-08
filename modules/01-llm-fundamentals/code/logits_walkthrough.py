"""From prompt to next token, one step at a time: logits -> softmax -> probabilities -> greedy loop to EOS.
Lesson 1.4.

Run (loads a model, so use the lab lock):
  python tools/gpu_lock_run.py python modules/01-llm-fundamentals/code/logits_walkthrough.py
"""
import argparse
import time

import torch

import llmlab
from common import load_model, pick_device
from sampling import softmax


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=llmlab.DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--question", default="Name one primary colour. Answer in one word.")
    ap.add_argument("--max-new-tokens", type=int, default=20)
    args = ap.parse_args()
    device = pick_device(args.device)
    tok, model = load_model(args.model, device)

    msgs = [{"role": "user", "content": args.question}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")["input_ids"].to(device)
    print(f"prompt: {ids.shape[1]} tokens (chat template applied)")

    with torch.no_grad():
        logits = model(ids).logits[0, -1].float().cpu()   # [vocab] = scores for the NEXT token only
    probs = softmax(logits)
    logp = torch.log_softmax(logits, -1)
    entropy = -(probs * logp).sum().item()
    print(f"logits: shape {tuple(logits.shape)}, min {logits.min():.2f}, max {logits.max():.2f}, mean {logits.mean():.2f}")
    print(f"probabilities sum to {probs.sum():.6f}; entropy {entropy:.3f} nats "
          f"(uniform over the vocab would be ln({logits.numel()}) = {torch.log(torch.tensor(float(logits.numel()))):.2f})")
    print(f"\n{'rank':>4} {'id':>7} {'token':14} {'logit':>7} {'prob':>8} {'log-prob':>9}")
    top = torch.topk(logits, 10)
    for r, (v, i) in enumerate(zip(top.values.tolist(), top.indices.tolist())):
        print(f"{r:4d} {i:7d} {tok.decode([i])!r:14} {v:7.2f} {probs[i]:8.4f} {logp[i]:9.3f}")
    k90 = int((torch.cumsum(torch.sort(probs, descending=True).values, 0) < 0.9).sum()) + 1
    print(f"tokens needed to cover 90% of the probability mass: {k90}")

    print("\nsame logits, different temperatures (probability of the top 3 tokens):")
    for T in (0.1, 0.5, 0.7, 1.0, 1.5, 3.0):
        p = softmax(logits, T)
        print(f"  T={T:<4} " + "  ".join(f"{tok.decode([i])!r}:{p[i]:.3f}" for i in top.indices[:3].tolist())
              + f"   entropy {-(p[p > 0] * p[p > 0].log()).sum():.2f}")

    print("\ngreedy autoregressive loop (argmax, append, repeat) until EOS:")
    eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
              else [model.generation_config.eos_token_id])
    seq = ids
    t0 = time.perf_counter()
    for step in range(args.max_new_tokens):
        with torch.no_grad():
            lg = model(seq).logits[0, -1].float()   # no KV cache: recompute the whole sequence (Module 7 fixes this)
        p = torch.softmax(lg, -1)
        nxt = int(lg.argmax())
        print(f"  step {step:2d}: seq_len {seq.shape[1]:3d} -> id {nxt:6d} {tok.decode([nxt])!r:14} p={p[nxt]:.3f}")
        seq = torch.cat([seq, torch.tensor([[nxt]], device=device)], dim=1)
        if nxt in eos:
            print(f"  stop: generated EOS token {tok.decode([nxt])!r} (id {nxt})")
            break
    print(f"answer: {tok.decode(seq[0, ids.shape[1]:], skip_special_tokens=True)!r}  "
          f"({time.perf_counter() - t0:.2f} s on {device})")


if __name__ == "__main__":
    main()

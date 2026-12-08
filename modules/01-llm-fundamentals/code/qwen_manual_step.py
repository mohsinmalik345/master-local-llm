"""Lab 1.6 part B: reproduce generation of a real model by hand and check it against model.generate().

  1. tokenize (chat template)  2. forward pass  3. logits of the last position  4. softmax  5. choose a token
  6. append and repeat.  Then:
  * greedy: our token sequence must equal model.generate(do_sample=False) exactly;
  * sampling: our processed distribution (rep. penalty -> temperature -> top-k -> top-p) must equal the
    scores generate() computed for the same step.

Run (loads a model, so use the lab lock):
  python tools/gpu_lock_run.py python modules/01-llm-fundamentals/code/qwen_manual_step.py
"""
import argparse

import torch

import llmlab
from common import load_model, pick_device
from sampling import process_logits, softmax


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=llmlab.DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float32", help="float32 makes the cached (generate) and uncached (manual) "
                    "paths agree to ~1e-5; bfloat16 can flip near-ties")
    ap.add_argument("--question", default="Explain in one sentence what a token is.")
    ap.add_argument("--steps", type=int, default=24)
    args = ap.parse_args()
    device = pick_device(args.device)
    tok, model = load_model(args.model, device, args.dtype)

    # 1. tokenize
    text = tok.apply_chat_template([{"role": "user", "content": args.question}], tokenize=False,
                                   add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids.to(device)          # [1, T]
    print(f"1. tokenize: {ids.shape[1]} prompt tokens, last 5 = {tok.convert_ids_to_tokens(ids[0, -5:])}")

    # 2-5 for one step, printed in detail
    with torch.no_grad():
        logits_all = model(ids).logits                                  # [1, T, vocab]
    logits = logits_all[0, -1].float()                                  # [vocab]
    probs = softmax(logits)
    nxt = int(torch.argmax(probs))
    print(f"2. forward:  logits tensor {tuple(logits_all.shape)} (batch, positions, vocab)")
    print(f"3. last position logits: max {logits.max():.3f} for id {int(logits.argmax())}")
    print(f"4. softmax:  p(top) = {probs[nxt]:.4f}, sum = {probs.sum():.6f}")
    print(f"5. greedy choice: id {nxt} = {tok.decode([nxt])!r}")

    # 6. the full greedy loop, by hand
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    manual = ids
    for _ in range(args.steps):
        with torch.no_grad():
            nxt = int(model(manual).logits[0, -1].argmax())
        manual = torch.cat([manual, torch.tensor([[nxt]], device=device)], 1)
        if nxt in eos:
            break
    manual_new = manual[0, ids.shape[1]:].tolist()

    hf = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.steps, do_sample=False,
                        temperature=None, top_p=None, top_k=None, repetition_penalty=None)
    hf_new = hf[0, ids.shape[1]:].tolist()
    print(f"\nmanual greedy ({len(manual_new)} tokens): {tok.decode(manual_new)!r}")
    print(f"generate greedy ({len(hf_new)} tokens): {tok.decode(hf_new)!r}")
    print(f"token-for-token identical: {manual_new == hf_new}")
    assert manual_new == hf_new, "greedy mismatch"

    # Sampling: compare our processed distribution with generate()'s processed scores at step 0.
    gc = model.generation_config
    print(f"\nmodel's generation_config defaults: temperature={gc.temperature} top_k={gc.top_k} top_p={gc.top_p} "
          f"repetition_penalty={gc.repetition_penalty}")
    torch.manual_seed(0)
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.steps, do_sample=True,
                         output_scores=True, output_logits=True, return_dict_in_generate=True)
    seq = out.sequences[0]
    print(f"sampled text: {tok.decode(seq[ids.shape[1]:], skip_special_tokens=True)!r}")
    worst, same_sets, kept_counts = 0.0, True, []
    for t, (raw, hf_scores) in enumerate(zip(out.logits, out.scores)):
        raw, hf_scores = raw[0].float(), hf_scores[0].float()
        prev = seq[:ids.shape[1] + t]                       # everything before this step (prompt + sampled so far)
        ours = process_logits(raw, prev, gc.temperature, gc.top_k, gc.top_p, gc.repetition_penalty)
        kept_ours, kept_hf = ~torch.isinf(ours), ~torch.isinf(hf_scores)
        same_sets &= torch.equal(kept_ours, kept_hf)
        worst = max(worst, (softmax(ours) - softmax(hf_scores)).abs().max().item())
        kept_counts.append(int(kept_ours.sum()))
        if t == 0:
            print(f"step 0 raw logits equal our forward pass: {torch.allclose(raw, logits, atol=1e-4)}")
    print(f"{len(kept_counts)} steps; tokens surviving the filters per step: {kept_counts}")
    print(f"same surviving set at every step: {same_sets}; max |p_ours - p_generate| over all steps = {worst:.2e}")
    flat = max(range(len(kept_counts)), key=lambda i: kept_counts[i])
    p_flat = softmax(process_logits(out.logits[flat][0].float(), seq[:ids.shape[1] + flat], gc.temperature,
                                    gc.top_k, gc.top_p, gc.repetition_penalty))
    top = torch.topk(p_flat, kept_counts[flat])
    print(f"the most uncertain step ({flat}) after filtering: " +
          ", ".join(f"{tok.decode([i])!r}:{p:.3f}" for p, i in zip(top.values.tolist(), top.indices.tolist())))
    assert same_sets and worst < 1e-4
    print("sampling distribution matches generate(): OK")


if __name__ == "__main__":
    main()

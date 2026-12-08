"""Decoding strategies implemented from scratch on a 1-D logits vector.  Lessons 1.4, 1.5, 1.6.

Pipeline applied to the logits of ONE position (the last one), in the same order Hugging Face uses:
    repetition penalty -> temperature -> top-k -> top-p -> softmax -> sample (or argmax when greedy)

Every function takes and returns float tensors of shape [vocab]. Import it:
    from sampling import sample_next, softmax, generate
Run `python sampling.py` for a self-check against Hugging Face's own logits processors.
"""
from __future__ import annotations

import argparse

import torch


def softmax(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Numerically stable softmax: subtract the max before exp() so the largest exponent is exp(0) = 1."""
    z = logits.float() / temperature
    z = z - z.max()
    e = torch.exp(z)  # -inf (masked tokens) -> exp(-inf) = 0
    return e / e.sum()


def naive_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Textbook formula. Overflows to inf/nan for large logits -- shown for contrast only."""
    e = torch.exp(logits.float())
    return e / e.sum()


def apply_repetition_penalty(logits: torch.Tensor, previous_ids, penalty: float) -> torch.Tensor:
    """CTRL-style penalty (Keskar et al. 2019), as in HF RepetitionPenaltyLogitsProcessor.
    For every token already present: positive logit /= penalty, negative logit *= penalty (both lower it)."""
    if penalty == 1.0 or previous_ids is None or len(previous_ids) == 0:
        return logits
    out = logits.clone()
    ids = torch.as_tensor(previous_ids, device=logits.device).unique()
    vals = out[ids]
    out[ids] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return out


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k largest logits; set the rest to -inf. k <= 0 disables the filter."""
    if k <= 0 or k >= logits.numel():
        return logits
    kth_value = torch.topk(logits, k).values[-1]
    return logits.masked_fill(logits < kth_value, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: float, min_keep: int = 1) -> torch.Tensor:
    """Nucleus filter (Holtzman et al. 2019): keep the smallest set of most-likely tokens whose
    probability mass reaches p. p >= 1 disables the filter."""
    if p >= 1.0:
        return logits
    sorted_logits, order = torch.sort(logits, descending=True)
    cum = torch.cumsum(softmax(sorted_logits), dim=-1)
    # Remove a token if the mass of the tokens BEFORE it already reaches p (so the token crossing p is kept).
    remove = (cum - softmax(sorted_logits)) >= p
    remove[:min_keep] = False
    mask = torch.zeros_like(remove).scatter(0, order, remove)
    return logits.masked_fill(mask, float("-inf"))


def process_logits(logits, previous_ids=None, temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0):
    """All filters in HF order. Returns logits (with -inf for removed tokens), already divided by temperature."""
    logits = apply_repetition_penalty(logits.float(), previous_ids, repetition_penalty)
    if temperature != 1.0:
        logits = logits / temperature
    logits = top_k_filter(logits, top_k)
    return top_p_filter(logits, top_p)


def sample_next(logits, previous_ids=None, greedy=False, temperature=1.0, top_k=0, top_p=1.0,
                repetition_penalty=1.0, generator=None) -> int:
    """Choose the next token id from the logits of the last position."""
    if greedy or temperature == 0:
        return int(torch.argmax(apply_repetition_penalty(logits.float(), previous_ids, repetition_penalty)))
    probs = softmax(process_logits(logits, previous_ids, temperature, top_k, top_p, repetition_penalty))
    return int(torch.multinomial(probs, 1, generator=generator))


@torch.no_grad()
def generate(next_logits_fn, prompt_ids: list[int], max_new_tokens: int, stop_ids=(), **sampling_kwargs):
    """Autoregressive loop: next_logits_fn(ids) -> logits [vocab] for the next position.
    Stops at max_new_tokens or when a stop/EOS id is produced (the stop id is kept in the output).
    shortcut: recomputes the whole sequence every step (no KV cache, Module 7); fine for short demos."""
    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        nxt = sample_next(next_logits_fn(ids), previous_ids=ids, **sampling_kwargs)
        ids.append(nxt)
        if nxt in stop_ids:
            break
    return ids[len(prompt_ids):]


def _self_check():
    """Compare against transformers' LogitsProcessors on random logits."""
    from transformers import (RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper, TopKLogitsWarper,
                              TopPLogitsWarper)
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(1000, generator=g) * 0.5
    prev = torch.tensor([[1, 5, 5, 42, 999]])
    ours = process_logits(logits, prev[0], temperature=0.7, top_k=50, top_p=0.9, repetition_penalty=1.3)
    hf = logits[None].clone()
    for proc in (RepetitionPenaltyLogitsProcessor(1.3), TemperatureLogitsWarper(0.7), TopKLogitsWarper(50),
                 TopPLogitsWarper(0.9)):
        hf = proc(prev, hf)
    hf = hf[0]
    same_mask = torch.equal(torch.isinf(ours), torch.isinf(hf))
    max_diff = (ours[~torch.isinf(ours)] - hf[~torch.isinf(hf)]).abs().max().item()
    print(f"kept tokens: ours={int((~torch.isinf(ours)).sum())} hf={int((~torch.isinf(hf)).sum())}; "
          f"same set={same_mask}; max |logit diff| on kept={max_diff:.2e}")
    assert same_mask and max_diff < 1e-5
    big = torch.tensor([1000.0, 999.0, 998.0])
    print(f"naive softmax of [1000, 999, 998]  = {naive_softmax(big).tolist()}")
    print(f"stable softmax of [1000, 999, 998] = {[round(x, 4) for x in softmax(big).tolist()]}")
    print("self-check against transformers logits processors: OK")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    _self_check()

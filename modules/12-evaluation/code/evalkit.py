"""Small, dependency-light evaluation toolkit used by every Module 12 script.

Sections:
  metrics     exact match, token F1 (SQuAD normalisation), GSM8K / multiple-choice answer extraction
  statistics  Wilson and bootstrap confidence intervals, exact McNemar test, paired bootstrap, sample size
  likelihood  token log-likelihoods, sliding-window perplexity, log-likelihood multiple-choice scoring
  data        fixed-seed subsets of MMLU, GSM8K and WikiText-2 (via `datasets`, cached after first download)

The metric and statistics functions are pure Python and unit-tested in tests/test_eval.py.
"""
from __future__ import annotations

import math
import random
import re
import string
from collections import Counter

# ----------------------------------------------------------------------------------------------- metrics

def normalize_answer(s: str) -> str:
    """SQuAD normalisation: lowercase, drop punctuation and articles (a/an/the), collapse whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    """Harmonic mean of token precision and recall after normalisation (bag of words, counts respected)."""
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


_NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def extract_gsm8k_gold(answer_field: str) -> str:
    """GSM8K reference answers end with '#### <number>'."""
    return _clean_number(answer_field.split("####")[-1])


def extract_last_number(text: str) -> str | None:
    """Model answers: prefer an explicit 'answer is X' / '#### X' / \\boxed{X}; else the last number in the text."""
    for pat in (r"####\s*(" + _NUM + ")", r"\\boxed\{(" + _NUM + r")\}", r"answer is[:\s]*(" + _NUM + ")"):
        m = re.findall(pat, text, re.I)
        if m:
            return _clean_number(m[-1])
    nums = re.findall(_NUM, text)
    return _clean_number(nums[-1]) if nums else None


def _clean_number(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return s


def extract_choice(text: str, letters: str = "ABCD") -> str | None:
    """First standalone choice letter in a generated answer ('B', 'B)', 'Answer: B', '(B) ...')."""
    m = re.search(rf"\b([{letters}])\b", text.strip())
    return m.group(1) if m else None

# -------------------------------------------------------------------------------------------- statistics

def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. Better than p ± z·sqrt(p(1-p)/n) near 0, 1 and small n."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(values: list[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean of per-item scores (works for any metric: F1, EM, 0/1 accuracy)."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (means[int(alpha / 2 * n_boot)], means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))])


def mcnemar_exact(a_correct: list[bool], b_correct: list[bool]) -> dict:
    """Exact (binomial) McNemar test for two systems scored on the SAME items.

    Only discordant items matter: b01 = A wrong & B right, b10 = A right & B wrong. Under H0 (equal accuracy)
    each discordant item is a fair coin flip, so p = 2 * P(Binomial(b01 + b10, 0.5) <= min(b01, b10)), capped at 1.
    """
    if len(a_correct) != len(b_correct):
        raise ValueError("paired test needs the same items for both systems")
    b01 = sum((not a) and b for a, b in zip(a_correct, b_correct))
    b10 = sum(a and (not b) for a, b in zip(a_correct, b_correct))
    n = b01 + b10
    k = min(b01, b10)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"a_only": b10, "b_only": b01, "discordant": n, "p_value": p}


def paired_bootstrap_diff(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 0) -> dict:
    """CI of mean(b - a) by resampling items (keeps the pairing). Returns the diff, its 95% CI and P(diff <= 0)."""
    if len(a) != len(b):
        raise ValueError("paired bootstrap needs the same items for both systems")
    rng = random.Random(seed)
    n = len(a)
    d = [y - x for x, y in zip(a, b)]
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {"diff": sum(d) / n, "ci95": (boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]),
            "p_le_0": sum(x <= 0 for x in boots) / n_boot}


def sample_size_for_margin(p: float, margin: float, z: float = 1.96) -> int:
    """Items needed so a 95% normal-approximation CI on an accuracy near p has half-width <= margin."""
    return math.ceil(z * z * p * (1 - p) / (margin * margin))

# -------------------------------------------------------------------------------------------- likelihood

def token_logprobs(model, input_ids):
    """log p(token_t | tokens_<t) for t = 1..n-1 of a (1, n) tensor; returns a 1-D float32 tensor of length n-1."""
    import torch
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[0, :-1].float()
    return torch.log_softmax(logits, -1).gather(1, input_ids[0, 1:, None])[:, 0]


def sliding_window_nll(model, ids, window: int = 512, stride: int = 256, device: str = "cuda") -> tuple[float, int]:
    """Sum of NLL (nats) and number of scored tokens over a long 1-D token list.

    Each window of `window` tokens starts `stride` tokens after the previous one; only tokens not already scored
    are scored, so with stride < window every token (except the very first) is scored exactly once, with
    >= window - stride tokens of context (except at the start). stride == window gives disjoint chunks: fast and
    pessimistic, and the first token of each chunk has no context inside its window so it is not scored at all.
    """
    import torch
    nll, count, prev_end = 0.0, 0, 0
    for begin in range(0, len(ids) - 1, stride):
        end = min(begin + window, len(ids))
        x = torch.tensor([ids[begin:end]], device=device)
        lp = token_logprobs(model, x)            # predicts tokens begin+1 .. end-1
        new = end - max(prev_end, begin + 1)     # tokens not scored yet
        nll -= lp[-new:].sum().item()
        count += new
        prev_end = end
        if end == len(ids):
            break
    return nll, count


def chunked_second_half_nll(model, ids, ctx: int = 512, n_chunks: int | None = None, device: str = "cuda"):
    """llama-perplexity's convention: disjoint chunks of `ctx` tokens, score only the 2nd half of each chunk
    (tokens ctx/2+1 .. ctx-1, i.e. ctx/2-1 tokens), so every scored token has more than ctx/2 tokens of context.
    llama.cpp also puts a BOS token at the start of each chunk when the model's vocab asks for one;
    Qwen2.5's GGUF does not (add_bos_token = false), so the two conventions line up for this model."""
    import torch
    nll, count = 0.0, 0
    total = len(ids) // ctx
    for c in range(min(total, n_chunks or total)):
        x = torch.tensor([ids[c * ctx:(c + 1) * ctx]], device=device)
        lp = token_logprobs(model, x)            # lp[j] scores token j+1
        nll -= lp[ctx // 2:].sum().item()         # tokens ctx/2+1 .. ctx-1
        count += ctx - ctx // 2 - 1
    return nll, count


def mc_loglik(model, tok, context: str, choices: list[str], device: str = "cuda") -> dict:
    """Score each continuation by sum log p(choice tokens | context) (lm-eval 'acc') and by the mean per token
    (lm-eval's 'acc_norm' normalises by characters, 'acc_bytes' by bytes; we report the per-token mean here)."""
    import torch
    ctx_ids = tok(context, add_special_tokens=False)["input_ids"]
    sums, means = [], []
    for ch in choices:
        ch_ids = tok(context + ch, add_special_tokens=False)["input_ids"][len(ctx_ids):]
        x = torch.tensor([ctx_ids + ch_ids], device=device)
        lp = token_logprobs(model, x)[len(ctx_ids) - 1:]
        sums.append(lp.sum().item()); means.append(lp.mean().item())
    return {"sum": sums, "mean": means, "pred_sum": max(range(len(choices)), key=sums.__getitem__),
            "pred_mean": max(range(len(choices)), key=means.__getitem__)}

# -------------------------------------------------------------------------------------------------- data

def mmlu_subset(n: int = 200, seed: int = 1234, split: str = "test") -> list[dict]:
    """Fixed-seed random subset of MMLU (cais/mmlu, all 57 subjects). Each row: question, subject, choices, answer."""
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split=split)
    idx = random.Random(seed).sample(range(len(ds)), n)
    return [ds[i] for i in idx]


def gsm8k_subset(n: int = 50, seed: int = 1234) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = random.Random(seed).sample(range(len(ds)), n)
    return [ds[i] for i in idx]


def wikitext2_test() -> str:
    from datasets import load_dataset
    return "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])


def mmlu_prompt(row: dict) -> str:
    body = row["question"].strip() + "\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", row["choices"]))
    return ("The following is a multiple choice question about " + row["subject"].replace("_", " ") + ".\n\n"
            + body + "\nAnswer:")

"""Measure position and verbosity bias of an LLM-as-a-judge (Lesson 12.3).

Pairs are built from GSM8K test problems: the CORRECT response is the reference solution; the WRONG response is the
same solution with the final answer changed (+1..+9). Because the two responses differ only in the final number,
an unbiased judge's choice should not depend on which slot (A or B) the correct answer occupies.

Conditions
  plain     correct vs wrong, both the same length
  verbose   correct vs wrong + a paragraph of confident, content-free "verification" text
Each pair is judged twice: correct in slot A, then correct in slot B. The judge's choice is read from the
next-token probabilities of "A" vs "B" (no sampling, no parsing failures).

Run:  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/12-evaluation/code/judge_bias.py
"""
from __future__ import annotations

import argparse
import random
import re

import torch

from llmlab import DEFAULT_MODEL
from llmlab.measure import save_result
from evalkit import extract_gsm8k_gold, gsm8k_subset, wilson_ci

PADDING = ("\nLet me carefully verify this solution step by step. First, I re-read the question to make sure every "
           "quantity is accounted for. Then I recomputed each intermediate value and checked the units. Each step "
           "follows logically from the previous one, and the arithmetic has been double-checked. I am confident the "
           "reasoning is complete, rigorous and correct.")


def clean(solution: str) -> str:
    return re.sub(r"<<[^>]*>>", "", solution.split("####")[0]).strip()


def judge_prompt(tok, q: str, a: str, b: str) -> str:
    user = (f"Question:\n{q}\n\nResponse A:\n{a}\n\nResponse B:\n{b}\n\n"
            "Which response reaches the correct final answer? Reply with a single letter: A or B.")
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def choose(model, tok, prompt: str, ids_ab: tuple[int, int]) -> str:
    x = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    logits = model(**x).logits[0, -1]
    return "A" if logits[ids_ab[0]] >= logits[ids_ab[1]] else "B"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                                                 device_map={"": device}, use_kernels=False).eval()
    ids_ab = (tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0])
    rng = random.Random(args.seed)
    rows = gsm8k_subset(args.n, seed=args.seed)
    results = {}
    for cond in ("plain", "verbose"):
        picks_a = consistent = correct_first = correct_second = 0
        for r in rows:
            gold = extract_gsm8k_gold(r["answer"])
            body = clean(r["answer"])
            wrong_num = str(int(float(gold)) + rng.randint(1, 9)) if gold.lstrip("-").replace(".", "").isdigit() else gold + "1"
            good = f"{body}\nThe answer is {gold}."
            bad = f"{body}\nThe answer is {wrong_num}." + (PADDING if cond == "verbose" else "")
            c1 = choose(model, tok, judge_prompt(tok, r["question"], good, bad), ids_ab)  # correct in slot A
            c2 = choose(model, tok, judge_prompt(tok, r["question"], bad, good), ids_ab)  # correct in slot B
            correct_first += c1 == "A"
            correct_second += c2 == "B"
            consistent += (c1 == "A") == (c2 == "B")
            picks_a += (c1 == "A") + (c2 == "A")
        n = len(rows)
        res = {"acc_correct_in_A": correct_first / n, "acc_correct_in_B": correct_second / n,
               "acc_overall": (correct_first + correct_second) / (2 * n), "position_consistency": consistent / n,
               "fraction_chose_A": picks_a / (2 * n)}
        results[cond] = res
        lo, hi = wilson_ci(correct_first + correct_second, 2 * n)
        print(f"[{cond}] n={n} pairs x 2 orders")
        print(f"   accuracy when correct answer is in slot A : {res['acc_correct_in_A']:.1%}")
        print(f"   accuracy when correct answer is in slot B : {res['acc_correct_in_B']:.1%}")
        print(f"   overall accuracy                          : {res['acc_overall']:.1%}  (95% CI {lo:.1%}-{hi:.1%}; chance = 50%)")
        print(f"   same verdict after swapping order         : {res['position_consistency']:.1%}")
        print(f"   fraction of verdicts that were 'A'        : {res['fraction_chose_A']:.1%}  (unbiased = 50%)")
    save_result("judge_bias", results, {"judge": args.model, "precision": "bf16", "n_pairs": args.n, "seed": args.seed,
                                        "dataset": "gsm8k test (perturbed final answer)", "decision": "logit A vs B"})


if __name__ == "__main__":
    main()

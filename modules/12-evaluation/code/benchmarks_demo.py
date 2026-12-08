"""Task benchmarks from scratch (Lesson 12.2) on Qwen2.5-0.5B-Instruct.

  mmlu   100 fixed-seed MMLU test items scored three ways:
           (a) log-likelihood of " A"/" B"/" C"/" D" after "Answer:"  (lm-evaluation-harness's MMLU method)
           (b) log-likelihood of the full answer TEXT (sum and per-token mean)
           (c) generation: chat template, greedy, parse the first letter
  gsm8k  40 GSM8K test problems, chat template, greedy (max 320 new tokens); strict ('#### N' / 'answer is N')
         vs flexible (last number) answer extraction
  niah   needle-in-a-haystack: a passcode hidden at 5 depths in 1k-16k tokens of filler
  ifeval six instructions with programmatically verifiable constraints (a mini IFEval)

Run:  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/12-evaluation/code/benchmarks_demo.py
      (add --only mmlu / gsm8k / niah / ifeval to run one part)
"""
from __future__ import annotations

import argparse
import random
import re
import time

import torch

from llmlab import DEFAULT_MODEL
from llmlab.measure import save_result
from evalkit import (extract_choice, extract_gsm8k_gold, extract_last_number, gsm8k_subset, mc_loglik,
                     mmlu_prompt, mmlu_subset, wilson_ci)


@torch.no_grad()
def generate(model, tok, user_msgs: list[str], max_new: int, batch: int = 8) -> list[str]:
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(user_msgs), batch):
        prompts = [tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
                   for u in user_msgs[i:i + batch]]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


def ci(k, n):
    lo, hi = wilson_ci(k, n)
    return f"{k}/{n} = {k / n:.1%} (95% CI {lo:.1%}-{hi:.1%})"


def run_mmlu(model, tok, n):
    rows = mmlu_subset(n)
    letter = text_sum = text_mean = gen_ok = agree = 0
    t0 = time.perf_counter()
    letter_preds = []
    for r in rows:
        p = mmlu_prompt(r)
        a = mc_loglik(model, tok, p, [" A", " B", " C", " D"])
        b = mc_loglik(model, tok, p, [" " + c for c in r["choices"]])
        letter += a["pred_sum"] == r["answer"]; letter_preds.append(a["pred_sum"])
        text_sum += b["pred_sum"] == r["answer"]
        text_mean += b["pred_mean"] == r["answer"]
    ll_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    gens = generate(model, tok, [mmlu_prompt(r) + "\nReply with only the letter of the correct answer." for r in rows], 5)
    gen_s = time.perf_counter() - t0
    unparsed = 0
    for g, r, lp in zip(gens, rows, letter_preds):
        c = extract_choice(g)
        unparsed += c is None
        gen_ok += c == "ABCD"[r["answer"]]
        agree += c == "ABCD"[lp]
    print(f"MMLU ({n} items, seed 1234, all subjects)")
    print(f"   (a) log-lik of letter ' A'..' D'     : {ci(letter, n)}   [{ll_s:.1f}s incl. (b)]")
    print(f"   (b) log-lik of answer text, sum      : {ci(text_sum, n)}")
    print(f"       log-lik of answer text, mean/tok : {ci(text_mean, n)}")
    print(f"   (c) generate + parse first letter    : {ci(gen_ok, n)}   [{gen_s:.1f}s], unparseable={unparsed}")
    print(f"   (a) and (c) pick the same letter on {agree}/{n} items")
    print(f"   example generation: {gens[0]!r}")
    return {"letter_loglik": letter / n, "text_loglik_sum": text_sum / n, "text_loglik_mean": text_mean / n,
            "generative": gen_ok / n, "agree_a_c": agree / n, "n": n}


def run_gsm8k(model, tok, n):
    rows = gsm8k_subset(n)
    t0 = time.perf_counter()
    outs = generate(model, tok, [r["question"] + "\nSolve step by step, then write the final answer as "
                                 "'The answer is N'." for r in rows], 320)
    secs = time.perf_counter() - t0
    strict = flexible = 0
    for o, r in zip(outs, rows):
        gold = extract_gsm8k_gold(r["answer"])
        m = re.findall(r"answer is[:\s]*\$?(-?[\d,]*\.?\d+)", o, re.I)
        strict += bool(m) and m[-1].replace(",", "").rstrip(".") == gold
        flexible += extract_last_number(o) == gold
    print(f"GSM8K ({n} items, chat, greedy, {secs:.1f}s)")
    print(f"   strict  ('The answer is N')  : {ci(strict, n)}")
    print(f"   flexible (answer phrase or last number) : {ci(flexible, n)}")
    print(f"   example tail: {outs[0][-160:]!r}")
    return {"strict": strict / n, "flexible": flexible / n, "n": n}


FILLER = ["The grass is green.", "The sky is blue.", "The sun is yellow.", "Here we go.", "There and back again.",
          "Rivers flow toward the sea.", "Bread is baked in an oven.", "Trains run on rails."]


def run_niah(model, tok, lengths, depths, seed=0):
    rng = random.Random(seed)
    print("Needle in a haystack (1 = passcode retrieved exactly)")
    print("   tokens " + "".join(f"{f'd={d:.0%}':>8}" for d in depths))
    grid = {}
    for L in lengths:
        row = []
        for d in depths:
            code = str(rng.randint(10000, 99999))
            needle = f" The secret passcode is {code}. "
            sentences, n_tok = [], 0
            while n_tok < L:
                s = rng.choice(FILLER)
                sentences.append(s); n_tok += len(tok.encode(" " + s, add_special_tokens=False))
            pos = int(len(sentences) * d)
            hay = " ".join(sentences[:pos]) + needle + " ".join(sentences[pos:])
            ans = generate(model, tok, [hay + "\n\nWhat is the secret passcode mentioned in the text above? "
                                        "Reply with the number only."], 12, batch=1)[0]
            row.append(int(code in ans))
        grid[L] = row
        print(f"   {L:>6} " + "".join(f"{v:>8}" for v in row))
    return grid


IFEVAL = [
    ("Write a sentence about the ocean in all lowercase letters.", lambda o: o.strip() != "" and o == o.lower()),
    ("List three fruits as a bulleted list using '-' bullets and nothing else.",
     lambda o: len([l for l in o.strip().splitlines() if l.strip().startswith("-")]) == 3
     and all(l.strip().startswith("-") for l in o.strip().splitlines() if l.strip())),
    ("Describe a cat in fewer than 20 words.", lambda o: 0 < len(o.split()) < 20),
    ("Answer in exactly two sentences: why is the sky blue?",
     lambda o: len([s for s in re.split(r"(?<=[.!?])\s+", o.strip()) if s]) == 2),
    ("Write one sentence about coffee that includes the word 'aroma'.", lambda o: "aroma" in o.lower()),
    ("Reply with a JSON object with a single key \"color\" whose value is a color name. No other text.",
     lambda o: re.fullmatch(r"\s*\{\s*\"color\"\s*:\s*\"[A-Za-z ]+\"\s*\}\s*", o) is not None),
]


def run_ifeval(model, tok):
    outs = generate(model, tok, [p for p, _ in IFEVAL], 80)
    ok = [bool(check(o)) for (_, check), o in zip(IFEVAL, outs)]
    print(f"Mini-IFEval: {sum(ok)}/{len(ok)} instructions followed (strict check)")
    for (p, _), o, k in zip(IFEVAL, outs, ok):
        print(f"   [{'PASS' if k else 'FAIL'}] {p[:60]:<60} -> {o.strip()[:70]!r}")
    return {"passed": sum(ok), "n": len(ok)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--only", choices=["mmlu", "gsm8k", "niah", "ifeval"], default=None)
    ap.add_argument("--mmlu-n", type=int, default=100)
    ap.add_argument("--gsm8k-n", type=int, default=40)
    ap.add_argument("--niah-lengths", type=int, nargs="+", default=[1000, 4000, 8000, 16000])
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("this demo expects a CUDA GPU (it would take ~30 min on CPU); see the lesson's recorded output")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0},
                                                 use_kernels=False).eval()
    res = {}
    if args.only in (None, "mmlu"):
        res["mmlu"] = run_mmlu(model, tok, args.mmlu_n)
    if args.only in (None, "gsm8k"):
        res["gsm8k"] = run_gsm8k(model, tok, args.gsm8k_n)
    if args.only in (None, "niah"):
        res["niah"] = run_niah(model, tok, args.niah_lengths, [0.0, 0.25, 0.5, 0.75, 1.0])
    if args.only in (None, "ifeval"):
        res["ifeval"] = run_ifeval(model, tok)
    save_result("m12_benchmarks", res, {"model": args.model, "precision": "bf16", "decoding": "greedy",
                                        "mmlu_seed": 1234, "gsm8k_seed": 1234})


if __name__ == "__main__":
    main()

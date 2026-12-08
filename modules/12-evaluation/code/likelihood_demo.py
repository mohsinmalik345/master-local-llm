"""Likelihood metrics from scratch (Lesson 12.1).

  1. Per-token log-probabilities of one sentence -> log-likelihood, cross-entropy, perplexity (by hand).
  2. WikiText-2 (test) perplexity with a sliding window: window 512, strides 512 / 256 / 128, plus llama.cpp's
     'score the second half of each chunk' convention, on the first --tokens tokens.
  3. Tokenizer dependence: GPT-2 (124M) vs Qwen2.5-0.5B on the same text. Token-level perplexity is not comparable
     across tokenizers; bits per byte (total NLL / ln 2 / UTF-8 bytes) is.

Run:  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/12-evaluation/code/likelihood_demo.py
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import torch

from llmlab import DEFAULT_MODEL
from llmlab.measure import save_result
from evalkit import chunked_second_half_nll, sliding_window_nll, token_logprobs, wikitext2_test


def load(name, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                                                 device_map={"": device}, use_kernels=False).eval()
    return tok, model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--compare-model", default="gpt2", help="a model with a different tokenizer")
    ap.add_argument("--tokens", type=int, default=16384, help="how many Qwen tokens of WikiText-2 to score")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # token strings (e.g. 'Ġ') on a cp1252 console
    dev = args.device

    tok, model = load(args.model, dev)
    # 1) one sentence, by hand
    s = "The capital of France is Paris, and the capital of Japan is Tokyo."
    ids = tok(s, return_tensors="pt").input_ids.to(dev)
    lp = token_logprobs(model, ids)
    print("1) per-token log-probabilities (token -> p(token | previous tokens))")
    for t, l in zip(tok.convert_ids_to_tokens(ids[0, 1:]), lp.tolist()):
        print(f"   {t!r:>12}  log p = {l:7.3f}   p = {math.exp(l):.3f}")
    ll = lp.sum().item()
    ce = -ll / len(lp)
    print(f"   log-likelihood = {ll:.3f} nats over {len(lp)} predicted tokens")
    print(f"   cross-entropy  = {ce:.3f} nats/token = {ce / math.log(2):.3f} bits/token")
    print(f"   perplexity     = exp(CE) = {math.exp(ce):.2f}")

    # 2) sliding-window perplexity on WikiText-2
    text = wikitext2_test()
    all_ids = tok(text, add_special_tokens=False)["input_ids"]
    ids_n = all_ids[: args.tokens]
    n_chars = len(tok.decode(ids_n))
    print(f"\n2) WikiText-2 test: {len(all_ids):,} Qwen tokens in total; scoring the first {len(ids_n):,} "
          f"({n_chars:,} characters)")
    rows = {}
    for window, stride in [(512, 512), (512, 256), (512, 128), (2048, 2048), (2048, 512)]:
        t0 = time.perf_counter()
        nll, cnt = sliding_window_nll(model, ids_n, window, stride, dev)
        secs = time.perf_counter() - t0
        rows[f"w{window}_s{stride}"] = math.exp(nll / cnt)
        print(f"   window {window:>4} stride {stride:>4}: PPL = {math.exp(nll / cnt):7.3f}  "
              f"({cnt:,} tokens scored, {secs:5.1f}s, {math.ceil(max(len(ids_n) - window, 0) / stride) + 1} forward passes)")
    nll, cnt = chunked_second_half_nll(model, ids_n, 512, device=dev)
    rows["llamacpp_c512"] = math.exp(nll / cnt)
    print(f"   llama.cpp convention (ctx 512, score 2nd half): PPL = {math.exp(nll / cnt):7.3f} ({cnt:,} tokens scored)")

    # 3) tokenizer dependence on the same characters
    sample = tok.decode(ids_n[:4096])
    n_bytes = len(sample.encode("utf-8"))
    n_words = len(sample.split())
    print(f"\n3) same text ({n_bytes:,} UTF-8 bytes, {n_words:,} whitespace words), two tokenizers, window 1024 stride 512")
    out = {}
    for name in (args.model, args.compare_model):
        t, m = (tok, model) if name == args.model else load(name, dev)
        ids_c = t(sample, add_special_tokens=False)["input_ids"]
        nll, cnt = sliding_window_nll(m, ids_c, 1024, 512, dev)
        out[name] = {"tokens": len(ids_c), "ppl_token": math.exp(nll / cnt), "bits_per_byte": nll / math.log(2) / n_bytes,
                     "ppl_word": math.exp(nll / n_words)}
        print(f"   {name:<28} tokens={len(ids_c):>5}  bytes/token={n_bytes / len(ids_c):.2f}  "
              f"PPL/token={out[name]['ppl_token']:7.2f}  bits/byte={out[name]['bits_per_byte']:.3f}  "
              f"PPL/word={out[name]['ppl_word']:7.2f}")
    save_result("m12_likelihood", {"wikitext2_ppl": rows, "tokenizer_compare": out},
                {"model": args.model, "precision": "bf16" if dev == "cuda" else "fp32", "tokens": len(ids_n),
                 "dataset": "Salesforce/wikitext wikitext-2-raw-v1 test", "device": dev})


if __name__ == "__main__":
    main()

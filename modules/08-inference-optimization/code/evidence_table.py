"""Lesson 8.5 -- Collect the measurements this module saved and print them as one evidence table.

Reads the JSONL files written by the Module 8 scripts (via llmlab.measure.save_result) in ~/llm-lab/results and
prints, per technique, the baseline and the optimized number on the reference machine. Missing files are reported
(run the corresponding script first). CPU only; no model.

Run:
    python modules/08-inference-optimization/code/evidence_table.py
"""
from __future__ import annotations

import argparse

from llmlab.measure import load_results


def last(records, **match):
    hits = [r for r in records if all(r["config"].get(k) == v for k, v in match.items())]
    return hits[-1]["result"] if hits else None


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    rows = []
    sd = load_results("m08_sdpa_backends")
    for n in (2048, 8192):
        m, c = last(sd, seq=n, backend="math"), last(sd, seq=n, backend="cudnn")
        if m and c and "ms" in m and "ms" in c:
            rows.append((f"fused attention (cuDNN vs math), {n} tok", "attention ms", m["ms"], c["ms"],
                         f"extra MiB {m['extra_mib']:.0f} -> {c['extra_mib']:.0f}"))
    cs = load_results("m08_compile_static")
    d, s = last(cs, variant="dynamic"), last(cs, variant="static")
    g = last(cs, variant="static+cudagraphs")
    if d and s:
        rows.append(("static KV cache (no compile)", "decode tok/s", d["decode_tok_s"], s["decode_tok_s"], "HF eager"))
    if d and g:
        rows.append(("torch.compile backend=cudagraphs", "decode tok/s", d["decode_tok_s"], g["decode_tok_s"],
                     "Windows, no triton"))
    hb = load_results("m08_hf_batching")
    b1, st, cb = (last(hb, mode=k) for k in ("sequential (b=1)", "static (b=16)", "continuous (generate_batch)"))
    if b1 and st:
        rows.append(("static batching b=16 vs b=1", "useful tok/s", b1["tok_s"], st["tok_s"], "32 prompts"))
    if st and cb:
        rows.append(("continuous vs static batching", "useful tok/s", st["tok_s"], cb["tok_s"], "32 prompts"))
    sp = load_results("m08_speculative")
    for task in ("rewrite-code", "free-text"):
        base = last(sp, task=task, mode="baseline")
        for mode in ("assisted", "prompt-lookup"):
            r = last(sp, task=task, mode=mode)
            if base and r:
                rows.append((f"speculative: {mode}, {task}", "decode tok/s", base["tok_s"], r["tok_s"],
                             f"tokens/pass {r['tokens_per_pass']:.2f}"))
    ls = load_results("m08_llamacpp_speculative")
    for task in ("rewrite-code", "free-text"):
        base = last(ls, task=task, mode="none")
        for mode in ("draft", "ngram"):
            r = last(ls, task=task, mode=mode)
            if base and r and base.get("tok_s") and r.get("tok_s"):
                rows.append((f"llama.cpp speculative: {mode}, {task}", "decode tok/s", base["tok_s"], r["tok_s"], ""))
    if not rows:
        raise SystemExit("No Module 8 results found in ~/llm-lab/results; run the lesson scripts first.")
    print(f"{'technique':<46}{'metric':<14}{'before':>10}{'after':>10}{'ratio':>7}  note")
    for name, metric, a, b, note in rows:
        ratio = (a / b) if "ms" in metric else (b / a)   # ratio > 1 means better
        print(f"{name:<46}{metric:<14}{a:10.2f}{b:10.2f}{ratio:7.2f}  {note}")


if __name__ == "__main__":
    main()

"""Lesson 8.4 -- Speculative decoding: the acceptance-rate math, then real runs in Hugging Face generate().

Theory (Leviathan et al. 2023): a draft proposes gamma tokens, the target verifies them in ONE forward pass.
With per-token acceptance probability alpha (assumed i.i.d.), tokens produced per target pass:
    E[tokens] = (1 - alpha**(gamma + 1)) / (1 - alpha)
Wall-clock speed-up, if one draft step costs c target-steps:
    speedup = E[tokens] / (gamma * c + 1)

Real runs (--run), all greedy so the output must equal plain greedy decoding:
  baseline        target alone
  assisted        target + draft model sharing the tokenizer (Qwen2.5-0.5B drafting for Qwen2.5-1.5B)
  prompt-lookup   no draft model: candidates are copied from n-gram matches in the prompt
We count target forward passes with a hook to measure tokens/pass and back out alpha.

Run:
    python modules/08-inference-optimization/code/speculative.py                 # theory table only (CPU)
    python tools/gpu_lock_run.py python modules/08-inference-optimization/code/speculative.py --run
"""
from __future__ import annotations

import argparse

DOC = """def moving_average(values, window):
    if window <= 0:
        raise ValueError("window must be positive")
    result = []
    total = 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        if i >= window - 1:
            result.append(total / window)
    return result
"""

TASKS = {
    "rewrite-code": ("Rename the function below to `rolling_mean` and the variable `total` to `acc`. "
                     "Return the full code only.\n\n" + DOC),
    "free-text": "Write a short paragraph about the history of the bicycle.",
}


def expected_tokens(alpha: float, gamma: int) -> float:
    if alpha >= 1.0:
        return gamma + 1.0
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def speedup(alpha: float, gamma: int, c: float) -> float:
    return expected_tokens(alpha, gamma) / (gamma * c + 1)


def alpha_from_tokens_per_pass(e: float, gamma: int) -> float:
    """Invert expected_tokens by bisection (it is increasing in alpha)."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if expected_tokens(mid, gamma) < e else (lo, mid)
    return (lo + hi) / 2


def theory_table(c: float):
    gammas = [1, 2, 3, 4, 5, 8]
    print(f"Expected speed-up E[tokens]/(gamma*c+1) with draft cost c={c} (rows alpha, cols gamma):")
    print("alpha " + "".join(f"{g:>7}" for g in gammas))
    for a in (0.5, 0.6, 0.7, 0.8, 0.9):
        print(f"{a:5.1f} " + "".join(f"{speedup(a, g, c):7.2f}" for g in gammas))


def real_runs(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from llmlab.measure import save_result, time_generate
    if not torch.cuda.is_available():
        raise SystemExit("--run needs a CUDA GPU (or edit device_map to 'cpu' and expect minutes per run).")
    tok = AutoTokenizer.from_pretrained(args.target)
    target = AutoModelForCausalLM.from_pretrained(args.target, dtype=torch.bfloat16, device_map="cuda",
                                                  use_kernels=False).eval()  # Hub kernels need triton (absent on Windows)
    draft = AutoModelForCausalLM.from_pretrained(args.draft, dtype=torch.bfloat16, device_map="cuda",
                                                  use_kernels=False).eval()  # Hub kernels need triton (absent on Windows)
    draft.generation_config.num_assistant_tokens = args.gamma
    draft.generation_config.num_assistant_tokens_schedule = "constant"
    draft.generation_config.assistant_confidence_threshold = 0.0   # never stop drafting early
    calls = {"n": 0}
    target.register_forward_pre_hook(lambda m, a: calls.__setitem__("n", calls["n"] + 1))
    print(f"target={args.target} draft={args.draft} gamma={args.gamma} new_tokens={args.new_tokens} greedy")
    print(f"{'task':<14}{'mode':<15}{'tok/s':>7}{'speedup':>8}{'tokens/pass':>12}{'alpha~':>7}  identical")
    for task, text in TASKS.items():
        enc = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True).to("cuda")
        ids, mask = enc["input_ids"], enc["attention_mask"]
        modes = {"baseline": {}, "assisted": {"assistant_model": draft},
                 "prompt-lookup": {"prompt_lookup_num_tokens": args.gamma}}
        base_out, base_tps = None, None
        for mode, kw in modes.items():
            time_generate(target, ids, mask, max_new_tokens=8, do_sample=False, **kw)        # warm-up
            calls["n"] = 0
            r = time_generate(target, ids, mask, max_new_tokens=args.new_tokens, do_sample=False, **kw)
            tps = r["new_tokens"] / r["total_s"]
            passes = max(calls["n"] - 1, 1)                     # minus the prefill pass
            per_pass = (r["new_tokens"] - 1) / passes
            alpha = alpha_from_tokens_per_pass(per_pass, args.gamma) if mode != "baseline" else float("nan")
            if base_out is None:
                base_out, base_tps = r["output_ids"], tps
            n = min(base_out.shape[1], r["output_ids"].shape[1])
            same = torch.equal(base_out[:, :n], r["output_ids"][:, :n])
            print(f"{task:<14}{mode:<15}{tps:7.1f}{tps / base_tps:8.2f}{per_pass:12.2f}{alpha:7.2f}  {same}")
            save_result("m08_speculative", {"tok_s": tps, "tokens_per_pass": per_pass, "alpha_est": alpha,
                                            "identical": same, "new_tokens": r["new_tokens"]},
                        {"target": args.target, "draft": args.draft if mode == "assisted" else None, "mode": mode,
                         "task": task, "gamma": args.gamma, "dtype": "bf16", "greedy": True}, include_hardware=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c", type=float, default=0.4, help="draft step cost relative to a target step")
    ap.add_argument("--run", action="store_true", help="also run the real HF experiment (GPU)")
    ap.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--draft", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--gamma", type=int, default=4)
    ap.add_argument("--new-tokens", type=int, default=160)
    args = ap.parse_args()
    theory_table(args.c)
    if args.run:
        real_runs(args)


if __name__ == "__main__":
    main()

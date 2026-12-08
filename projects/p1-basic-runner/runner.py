"""Project P1 -- a basic local LLM runner you fully understand.

Loads a pretrained model, renders prompts with the model's chat template, generates, and reports:
  * load time, weight memory, peak GPU memory, process RAM
  * TTFT (prefill), decode tokens/s, total latency  (llmlab.measure.time_generate)
  * per-step inspection: the chosen token, its probability and the top-k alternatives (raw logits -> softmax)
Each prompt's metrics are appended to ~/llm-lab/results/basic_runner.jsonl.

Run (through the lab lock, from the course root):
  ~/llm-lab/venv/Scripts/python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python \
      projects/p1-basic-runner/runner.py --config projects/p1-basic-runner/config.json
  ... runner.py --prompt "What is RoPE?" --max-new-tokens 48 --temperature 0.7 --seed 1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llmlab import DEFAULT_MODEL  # noqa: E402
from llmlab.measure import cuda_memory, save_result, time_generate  # noqa: E402

DEFAULTS = {"model": DEFAULT_MODEL, "revision": None, "device": None, "dtype": "bf16",
            "system": "You are a concise assistant.", "prompts": ["What is a KV cache? Answer in one sentence."],
            "max_new_tokens": 64, "temperature": 0.0, "top_p": 1.0, "seed": 0, "inspect_steps": 8, "top_k_show": 5}


def load_config(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="JSON file; command-line flags override it")
    ap.add_argument("--model")
    ap.add_argument("--revision", help="commit hash to pin")
    ap.add_argument("--device", help="cuda | mps | cpu (default: auto)")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--system")
    ap.add_argument("--prompt", action="append", dest="prompts", help="repeatable")
    ap.add_argument("--max-new-tokens", type=int)
    ap.add_argument("--temperature", type=float, help="0 = greedy")
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--inspect-steps", type=int, help="generation steps to show top-k for")
    ap.add_argument("--top-k-show", type=int)
    a = vars(ap.parse_args(argv))
    cfg = dict(DEFAULTS)
    config_path = a.pop("config")
    if config_path:
        cfg.update(json.loads(Path(config_path).read_text()))
    cfg.update({k: v for k, v in a.items() if v is not None})
    if cfg["temperature"] < 0 or cfg["max_new_tokens"] < 1:
        raise SystemExit("temperature must be >= 0 and max_new_tokens >= 1")
    return cfg


def sampling_kwargs(cfg: dict) -> dict:
    """Explicit settings so the repo's generation_config.json (Qwen: T=0.7, top_p=0.8, top_k=20,
    repetition_penalty=1.1) cannot silently change what we measure."""
    if cfg["temperature"] == 0:
        return dict(do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)
    return dict(do_sample=True, temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=None,
                repetition_penalty=1.0)


def top_k_table(logits, k: int, tok) -> list[tuple[str, float]]:
    import torch
    probs = torch.softmax(logits.float(), dim=-1)
    p, idx = probs.topk(k)
    return [(tok.decode([int(i)]), float(q)) for q, i in zip(p, idx)]


def main(argv=None):
    cfg = load_config(argv)
    try:
        import psutil
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        sys.exit(f"Missing package ({e}). pip install torch transformers accelerate psutil")
    device = cfg["device"] or ("cuda" if torch.cuda.is_available() else
                               "mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        sys.exit("--device cuda requested but torch.cuda.is_available() is False (CPU-only torch or no driver).")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[cfg["dtype"]]

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
    with cuda_memory() as mem:
        model = AutoModelForCausalLM.from_pretrained(cfg["model"], revision=cfg["revision"], dtype=dtype).to(device)
    model.eval()
    if device == "cuda":
        torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())
    rss = psutil.Process(os.getpid()).memory_info().rss / 2**30
    print(f"model {cfg['model']} | {n_params / 1e6:.1f} M params | {cfg['dtype']} on {device}")
    print(f"load {load_s:.2f} s | weights on GPU {mem.get('end_gb', 0):.3f} GiB | process RAM {rss:.2f} GiB")

    for prompt in cfg["prompts"]:
        msgs = [{"role": "system", "content": cfg["system"]}, {"role": "user", "content": prompt}]
        rendered = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        enc = tok(rendered, return_tensors="pt").to(device)
        n_in = enc["input_ids"].shape[1]
        print("\n" + "=" * 100 + f"\nrendered prompt ({n_in} tokens):\n{rendered}")

        kw = sampling_kwargs(cfg)
        time_generate(model, enc["input_ids"], enc["attention_mask"], max_new_tokens=4, **kw)  # warm-up
        torch.manual_seed(cfg["seed"])
        with cuda_memory() as m:
            r = time_generate(model, enc["input_ids"], enc["attention_mask"],
                              max_new_tokens=cfg["max_new_tokens"], **kw)
        text = tok.decode(r["output_ids"][0, n_in:], skip_special_tokens=True)
        print(f"output: {text!r}")
        print(f"metrics: TTFT {r['ttft_s'] * 1e3:.1f} ms (prefill {r['prefill_tok_s'] or 0:.0f} tok/s) | "
              f"decode {r['decode_tok_s'] or 0:.1f} tok/s | {r['new_tokens']} tokens in {r['total_s']:.2f} s | "
              f"peak GPU {m.get('peak_gb', 0):.3f} GiB")

        # Inspection pass: same seed, raw logits per step (output_logits = before any sampling processor)
        torch.manual_seed(cfg["seed"])
        out = model.generate(**enc, max_new_tokens=min(cfg["inspect_steps"], cfg["max_new_tokens"]),
                             output_logits=True, return_dict_in_generate=True, **kw)
        print(f"\n{'step':>4}  {'chosen':<16}{'p':>7}   top-{cfg['top_k_show']} alternatives")
        for step, logits in enumerate(out.logits):
            chosen = int(out.sequences[0, n_in + step])
            p_chosen = float(torch.softmax(logits[0].float(), -1)[chosen])
            alts = "  ".join(f"{t!r}:{p:.2f}" for t, p in top_k_table(logits[0], cfg["top_k_show"], tok))
            print(f"{step:>4}  {tok.decode([chosen])!r:<16}{p_chosen:>7.3f}   {alts}")

        save_result("basic_runner", {**r, "load_s": load_s, "weights_gib": mem.get("end_gb"),
                                     "peak_gib": m.get("peak_gb"), "process_ram_gib": rss, "text": text}, {
            "model": cfg["model"], "revision": cfg["revision"], "dtype": cfg["dtype"], "device": device,
            "framework": f"transformers {transformers.__version__}", "batch": 1, "kv_dtype": cfg["dtype"],
            "prompt": prompt, "max_new_tokens": cfg["max_new_tokens"], **sampling_kwargs(cfg), "seed": cfg["seed"]})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # model text on a cp1252 console
    main()

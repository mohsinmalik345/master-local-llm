"""Project 2, Transformers side: load the model in several precisions / quantizations and measure
VRAM, perplexity, KL divergence + top-1 agreement vs the BF16 baseline, speed and greedy outputs.

Every variant is appended to ~/llm-lab/results/quant_lab.jsonl (llmlab.measure.save_result).

Run (from the course root; split the variants over several runs to keep each locked job short):
  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python projects/p2-quantization-lab/hf_quant_eval.py \
      --variants bf16 fp16 bnb-int8
  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python projects/p2-quantization-lab/hf_quant_eval.py \
      --variants bnb-nf4 bnb-nf4-dq bnb-fp4
  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python projects/p2-quantization-lab/hf_quant_eval.py \
      --variants hqq-4bit quanto-int8 quanto-int4
"""
import argparse
import gc
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab_config as C  # noqa: E402  (also puts quantlib on sys.path)
import quantlib as ql  # noqa: E402
from llmlab import DEFAULT_MODEL  # noqa: E402
from llmlab.measure import cuda_memory, save_result, time_generate  # noqa: E402

VARIANTS = ["bf16", "fp16", "bnb-int8", "bnb-nf4", "bnb-nf4-dq", "bnb-fp4", "hqq-4bit", "quanto-int8", "quanto-int4"]


def load(variant, model_name):
    """Return (model, description). Raises SystemExit-free exceptions with an install hint on missing packages."""
    import transformers as tf
    kw = {"device_map": "cuda", "revision": C.MODEL_REVISION}
    if variant in ("bf16", "fp16"):
        return tf.AutoModelForCausalLM.from_pretrained(model_name, dtype=getattr(torch, "bfloat16" if variant ==
                                                       "bf16" else "float16"), **kw), f"{variant} weights"
    if variant.startswith("bnb"):
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as e:
            raise RuntimeError("pip install bitsandbytes") from e
        if variant == "bnb-int8":
            q = tf.BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
            desc = "LLM.int8(): int8 weights (per-row absmax), outlier features >6 in fp16"
        else:
            qt = "fp4" if variant == "bnb-fp4" else "nf4"
            dq = variant == "bnb-nf4-dq"
            q = tf.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=qt, bnb_4bit_use_double_quant=dq,
                                      bnb_4bit_compute_dtype=torch.bfloat16)
            desc = f"{qt.upper()} blocksize 64, double quant={dq}, compute bf16"
        return tf.AutoModelForCausalLM.from_pretrained(model_name, quantization_config=q, dtype=torch.bfloat16,
                                                       **kw), desc
    if variant == "hqq-4bit":
        try:
            import hqq  # noqa: F401
        except ImportError as e:
            raise RuntimeError("pip install hqq") from e
        return tf.AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=tf.HqqConfig(nbits=4, group_size=64), dtype=torch.bfloat16, **kw), \
            "HQQ 4-bit, group 64, calibration-free"
    if variant.startswith("quanto"):
        try:
            import optimum.quanto  # noqa: F401
        except ImportError as e:
            raise RuntimeError("pip install optimum-quanto") from e
        w = variant.split("-")[1]
        return tf.AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=tf.QuantoConfig(weights=w), dtype=torch.bfloat16, **kw), \
            f"optimum-quanto {w} weights"
    raise ValueError(variant)


@torch.no_grad()
def greedy_outputs(model, tok):
    outs = []
    for p in C.PROMPTS:
        enc = tok(p, return_tensors="pt").to("cuda")
        o = model.generate(**enc, max_new_tokens=C.GEN_NEW_TOKENS, do_sample=False, top_p=None, top_k=None,
                           temperature=None)
        outs.append(o[0, enc.input_ids.shape[1]:].tolist())
    return outs


def match_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


@torch.no_grad()
def speed(model, ids):
    p = ids[:, :C.SPEED_PROMPT_TOKENS].cuda()
    kw = dict(do_sample=False, top_p=None, top_k=None, temperature=None)
    time_generate(model, p[:, :32], max_new_tokens=8, **kw)                     # warm-up
    r = time_generate(model, p, torch.ones_like(p), max_new_tokens=C.SPEED_NEW_TOKENS,
                      min_new_tokens=C.SPEED_NEW_TOKENS, **kw)
    r.pop("output_ids")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--eval-tokens", type=int, default=C.EVAL_TOKENS)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("This lab measures GPU VRAM and bitsandbytes kernels: it needs a CUDA GPU. On CPU/Apple use the "
                 "llama.cpp half (gguf_quant_eval.py --ngl 0) instead.")
    import transformers as tf
    tok = tf.AutoTokenizer.from_pretrained(args.model, revision=C.MODEL_REVISION)
    ids = ql.eval_ids(tok, args.eval_tokens)
    base = tf.AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda",
                                                   revision=C.MODEL_REVISION).eval()
    base_out = greedy_outputs(base, tok)
    print(f"model={args.model}@{C.MODEL_REVISION[:8]}  eval tokens={ids.shape[1]}  baseline=bf16 (kept on GPU)")
    print(f"{'variant':12s} {'weights GiB':>11s} {'footprint':>9s} {'ppl':>8s} {'KL':>8s} {'top1':>6s} {'TTFT ms':>8s}"
          f" {'dec tok/s':>9s} {'greedy match':>12s}")
    for v in args.variants:
        gc.collect(); torch.cuda.empty_cache()
        try:
            with cuda_memory() as mem:
                t0 = time.time()
                model, desc = load(v, args.model)
                load_s = time.time() - t0
        except Exception as e:  # missing package / unsupported on this platform: record and continue
            print(f"{v:12s} SKIPPED: {type(e).__name__}: {str(e).splitlines()[0][:150]}")
            continue
        model.eval()
        weights_gib = mem["end_gb"] - mem["start_gb"]
        cmp = ql.compare_to_baseline(model, base, ids, C.WINDOW, C.STRIDE)
        with cuda_memory() as gmem:
            sp = speed(model, ids)
        outs = greedy_outputs(model, tok)
        matches = [match_len(a, b) for a, b in zip(outs, base_out)]
        res = {"variant": v, "description": desc, "weights_gib": weights_gib,
               "footprint_gib": model.get_memory_footprint() / 2**30, "peak_generate_gib": gmem.get("peak_gb"),
               "device_used_gib": gmem.get("device_used_gb"), "load_s": load_s, **cmp, **sp,
               "greedy_match_tokens": matches, "outputs": [tok.decode(o, skip_special_tokens=True) for o in outs]}
        cfg = {"runtime": "transformers", "runtime_version": tf.__version__, "variant": v, "model": args.model,
               "revision": C.MODEL_REVISION, "eval": f"wikitext-2-raw-v1 test, first {ids.shape[1]} tokens, "
               f"window {C.WINDOW} stride {C.STRIDE}", "batch": 1, "kv_dtype": "bf16",
               "speed": f"prompt {C.SPEED_PROMPT_TOKENS} tok, {C.SPEED_NEW_TOKENS} new tok, greedy",
               "gen": f"greedy, {C.GEN_NEW_TOKENS} new tokens, {len(C.PROMPTS)} chat prompts"}
        save_result(C.RESULT_NAME, res, cfg)
        print(f"{v:12s} {weights_gib:11.3f} {res['footprint_gib']:9.3f} {cmp['ppl']:8.3f} {cmp['kl_div']:8.4f}"
              f" {cmp['top1_agree']:6.3f} {1e3 * sp['ttft_s']:8.1f} {sp['decode_tok_s']:9.1f}"
              f" {str(matches):>12s}")
        if v != "bf16":
            print(f"{'':12s} out[2]: {res['outputs'][2][:60]!r}")
        del model
    print(f"baseline (bf16) answers: {[tok.decode(o, skip_special_tokens=True)[:50] for o in base_out]}")


if __name__ == "__main__":
    main()

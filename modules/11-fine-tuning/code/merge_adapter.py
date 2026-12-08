"""Merge a trained LoRA/QLoRA adapter into its base and check what the merge changed (Lesson 11.4).

For a LoRA adapter (trained on a bf16 base):
  A  adapter on bf16 base (unmerged)           -- the training-time model, used as the reference
  B  merge_and_unload() into bf16               -- W' = W + (alpha/r) B A, saved as safetensors, reloaded
For a QLoRA adapter (trained on an NF4 base) we compare three ways to get a deployable model:
  A  adapter on NF4 base (unmerged)             -- the training-time model, the reference
  B  merge into the ORIGINAL bf16 weights       -- what most tutorials do (base mismatch: trained against NF4!)
  C  dequantize NF4 -> bf16, then merge         -- base matches training exactly (up to bf16 rounding)
  D  peft merge into the 4-bit layer            -- dequantize + add + RE-quantize: a fresh rounding error

Each variant is scored on the held-out test set (strict exact match) and compared with the reference by teacher-forced
next-token KL divergence and top-1 agreement on the answer tokens.

Run:  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/merge_adapter.py --method qlora
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from llmlab import DEFAULT_MODEL
from llmlab.measure import save_result
from llmlab.paths import lab_home
from sft import encode, generate_answers, load_rows, score


def load_base(model_id, nf4: bool):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kw = {"dtype": torch.bfloat16, "device_map": {"": 0}, "use_kernels": False}
    if nf4:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(model_id, **kw)


@torch.no_grad()
def answer_logprobs(model, batch) -> torch.Tensor:
    """log-probs over the vocab at every answer position, concatenated over the test set: (N_answer_tokens, V)."""
    outs = []
    for ex in batch:
        ids = torch.tensor([ex["input_ids"]], device="cuda")
        lab = torch.tensor(ex["labels"], device="cuda")
        logits = model(input_ids=ids).logits[0, :-1].float()
        keep = lab[1:] != -100  # position t predicts token t+1
        outs.append(F.log_softmax(logits[keep], -1).cpu())
    return torch.cat(outs)


def compare(name, model, tok, rows, enc, ref_lp, results):
    lp = answer_logprobs(model, enc)
    kl = None if ref_lp is None else F.kl_div(lp, ref_lp, log_target=True, reduction="batchmean").item()
    agree = None if ref_lp is None else (lp.argmax(-1) == ref_lp.argmax(-1)).float().mean().item()
    s = score(generate_answers(model, tok, rows), rows)
    results[name] = {"strict_em": s["strict_em"], "kl_vs_ref": kl, "top1_agree": agree}
    print(f"{name:<44} strict_em={s['strict_em']:.3f}  KL(ref||variant)="
          f"{'—' if kl is None else f'{kl:.2e}'}  top1-agree={'—' if agree is None else f'{agree:.4f}'}")
    return lp


def free():
    gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--method", choices=["lora", "qlora"], default="lora")
    ap.add_argument("--adapter", default=None, help="default ~/llm-lab/finetune/<method>")
    ap.add_argument("--out", default=None, help="merged model dir, default ~/llm-lab/finetune/<method>-merged")
    ap.add_argument("--eval-n", type=int, default=80)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU (bitsandbytes NF4)")
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter = Path(args.adapter or lab_home() / "finetune" / args.method)
    if not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"no adapter in {adapter} -- run sft.py --method {args.method} first")
    out = Path(args.out or lab_home() / "finetune" / f"{args.method}-merged")
    tok = AutoTokenizer.from_pretrained(adapter)
    rows = load_rows("test")[: args.eval_n]
    enc = [encode(tok, r["messages"], 256) for r in rows]
    res: dict = {}
    nf4 = args.method == "qlora"

    # A: the model exactly as trained
    m = PeftModel.from_pretrained(load_base(args.model, nf4), adapter)
    ref = compare(f"A adapter on {'NF4' if nf4 else 'bf16'} base (reference)", m, tok, rows, enc, None, res)
    if nf4:
        # D: let peft merge into the 4-bit layer (dequantize, add, re-quantize)
        md = m.merge_and_unload()
        compare("D peft merge into NF4 (re-quantized)", md, tok, rows, enc, ref, res)
        del md
    del m; free()

    # B: merge into the original bf16 weights; this is the model we save and deploy
    t0 = time.perf_counter()
    mb = PeftModel.from_pretrained(load_base(args.model, False), adapter).merge_and_unload()
    merge_s = time.perf_counter() - t0
    compare("B merge into original bf16 weights", mb, tok, rows, enc, ref, res)
    mb.save_pretrained(out); tok.save_pretrained(out)
    size = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 2**30
    print(f"saved merged model -> {out} ({size:.3f} GiB safetensors), load+merge took {merge_s:.1f}s")
    del mb; free()

    if nf4:
        # C: dequantize the NF4 base to bf16 first, so the merged weights equal what the adapter was trained against
        base = load_base(args.model, True).dequantize()
        mc = PeftModel.from_pretrained(base, adapter).merge_and_unload()
        compare("C dequantize(NF4)->bf16, then merge", mc, tok, rows, enc, ref, res)
        mc.save_pretrained(str(out) + "-dequant"); tok.save_pretrained(str(out) + "-dequant")
        print(f"saved dequantize-then-merge model -> {out}-dequant")
        del base, mc; free()

    # Reload the saved merged model as a plain Transformers model (no peft needed at inference)
    reloaded = AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16, device_map={"": 0}, use_kernels=False)
    compare("B' reloaded merged safetensors (no peft)", reloaded, tok, rows, enc, ref, res)
    save_result("finetune_merge", res, {"model": args.model, "method": args.method, "adapter": str(adapter),
                                        "eval_n": len(rows), "metric": "KL over answer tokens, teacher forced"})


if __name__ == "__main__":
    main()

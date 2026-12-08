"""Supervised fine-tuning lab (Lesson 11.4): LoRA, QLoRA or full fine-tuning with a plain PyTorch loop.

  --method lora   bf16 frozen base + fp32 LoRA adapters (peft)
  --method qlora  NF4 frozen base (bitsandbytes, double quant, bf16 compute) + fp32 LoRA adapters
  --method full   every parameter trainable, bf16 weights, bitsandbytes 8-bit AdamW (fits 6 GiB for 0.5B)

Pipeline: build chat-template examples with prompt tokens masked out of the loss (-100) -> evaluate the base model
on the held-out test set -> train -> evaluate again -> save the adapter (or full model) -> log with save_result.

Run (from the course root, through the GPU lock):
  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/11-fine-tuning/code/sft.py --method lora
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import torch

from llmlab import DEFAULT_MODEL
from llmlab.measure import save_result
from llmlab.paths import lab_home

DATA = Path(__file__).parent / "data"


def load_rows(split: str) -> list[dict]:
    path = DATA / f"triage_{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found -- run make_dataset.py first")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def encode(tok, messages: list[dict], max_len: int) -> dict:
    """Tokenise one conversation; labels = -100 on every prompt token so only the answer is learned."""
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(messages, tokenize=False)
    if not full.startswith(prompt):  # catches templates that rewrite earlier turns (e.g. strip reasoning)
        raise ValueError("chat template output does not start with the generation prompt; mask by search instead")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"][:max_len]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "labels": labels[:len(f_ids)]}


def collate(batch: list[dict], pad_id: int) -> dict:
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    labels = torch.full((len(batch), n), -100)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):  # right padding for training
        L = len(b["input_ids"])
        ids[i, :L], labels[i, :L], mask[i, :L] = torch.tensor(b["input_ids"]), torch.tensor(b["labels"]), 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*?\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def score(preds: list[str], rows: list[dict]) -> dict:
    """strict = output is exactly the reference JSON object (after json.loads); fields = per-field accuracy
    after lenient extraction of the first {...}; valid = fraction parseable at all."""
    n = len(rows)
    strict = valid = 0
    field_hits = {"category": 0, "urgency": 0, "product": 0}
    for text, row in zip(preds, rows):
        ref = json.loads(row["messages"][-1]["content"])
        try:
            strict += json.loads(text.strip()) == ref
        except json.JSONDecodeError:
            pass
        got = parse_json(text)
        if got is not None:
            valid += 1
            for k in field_hits:
                field_hits[k] += str(got.get(k, "")).strip().lower() == ref[k].lower()
    return {"strict_em": strict / n, "json_valid": valid / n, **{f"acc_{k}": v / n for k, v in field_hits.items()}}


@torch.no_grad()
def generate_answers(model, tok, rows: list[dict], batch_size: int = 16, max_new_tokens: int = 40) -> list[str]:
    tok.padding_side = "left"  # left padding so every row's last token is a real prompt token
    model.eval()
    outs = []
    for i in range(0, len(rows), batch_size):
        prompts = [tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True)
                   for r in rows[i:i + batch_size]]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    tok.padding_side = "right"
    return outs


def build_model(args, dtype):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    # use_kernels=False: transformers 5.x swaps in Hub kernels (e.g. Liger) when model.train() is called and the
    # `kernels` package is installed; those need Triton, which has no official Windows build.
    kw = {"dtype": dtype, "device_map": {"": 0}, "revision": args.revision, "use_kernels": False}
    if args.method == "qlora":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    model.config.use_cache = False  # the KV cache is useless during training and costs memory
    if args.method == "full":
        if args.grad_ckpt:
            model.gradient_checkpointing_enable()
        return model
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if args.method == "qlora":
        # casts norms to fp32, enables input grads (needed for checkpointing with a frozen embedding)
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.grad_ckpt)
    elif args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    cfg = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    return get_peft_model(model, cfg)


def make_optimizer(args, params):
    if args.optim == "adamw":
        return torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    try:
        import bitsandbytes as bnb
    except ImportError:
        raise SystemExit("--optim adamw8bit/paged_adamw8bit needs bitsandbytes: pip install bitsandbytes")
    cls = bnb.optim.AdamW8bit if args.optim == "adamw8bit" else bnb.optim.PagedAdamW8bit
    return cls(params, lr=args.lr, weight_decay=0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--method", choices=["lora", "qlora", "full"], default="lora")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None, help="default 2e-4 for LoRA/QLoRA, 1e-5 for full")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--optim", choices=["adamw", "adamw8bit", "paged_adamw8bit"], default=None,
                    help="default: adamw for lora/qlora, adamw8bit for full")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (less memory, ~30%% slower)")
    ap.add_argument("--eval-n", type=int, default=80)
    ap.add_argument("--skip-base-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default ~/llm-lab/finetune/<method>")
    args = ap.parse_args()
    args.lr = args.lr or (1e-5 if args.method == "full" else 2e-4)
    args.optim = args.optim or ("adamw8bit" if args.method == "full" else "adamw")
    if not torch.cuda.is_available():
        raise SystemExit("This lab needs a CUDA GPU (bitsandbytes NF4 and bf16 training). CPU users: read the "
                         "lesson's recorded output, or run lora_from_scratch.py which is CPU-only.")
    from transformers import AutoTokenizer
    import transformers
    import peft

    random.seed(args.seed); torch.manual_seed(args.seed)
    dtype = torch.bfloat16
    out_dir = Path(args.out or lab_home() / "finetune" / args.method)
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    train_rows, test_rows = load_rows("train"), load_rows("test")[: args.eval_n]
    train = [encode(tok, r["messages"], args.max_len) for r in train_rows]
    n_sup = sum(sum(l != -100 for l in ex["labels"]) for ex in train)
    n_tok = sum(len(ex["input_ids"]) for ex in train)
    print(f"train examples={len(train)} tokens={n_tok} supervised(answer) tokens={n_sup} "
          f"({100 * n_sup / n_tok:.0f}%)")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model = build_model(args, dtype)
    load_s = time.perf_counter() - t0
    load_gb = torch.cuda.memory_allocated() / 2**30
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"loaded in {load_s:.1f}s, weights on GPU={load_gb:.3f} GiB, trainable={trainable:,} / {total:,} "
          f"({100 * trainable / total:.2f}%)  [4-bit params count as packed elements]")

    before = None
    if not args.skip_base_eval:
        preds = generate_answers(model, tok, test_rows)
        before = score(preds, test_rows)
        print("BEFORE:", json.dumps({k: round(v, 3) for k, v in before.items()}))
        print("  sample:", repr(preds[0][:120]))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = make_optimizer(args, params)
    steps = math.ceil(len(train) / args.batch * args.epochs)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm))))
    model.train()
    torch.cuda.empty_cache()  # drop cached blocks left by evaluation so 'peak reserved' reflects training only
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); t_train = time.perf_counter()
    step, seen_tok, losses = 0, 0, []
    rng = random.Random(args.seed)
    while step < steps:
        order = list(range(len(train))); rng.shuffle(order)
        for i in range(0, len(order), args.batch):
            if step >= steps:
                break
            b = collate([train[j] for j in order[i:i + args.batch]], tok.pad_token_id)
            b = {k: v.cuda() for k, v in b.items()}
            with torch.autocast("cuda", dtype=dtype):
                loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            seen_tok += int(b["attention_mask"].sum()); losses.append(loss.item()); step += 1
            if step == 1 or step % 10 == 0 or step == steps:
                print(f"step {step:>3}/{steps} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e}")
    torch.cuda.synchronize(); train_s = time.perf_counter() - t_train
    peak_gb = torch.cuda.max_memory_allocated() / 2**30
    reserved_gb = torch.cuda.max_memory_reserved() / 2**30
    print(f"train time {train_s:.1f}s, {seen_tok / train_s:,.0f} tok/s, peak allocated {peak_gb:.2f} GiB, "
          f"peak reserved {reserved_gb:.2f} GiB")

    model.config.use_cache = True
    preds = generate_answers(model, tok, test_rows)
    after = score(preds, test_rows)
    print("AFTER: ", json.dumps({k: round(v, 3) for k, v in after.items()}))
    print("  sample:", repr(preds[0][:120]))

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    size_mb = sum(f.stat().st_size for f in out_dir.glob("*.safetensors")) / 2**20
    print(f"saved -> {out_dir} ({size_mb:.1f} MiB of safetensors)")

    config = {"model": args.model, "revision": args.revision, "method": args.method, "precision": "bf16 autocast",
              "base_quant": "nf4+double-quant" if args.method == "qlora" else "bf16", "r": args.r, "alpha": args.alpha,
              "targets": "all-linear", "lr": args.lr, "epochs": args.epochs, "batch": args.batch, "optim": args.optim,
              "grad_ckpt": args.grad_ckpt, "max_len": args.max_len, "seed": args.seed, "dataset": "triage (synthetic)",
              "framework": f"transformers {transformers.__version__}, peft {peft.__version__}, torch {torch.__version__}"}
    save_result("finetune_lab", {"trainable_params": trainable, "load_s": load_s, "weights_gib": load_gb,
                                 "train_s": train_s, "train_tok_s": seen_tok / train_s, "peak_alloc_gib": peak_gb,
                                 "peak_reserved_gib": reserved_gb, "final_loss": sum(losses[-5:]) / 5,
                                 "before": before, "after": after, "artifact_mib": size_mb}, config)


if __name__ == "__main__":
    main()

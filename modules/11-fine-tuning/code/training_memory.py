"""Training-VRAM estimator: full fine-tuning vs LoRA vs QLoRA (Lessons 11.1 and 11.3).

Memory = weights + gradients + optimizer states + activations + logits + runtime overhead.

Exact terms (given the inputs): weights, gradients, optimizer states.
HEURISTIC terms (calibrate against a measurement, as Lesson 11.4 does):
  activations  ~ 34 * s * b * h bytes per layer without checkpointing (Korthikanti et al. 2022, 16-bit activations,
                 FlashAttention/SDPA so no s^2 score matrix is stored); scaled by intermediate/(4*hidden)-ish for
                 SwiGLU models. With gradient checkpointing only each layer's input (2*s*b*h bytes) is kept, plus
                 one layer's activations during recomputation.
  logits       ~ 8 bytes per (token x vocab): bf16 logits + an fp32 copy for the loss + its gradient
                 (Transformers upcasts logits to fp32 inside the loss). Large for 150k-token vocabularies!
  overhead     CUDA context + cuBLAS workspaces, ~0.5 GiB.

Run:  python modules/11-fine-tuning/code/training_memory.py [--seq 512 --batch 4]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llmlab.vram import EXAMPLES, GiB, ModelSpec, weight_bytes  # noqa: E402
from lora_from_scratch import ALL_LINEAR, lora_param_formula  # noqa: E402

# bytes per *trainable* parameter for (weights, grads, optimizer states)
RECIPES = {
    # classic mixed precision (ZeRO paper accounting): bf16 working weights + fp32 master copy, bf16 grads,
    # AdamW m and v in fp32  ->  2 + 4 + 2 + 4 + 4 = 16 bytes per parameter
    "full-amp-adamw": (2 + 4, 2, 8),
    # pure bf16 weights and grads, AdamW states in bf16 (fits more, but updates smaller than bf16 resolution vanish)
    "full-bf16-adamw": (2, 2, 4),
    # pure bf16 + bitsandbytes 8-bit AdamW (m and v stored as int8 with block-wise scales ~2 bytes/param)
    "full-bf16-adamw8bit": (2, 2, 2),
}


def spec_cfg(spec: ModelSpec) -> dict:
    return {"hidden_size": spec.hidden, "intermediate_size": spec.intermediate, "num_hidden_layers": spec.layers,
            "num_attention_heads": spec.heads, "num_key_value_heads": spec.kv_heads, "head_dim": spec.head_dim}


def activation_bytes(spec: ModelSpec, seq: int, batch: int, grad_ckpt: bool) -> float:
    s_b_h = seq * batch * spec.hidden
    mlp_scale = (spec.intermediate * 1.5) / (4 * spec.hidden)  # SwiGLU has 3 matrices of width I vs 2 of width 4h
    per_layer = s_b_h * (16 + 18 * mlp_scale)                  # 34 sbh split into attention-ish (16) and MLP (18)
    if grad_ckpt:
        return spec.layers * 2 * s_b_h + per_layer
    return spec.layers * per_layer


def training_memory(spec: ModelSpec, method: str, seq: int = 512, batch: int = 4, grad_ckpt: bool = True,
                    r: int = 16, targets=ALL_LINEAR, overhead_gib: float = 0.5) -> dict:
    """method: one of RECIPES, or 'lora' (bf16 base) or 'qlora' (NF4 base, double-quantized)."""
    P = spec.params
    if method in RECIPES:
        w, g, o = (b * P for b in RECIPES[method])
        trainable = P
    elif method in ("lora", "qlora"):
        trainable = lora_param_formula(spec_cfg(spec), r, targets)
        base = weight_bytes(spec, "bf16" if method == "lora" else "nf4")
        # adapters kept in fp32 (peft default for trainable params under AMP): 4 B weights, 4 B grads, 8 B AdamW
        w, g, o = base + 4 * trainable, 4 * trainable, 8 * trainable
    else:
        raise ValueError(f"unknown method {method!r}")
    act = activation_bytes(spec, seq, batch, grad_ckpt)
    logits = 8 * seq * batch * spec.vocab
    total = w + g + o + act + logits + overhead_gib * GiB
    return {"method": method, "trainable_params": trainable, "weights_gib": w / GiB, "grads_gib": g / GiB,
            "optimizer_gib": o / GiB, "activations_gib": act / GiB, "logits_gib": logits / GiB,
            "overhead_gib": overhead_gib, "total_gib": total / GiB}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--models", nargs="+", default=["Qwen2.5-0.5B", "Qwen2.5-7B", "Llama-3.1-70B"])
    args = ap.parse_args()
    print(f"seq={args.seq} batch={args.batch} LoRA r={args.r} all-linear  grad_ckpt={not args.no_grad_ckpt}"
          f"  (GiB; activations/logits/overhead are heuristics)")
    cols = ["weights_gib", "grads_gib", "optimizer_gib", "activations_gib", "logits_gib", "total_gib"]
    for name in args.models:
        spec = EXAMPLES[name]
        print(f"\n{name}  ({spec.params / 1e9:.2f} B params)")
        print(f"{'method':<22}{'trainable':>14}" + "".join(f"{c.replace('_gib', ''):>12}" for c in cols))
        for m in [*RECIPES, "lora", "qlora"]:
            e = training_memory(spec, m, args.seq, args.batch, not args.no_grad_ckpt, args.r)
            print(f"{m:<22}{e['trainable_params']:>14,.0f}" + "".join(f"{e[c]:>12.2f}" for c in cols))


if __name__ == "__main__":
    main()

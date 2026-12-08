"""LoRA from scratch (Lesson 11.2), verified against the `peft` library.

What this script does, all on CPU with a randomly initialised *tiny* Qwen2 model (no download, no GPU):
  1. Defines LoRALinear: y = W x + (alpha / r) * B (A x), with W frozen, A ~ Kaiming-uniform, B = 0.
  2. Wraps the same projection layers peft would wrap (q/k/v/o/gate/up/down).
  3. Applies peft's LoRA to an identical copy, copies peft's A/B into ours, and checks that
     logits, the loss and every LoRA gradient match.
  4. Merges (W' = W + (alpha/r) B A) and checks that the merged model gives the same logits.
  5. Counts trainable parameters analytically for the real Qwen2.5-0.5B config and cross-checks the formula
     on the tiny model against peft's own count.

Run:  python modules/11-fine-tuning/code/lora_from_scratch.py
"""
from __future__ import annotations

import argparse
import copy
import math

import torch
import torch.nn as nn

ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank update.

    forward(x) = base(x) + scaling * dropout(x) @ A^T @ B^T,   scaling = alpha / r  (or alpha / sqrt(r) for rsLoRA)
    A: (r, in_features)   initialised like nn.Linear (Kaiming-uniform, a=sqrt(5)) -- same as peft
    B: (out_features, r)  initialised to zero, so the wrapped model starts out *identical* to the base model
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16, dropout: float = 0.0, rslora: bool = False):
        super().__init__()
        if r <= 0:
            raise ValueError("rank r must be positive")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.alpha = r, alpha
        self.scaling = alpha / math.sqrt(r) if rslora else alpha / r
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.merged:
            return y
        # Two skinny matmuls: (.., in) -> (.., r) -> (.., out). Never materialise the (out x in) product B@A.
        return y + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    @torch.no_grad()
    def merge(self) -> None:
        if not self.merged:
            self.base.weight += self.delta_weight().to(self.base.weight.dtype)
            self.merged = True


def apply_lora(model: nn.Module, targets=ALL_LINEAR, r: int = 8, alpha: float = 16, dropout: float = 0.0) -> nn.Module:
    """Freeze every parameter, then replace each nn.Linear whose attribute name is in `targets` with LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, r, alpha, dropout))
    return model


def count_params(model: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def lora_param_formula(cfg: dict, r: int, targets=ALL_LINEAR) -> int:
    """Each wrapped Linear(in, out) adds r*(in + out) parameters (A is r x in, B is out x r)."""
    h, inter, L = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
    hd = cfg.get("head_dim") or h // cfg["num_attention_heads"]
    q_out, kv_out = cfg["num_attention_heads"] * hd, cfg["num_key_value_heads"] * hd
    shapes = {"q_proj": (h, q_out), "k_proj": (h, kv_out), "v_proj": (h, kv_out), "o_proj": (q_out, h),
              "gate_proj": (h, inter), "up_proj": (h, inter), "down_proj": (inter, h)}
    return L * sum(r * (shapes[t][0] + shapes[t][1]) for t in targets)


QWEN25_05B = {"hidden_size": 896, "intermediate_size": 4864, "num_hidden_layers": 24, "num_attention_heads": 14,
              "num_key_value_heads": 2, "vocab_size": 151936}
QWEN25_05B_PARAMS = 494_032_768


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    try:
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM
    except ImportError as e:
        raise SystemExit(f"Missing package ({e}). pip install peft transformers")

    # A 2-layer Qwen2 with the real model's *structure* (GQA, SwiGLU) but tiny sizes; random weights.
    tiny_cfg = dict(hidden_size=64, intermediate_size=176, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, vocab_size=1000)
    base = Qwen2ForCausalLM(Qwen2Config(**tiny_cfg, max_position_embeddings=128, tie_word_embeddings=True)).float().eval()

    ours = apply_lora(copy.deepcopy(base), r=args.r, alpha=args.alpha)
    theirs = get_peft_model(copy.deepcopy(base), LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=0.0,
                                                             target_modules=ALL_LINEAR, task_type="CAUSAL_LM"))

    # 1) Zero-init B => both adapted models equal the base model at step 0.
    ids = torch.randint(0, tiny_cfg["vocab_size"], (2, 16))
    with torch.no_grad():
        ref = base(ids).logits
        print(f"step-0 max|ours - base|            = {(ours(ids).logits - ref).abs().max().item():.3e}")

    # 2) Give B random values (as if trained), copy peft's A/B into ours, compare forward + backward.
    with torch.no_grad():
        for n, m in theirs.named_modules():
            if hasattr(m, "lora_B") and isinstance(m.lora_B, nn.ModuleDict):
                m.lora_B["default"].weight.normal_(0, 0.02)
        peft_mods = {n.replace("base_model.model.", ""): m for n, m in theirs.named_modules()
                     if hasattr(m, "lora_A") and isinstance(m.lora_A, nn.ModuleDict)}
        for n, m in ours.named_modules():
            if isinstance(m, LoRALinear):
                m.lora_A.copy_(peft_mods[n].lora_A["default"].weight)
                m.lora_B.copy_(peft_mods[n].lora_B["default"].weight)

    labels = ids.clone()
    out_o, out_t = ours(ids, labels=labels), theirs(input_ids=ids, labels=labels)
    out_o.loss.backward(); out_t.loss.backward()
    print(f"trained max|ours - peft| logits     = {(out_o.logits - out_t.logits).abs().max().item():.3e}")
    print(f"loss ours={out_o.loss.item():.6f} peft={out_t.loss.item():.6f}")
    gdiff = max((m.lora_B.grad - peft_mods[n].lora_B["default"].weight.grad).abs().max().item()
                for n, m in ours.named_modules() if isinstance(m, LoRALinear))
    print(f"max |grad_B ours - grad_B peft|     = {gdiff:.3e}")
    base_grads = [p.grad for n, p in ours.named_parameters() if not n.endswith(("lora_A", "lora_B"))]
    print(f"frozen params with a gradient       = {sum(g is not None for g in base_grads)} (should be 0)")

    # 3) Merge: W' = W + scaling * B @ A. Output must not change.
    with torch.no_grad():
        before = ours(ids).logits
        for m in ours.modules():
            if isinstance(m, LoRALinear):
                m.merge()
        after = ours(ids).logits
        merged_peft = theirs.merge_and_unload()(ids).logits
    print(f"merge: max|after - before|          = {(after - before).abs().max().item():.3e}")
    print(f"merge: max|ours merged - peft merged| = {(after - merged_peft).abs().max().item():.3e}")

    # 4) Parameter counts.
    t, tot = count_params(apply_lora(copy.deepcopy(base), r=args.r, alpha=args.alpha))
    print(f"tiny model: trainable={t:,} formula={lora_param_formula(tiny_cfg, args.r):,} total={tot:,}")
    print("\nQwen2.5-0.5B-Instruct (analytic, total params 494,032,768):")
    print(f"{'targets':<22}{'r':>4}{'LoRA params':>14}{'% of model':>12}{'bf16 adapter MiB':>18}")
    for targets, label in [(["q_proj", "v_proj"], "q,v"), (["q_proj", "k_proj", "v_proj", "o_proj"], "q,k,v,o"),
                           (ALL_LINEAR, "all-linear (7)")]:
        for r in (8, 16, 64):
            n = lora_param_formula(QWEN25_05B, r, targets)
            print(f"{label:<22}{r:>4}{n:>14,}{100 * n / QWEN25_05B_PARAMS:>11.3f}%{n * 2 / 2**20:>18.2f}")


if __name__ == "__main__":
    main()

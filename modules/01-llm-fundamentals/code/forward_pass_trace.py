"""Trace one forward pass of a real LLM: every tensor shape from token ids to logits, plus where the
parameters live.  Lesson 1.3.

Run (through the lab lock, because it loads a model):
  python tools/gpu_lock_run.py python modules/01-llm-fundamentals/code/forward_pass_trace.py
"""
import argparse
from collections import defaultdict

import torch

import llmlab
from common import load_model, pick_device


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=llmlab.DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--prompt", default="The capital of France is")
    args = ap.parse_args()
    device = pick_device(args.device)
    tok, model = load_model(args.model, device)
    cfg = model.config

    # ---- 1. Parameters: count them by role --------------------------------------------------------
    groups = defaultdict(int)
    for name, p in model.named_parameters():  # tied lm_head is the same tensor as embed_tokens, listed once
        if "embed_tokens" in name:
            groups["token embedding (tied with lm_head)"] += p.numel()
        elif "self_attn" in name:
            groups["attention (q,k,v,o + biases)"] += p.numel()
        elif "mlp" in name:
            groups["MLP / feed-forward"] += p.numel()
        elif "norm" in name:
            groups["RMSNorm scales"] += p.numel()
        else:
            groups[name] += p.numel()
    total = sum(groups.values())
    print(f"model {args.model} on {device}, dtype {next(model.parameters()).dtype}")
    print(f"total parameters: {total:,}  -> {total * 2 / 2**30:.3f} GiB in bf16, {total * 4 / 2**30:.3f} GiB in fp32")
    for k, v in groups.items():
        print(f"  {k:40s} {v:>12,}  ({100 * v / total:5.1f}%)")
    print(f"lm_head shares storage with embed_tokens: "
          f"{model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()}")

    # ---- 2. Shapes through the network (forward hooks print each module's output shape) ------------
    ids = tok(args.prompt, return_tensors="pt").input_ids.to(device)
    print(f"\nprompt {args.prompt!r} -> ids {ids.tolist()[0]} -> pieces {tok.convert_ids_to_tokens(ids[0])}")
    log = []

    def hook(name):
        def fn(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            log.append((name, tuple(t.shape), t.float().pow(2).mean().sqrt().item()))
        return fn

    m = model.model
    handles = [m.embed_tokens.register_forward_hook(hook("embed_tokens"))]
    for i in (0, 1, cfg.num_hidden_layers - 1):
        layer = m.layers[i]
        handles += [layer.self_attn.q_proj.register_forward_hook(hook(f"layers.{i}.self_attn.q_proj")),
                    layer.self_attn.k_proj.register_forward_hook(hook(f"layers.{i}.self_attn.k_proj")),
                    layer.self_attn.register_forward_hook(hook(f"layers.{i}.self_attn (output)")),
                    layer.mlp.up_proj.register_forward_hook(hook(f"layers.{i}.mlp.up_proj")),
                    layer.mlp.register_forward_hook(hook(f"layers.{i}.mlp (output)")),
                    layer.register_forward_hook(hook(f"layers.{i} (block output)"))]
    handles += [m.norm.register_forward_hook(hook("norm (final)")), model.lm_head.register_forward_hook(hook("lm_head"))]
    with torch.no_grad():
        out = model(ids)
    for h in handles:
        h.remove()
    print(f"\n{'module':34s} {'output shape':>22s}   RMS of values")
    for name, shape, rms in log:
        print(f"{name:34s} {str(shape):>22s}   {rms:10.3f}")

    # ---- 3. The last position's logits are the prediction -----------------------------------------
    logits = out.logits[0, -1].float()
    probs = torch.softmax(logits, -1)
    top = torch.topk(probs, 5)
    print(f"\nlogits shape {tuple(out.logits.shape)} = [batch, seq_len, vocab_size={cfg.vocab_size}]")
    print("top-5 next tokens after the LAST position:")
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        print(f"  id {i:6d} {tok.decode([i])!r:14} logit {logits[i]:7.2f}  prob {p:.4f}")
    print("prediction at EVERY position (what the model thinks follows each prefix):")
    for pos in range(ids.shape[1]):
        nxt = int(out.logits[0, pos].argmax())
        print(f"  after {tok.decode(ids[0, :pos + 1])!r:30} -> {tok.decode([nxt])!r}")


if __name__ == "__main__":
    main()

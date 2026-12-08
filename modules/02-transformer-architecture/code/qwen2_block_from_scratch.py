"""Lab 2.6: re-implement a Qwen2 decoder layer in plain PyTorch from the Hugging Face weights and prove it
matches the real layer; then chain all layers into a full forward pass and match the logits.  Also prints
the parameter and FLOP count of one block.

Our code uses only torch tensor ops (no nn.Module from transformers): RMSNorm, q/k/v projections WITH bias,
RoPE, grouped-query attention with a causal mask, output projection, residual adds, SwiGLU MLP.

Run (loads the model, so use the lab lock):
  python tools/gpu_lock_run.py python modules/02-transformer-architecture/code/qwen2_block_from_scratch.py
  ... --dtype bfloat16      # see how much the tolerance has to grow in 16-bit
"""
from __future__ import annotations

import argparse
import math
import sys

import torch

import llmlab

TOL = {"float32": dict(atol=1e-4, rtol=1e-4), "bfloat16": dict(atol=5e-2, rtol=5e-2)}


def rms_norm(x, weight, eps):
    """x: [B, T, D]. Normalise each token vector by its root-mean-square, then scale per channel.
    Computed in fp32 like the reference, then cast back."""
    x32 = x.float()
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return weight * x32.to(x.dtype)


def rope_cos_sin(T, head_dim, theta, device, dtype):
    inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)  # [d/2]
    ang = torch.arange(T, device=device, dtype=torch.float32)[:, None] * inv_freq[None]                    # [T, d/2]
    ang = torch.cat([ang, ang], -1)                                                                        # [T, d]
    return ang.cos().to(dtype), ang.sin().to(dtype)


def apply_rope(x, cos, sin):
    """x: [B, h, T, d]; pairs coordinate i with i + d/2 (Hugging Face 'rotate_half' layout)."""
    half = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., half:], x[..., :half]], -1) * sin


def qwen2_layer(x, w: dict, cfg, cos, sin):
    """One decoder layer. x: [B, T, D]; w: the layer's state_dict; returns [B, T, D]."""
    B, T, D = x.shape
    H, H_kv = cfg.num_attention_heads, cfg.num_key_value_heads
    d = D // H
    G = H // H_kv

    # --- attention sub-block: x + o_proj(Attn(RMSNorm(x))) ---
    h = rms_norm(x, w["input_layernorm.weight"], cfg.rms_norm_eps)                                    # [B, T, D]
    q = h @ w["self_attn.q_proj.weight"].T + w["self_attn.q_proj.bias"]                                # [B, T, H*d]
    k = h @ w["self_attn.k_proj.weight"].T + w["self_attn.k_proj.bias"]                                # [B, T, H_kv*d]
    v = h @ w["self_attn.v_proj.weight"].T + w["self_attn.v_proj.bias"]                                # [B, T, H_kv*d]
    q = q.view(B, T, H, d).transpose(1, 2)                                                             # [B, H, T, d]
    k = k.view(B, T, H_kv, d).transpose(1, 2)                                                          # [B, H_kv, T, d]
    v = v.view(B, T, H_kv, d).transpose(1, 2)                                                          # [B, H_kv, T, d]
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)                                            # positions enter here
    k = k.repeat_interleave(G, dim=1)                                                                  # [B, H, T, d]  GQA sharing
    v = v.repeat_interleave(G, dim=1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)                                                  # [B, H, T, T]
    mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()                                  # causal
    scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)                                          # [B, H, T, T]
    attn = (probs @ v).transpose(1, 2).reshape(B, T, H * d)                                            # [B, T, D]
    x = x + attn @ w["self_attn.o_proj.weight"].T                                                      # residual 1 (o_proj has no bias)

    # --- MLP sub-block: x + down(SiLU(gate(h)) * up(h)),  h = RMSNorm(x) ---
    h = rms_norm(x, w["post_attention_layernorm.weight"], cfg.rms_norm_eps)
    gate = h @ w["mlp.gate_proj.weight"].T                                                             # [B, T, I]
    up = h @ w["mlp.up_proj.weight"].T                                                                 # [B, T, I]
    return x + (torch.nn.functional.silu(gate) * up) @ w["mlp.down_proj.weight"].T                     # residual 2


def block_costs(cfg, ctx_lens=(39, 4096, 32768)):
    D, I, H, H_kv = cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads
    d = D // H
    p = {"q_proj (W + b)": D * H * d + H * d, "k_proj (W + b)": D * H_kv * d + H_kv * d,
         "v_proj (W + b)": D * H_kv * d + H_kv * d, "o_proj": H * d * D,
         "gate_proj": D * I, "up_proj": D * I, "down_proj": I * D, "2 x RMSNorm": 2 * D}
    total = sum(p.values())
    print(f"\nparameters per block (D={D}, I={I}, H={H}, H_kv={H_kv}, d={d}):")
    for k_, v_ in p.items():
        print(f"  {k_:16s} {v_:>10,}  ({100 * v_ / total:4.1f}%)")
    print(f"  {'total':16s} {total:>10,}   x {cfg.num_hidden_layers} layers = {total * cfg.num_hidden_layers:,}")
    linear = 2 * (total - 2 * D)  # one multiply + one add per weight per token (biases/norm negligible)
    print("FLOPs per token per block (multiply-add = 2 FLOPs):")
    print(f"  linear layers: 2 x {total - 2 * D:,} = {linear / 1e6:.2f} MFLOP (independent of context)")
    for S in ctx_lens:
        att = 2 * 2 * H * d * S  # q.k scores over S keys + weighted sum of S values, all H heads
        print(f"  attention at context {S:>6}: 4*H*d*S = {att / 1e6:8.2f} MFLOP -> block total "
              f"{(linear + att) / 1e6:8.2f} MFLOP/token ({100 * att / (linear + att):4.1f}% attention)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=llmlab.DEFAULT_MODEL)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float32", choices=list(TOL))
    ap.add_argument("--layer", type=int, default=5, help="layer printed in detail")
    ap.add_argument("--prompt", default="Rotary embeddings encode position by rotating query and key vectors.")
    args = ap.parse_args()
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        sys.exit("pip install transformers")
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    cfg = model.config
    if cfg.model_type != "qwen2":
        sys.exit(f"this lab re-implements qwen2 layers; {args.model} is {cfg.model_type}")
    theta = cfg.rope_parameters["rope_theta"]
    print(f"{args.model}: {cfg.num_hidden_layers} layers, hidden {cfg.hidden_size}, {cfg.num_attention_heads} q heads, "
          f"{cfg.num_key_value_heads} kv heads, intermediate {cfg.intermediate_size}, rope_theta {theta:g}, "
          f"rms_norm_eps {cfg.rms_norm_eps}, attn impl '{cfg._attn_implementation}', {dtype} on {device}")

    # Capture the real input and output of every decoder layer with forward hooks.
    captured = {}

    def make_hook(i):
        def hook(mod, args_, kwargs, out):
            captured[i] = (args_[0] if args_ else kwargs["hidden_states"]).detach(), \
                (out[0] if isinstance(out, tuple) else out).detach()
        return hook
    handles = [layer.register_forward_hook(make_hook(i), with_kwargs=True) for i, layer in enumerate(model.model.layers)]
    ids = tok(args.prompt, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        hf_logits = model(ids).logits
    for h in handles:
        h.remove()
    T = ids.shape[1]
    cos, sin = rope_cos_sin(T, cfg.hidden_size // cfg.num_attention_heads, theta, device, dtype)
    tol = TOL[args.dtype]

    # 1. One layer in detail
    L = args.layer
    w = {k: v for k, v in model.model.layers[L].state_dict().items()}
    print(f"\nlayer {L} state_dict:")
    for k_, v_ in w.items():
        print(f"  model.layers.{L}.{k_:34s} {str(tuple(v_.shape)):14s} {v_.dtype}")
    x_in, hf_out = captured[L]
    with torch.no_grad():
        ours = qwen2_layer(x_in, w, cfg, cos, sin)
    diff = (ours - hf_out).abs()
    print(f"\nlayer {L}: input {tuple(x_in.shape)} -> output {tuple(ours.shape)}")
    print(f"  max |ours - HF| = {diff.max():.3e}, mean = {diff.mean():.3e}, max |HF| = {hf_out.abs().max():.2f}")
    ok = torch.allclose(ours, hf_out, **tol)
    print(f"  torch.allclose(atol={tol['atol']}, rtol={tol['rtol']}): {ok}")

    # 2. Every layer, fed with the real input of that layer
    worst = 0.0
    for i in range(cfg.num_hidden_layers):
        x_in, hf_out = captured[i]
        with torch.no_grad():
            o = qwen2_layer(x_in, model.model.layers[i].state_dict(), cfg, cos, sin)
        worst = max(worst, ((o - hf_out).abs() / (hf_out.abs() + 1)).max().item())
        ok &= torch.allclose(o, hf_out, **tol)
    print(f"all {cfg.num_hidden_layers} layers allclose: {ok} (worst |diff|/(|HF|+1) = {worst:.2e})")

    # 3. Whole model: embedding -> our 24 layers -> final RMSNorm -> tied lm_head
    with torch.no_grad():
        x = model.model.embed_tokens.weight[ids]                                     # [B, T, D] = table lookup
        for i in range(cfg.num_hidden_layers):
            x = qwen2_layer(x, model.model.layers[i].state_dict(), cfg, cos, sin)
        x = rms_norm(x, model.model.norm.weight, cfg.rms_norm_eps)
        logits = x @ model.model.embed_tokens.weight.T                               # tied: lm_head = embedding^T
    ld = (logits.float() - hf_logits.float()).abs().max().item()
    same_argmax = torch.equal(logits.argmax(-1), hf_logits.argmax(-1))
    print(f"full forward: max |logits ours - HF| = {ld:.3e} (logit range {hf_logits.min():.1f}..{hf_logits.max():.1f}); "
          f"argmax identical at all {T} positions: {same_argmax}")
    block_costs(cfg, (T, 4096, 32768))
    if args.dtype == "float32":
        assert ok and same_argmax, "mismatch"
        print("\nPASS: our plain-PyTorch Qwen2 layers reproduce the Hugging Face model")
    else:  # bf16 rounds after every op; a different op order (our matmuls vs HF's SDPA kernel) changes the bits
        print(f"\nbf16 run (not asserted): every layer allclose {ok}, argmax identical {same_argmax}. "
              "Verify implementations in fp32; judge bf16 by task metrics (Module 12), not bit equality.")


if __name__ == "__main__":
    main()

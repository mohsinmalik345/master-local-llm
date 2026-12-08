# Lesson 2.6 — Lab: rebuild a real Qwen2 block and match Hugging Face

> **Track notes:** loads Qwen2.5-0.5B. NVIDIA → GPU fp32 (~2 GiB VRAM); CPU → `--device cpu` (~2.5 GiB RAM);
> Apple → `--device mps` (fp32). **Prerequisites:** Lessons 2.1–2.5. **Effort:** 2–3 hours.

## 1. Learning objectives

1. Re-implement a full Qwen2 decoder layer — RMSNorm, q/k/v with bias, RoPE, GQA causal attention, o_proj,
   residuals, SwiGLU MLP — in plain tensor operations from the Hugging Face weights.
2. Prove equality with `torch.allclose` at a stated tolerance, layer by layer and for the full model's logits.
3. Count parameters and FLOPs per block, and explain how the attention share grows with context.
4. Explain why bf16 results differ from a re-implementation while fp32 results match.

## 2. Conceptual explanation

Matching a reference implementation numerically is the strongest test of understanding: every transpose, the
grouping order of KV heads, the RoPE layout, the norm epsilon and the residual placement must be right. We capture
each real layer's input and output with forward hooks, run our function on the same input, and compare.

## 3. Internal mechanics

[`code/qwen2_block_from_scratch.py`](code/qwen2_block_from_scratch.py):

- `rms_norm(x, w, eps)` — fp32 mean of squares, cast back, multiply by γ.
- `rope_cos_sin` / `apply_rope` — rotate-half layout, θ from `config.rope_parameters["rope_theta"]`.
- `qwen2_layer(x, w, cfg, cos, sin)` — uses the layer's `state_dict()` names directly
  (`self_attn.q_proj.weight/bias`, …, `mlp.down_proj.weight`), `repeat_interleave(G)` for GQA, a `tril` causal mask,
  fp32 softmax.
- Hooks on all 24 `model.model.layers[i]` capture (input, output); a final pass chains our 24 layers + final RMSNorm +
  tied `lm_head` (`x @ embed_tokens.weight.T`) and compares logits.

## 4. Mathematics

```
h = RMSNorm₁(x);  q = hW_qᵀ + b_q;  k = hW_kᵀ + b_k;  v = hW_vᵀ + b_v
q, k = RoPE(q), RoPE(k);  k, v = repeat(k, v, G = 7)
x = x + softmax(qkᵀ/√64 + M) v W_oᵀ
x = x + W_down(SiLU(W_gate h₂) ⊙ W_up h₂),   h₂ = RMSNorm₂(x)
```

Per block (D = 896, I = 4864, H = 14, H_kv = 2, d = 64): params = 803,712 + 2 × 114,816 + 802,816 + 3 × 4,358,144 +
1,792 = **14,912,384**; linear FLOPs/token = 2 × 14,910,592 = **29.8 MFLOP**; attention-score FLOPs/token at context
S = `4·H·d·S` (14.7 MFLOP at 4,096). **Tolerance:** fp32, `atol = rtol = 1e-4` (fp32 ops-order differences are ~1e-6
relative).

## 5. Practical implementation

```bash
python tools/gpu_lock_run.py python modules/02-transformer-architecture/code/qwen2_block_from_scratch.py
```

Output on the reference machine (fp32, CUDA; state_dict listing abridged):

```
Qwen/Qwen2.5-0.5B-Instruct: 24 layers, hidden 896, 14 q heads, 2 kv heads, intermediate 4864, rope_theta 1e+06, rms_norm_eps 1e-06, attn impl 'sdpa', torch.float32 on cuda

layer 5: input (1, 12, 896) -> output (1, 12, 896)
  max |ours - HF| = 9.537e-07, mean = 4.309e-08, max |HF| = 1485.37
  torch.allclose(atol=0.0001, rtol=0.0001): True
all 24 layers allclose: True (worst |diff|/(|HF|+1) = 3.62e-06)
full forward: max |logits ours - HF| = 4.029e-05 (logit range -14.3..20.0); argmax identical at all 12 positions: True

parameters per block (D=896, I=4864, H=14, H_kv=2, d=64):
  q_proj (W + b)      803,712  ( 5.4%)
  k_proj (W + b)      114,816  ( 0.8%)
  v_proj (W + b)      114,816  ( 0.8%)
  o_proj              802,816  ( 5.4%)
  gate_proj         4,358,144  (29.2%)
  up_proj           4,358,144  (29.2%)
  down_proj         4,358,144  (29.2%)
  2 x RMSNorm           1,792  ( 0.0%)
  total            14,912,384   x 24 layers = 357,897,216
FLOPs per token per block (multiply-add = 2 FLOPs):
  linear layers: 2 x 14,910,592 = 29.82 MFLOP (independent of context)
  attention at context     12: 4*H*d*S =     0.04 MFLOP -> block total    29.86 MFLOP/token ( 0.1% attention)
  attention at context   4096: 4*H*d*S =    14.68 MFLOP -> block total    44.50 MFLOP/token (33.0% attention)
  attention at context  32768: 4*H*d*S =   117.44 MFLOP -> block total   147.26 MFLOP/token (79.7% attention)

PASS: our plain-PyTorch Qwen2 layers reproduce the Hugging Face model
```

With `--dtype bfloat16`, layer 5 still passes a loose `atol = rtol = 0.05`, but not every layer does (worst relative
difference 0.17), the logits differ by up to 0.875 and the argmax differs at some position. The same math in a
different operation order (our matmuls vs SDPA kernels) rounds differently after every bf16 op, and the residual
stream values up to ~1,480 (note `max |HF|`) leave bf16 only ~3 significant digits. Verify implementations in fp32;
judge bf16 by task metrics (Module 12).

## 6. Performance implications

- MLP = 87.7 % of block parameters → dominates decode bytes; attention dominates FLOPs only at long context (80 % at
  32 K).
- Our eager re-implementation materialises the `[H, T, T]` score tensor — fine at 12 tokens, quadratic memory at
  long prompts (Lesson 2.2).
- 24 × 29.8 MFLOP + 272 MFLOP for `lm_head` ≈ 0.99 GFLOP/token, matching Lesson 1.3.

## 7. Experiments

1. Swap `repeat_interleave(G)` for `repeat(1, G, 1, 1)` and watch every layer fail.
2. Apply post-norm instead of pre-norm; remove the q/k/v biases; use adjacent-pair RoPE — record max |diff| for each.
3. Add a KV cache to `qwen2_layer` and verify prefill + decode = full forward.
4. Port the script to `Qwen/Qwen3-0.6B` (no q/k/v bias, adds q/k RMSNorm, explicit `head_dim`).

## 8. Common mistakes

- Comparing in bf16 and chasing non-bugs; forgetting `torch.no_grad()`.
- Using `config.rope_theta` in transformers 5 (it is in `config.rope_parameters`).
- Wrong mask when T ≠ S; forgetting the tied `lm_head`.

## 9. Best practices

- State dtype and tolerance with every equality claim; compare per layer before comparing logits.
- Keep norms and softmax in fp32 in reference code.

## 10. Knowledge checks

1. Why does layer-by-layer comparison localise bugs better than comparing final logits?
2. Compute block parameters for Llama-3.1-8B (D 4096, I 14336, H 32, H_kv 8, d 128, no biases).
3. Why do bf16 results differ while fp32 results match?

<details>
<summary>Answers</summary>

1. Errors compound through 24 layers; per-layer checks with the real inputs isolate the first wrong layer.
2. q 16.78 M + k 4.19 M + v 4.19 M + o 16.78 M + MLP 176.16 M + norms 8,192 ≈ 218.1 M per layer (× 32 ≈ 6.98 B).
3. bf16 has 8 significant bits; different op orders round differently and errors accumulate; fp32's 24 bits keep
   differences ~1e-6 relative.
</details>

## References

- Hugging Face `modeling_qwen2.py` (installed transformers 5.25.1). https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/modeling_qwen2.py
- Qwen Team (2024). *Qwen2 Technical Report.* https://arxiv.org/abs/2407.10671
- PyTorch `torch.allclose`. https://pytorch.org/docs/stable/generated/torch.allclose.html

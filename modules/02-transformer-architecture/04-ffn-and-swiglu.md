# Lesson 2.4 — FFN & SwiGLU

> **Track notes:** `activations_norms.py` is CPU-only (any track, < 5 s). The SwiGLU statistics come from
> `block_anatomy.py` (Lesson 2.1, loads the model). **Prerequisites:** Lessons 1.3, 2.1. **Effort:** 1.5 hours.

## 1. Learning objectives

1. Explain the role of the feed-forward network (FFN / MLP) in a transformer block.
2. Define ReLU, GELU, SiLU and the gated variants (GLU, SwiGLU, GeGLU); compute them by hand.
3. Count FFN parameters and FLOPs, explain the 8/3·D convention, and identify the FFN type in a real model.
4. Explain why the FFN dominates weight memory and decode bandwidth.

## 2. Conceptual explanation

Attention moves information *between* positions; the **FFN transforms each position independently** with the same
weights: expand the D-dimensional vector to a wider intermediate size I, apply a non-linearity, project back to D.
Interpretability work suggests FFNs act like key–value memories storing much of a model's factual knowledge (Geva
et al., 2021). In Qwen2.5-0.5B the FFNs hold 63.5 % of all parameters and 87.7 % of each block's (Lesson 1.3).

**Classic FFN** (GPT-2, BERT): `W₂ · act(W₁ x)`, I = 4D, act = ReLU or GELU.

**Gated FFN (GLU family)** (Shazeer, 2020): two parallel up-projections; one passes through an activation and
*gates* the other by element-wise multiplication: `W_down (act(W_gate x) ⊙ W_up x)`. With act = SiLU (Swish) this is
**SwiGLU** — used by Llama, Mistral, Qwen, DeepSeek; with GELU it is **GeGLU** (Gemma). Gating lets each hidden unit
be switched on/off by an input-dependent amount; empirically it gives better quality per parameter.

## 3. Internal mechanics

Qwen2MLP (from the installed transformers source):

```python
down_proj(act_fn(gate_proj(x)) * up_proj(x))     # gate/up: 896 -> 4864, down: 4864 -> 896, act_fn = SiLU
```

| Identify by | Classic | SwiGLU |
|---|---|---|
| config | `hidden_act: gelu`/`activation_function: gelu_new`, `intermediate_size ≈ 4·hidden` | `hidden_act: silu` + gated module (`intermediate_size ≈ 2.7–5.4·hidden`) |
| modules | `c_fc`/`c_proj` (GPT-2), `intermediate.dense`/`output.dense` (BERT), `fc1`/`fc2` | `gate_proj`, `up_proj`, `down_proj` (llama.cpp GGUF: `ffn_gate`, `ffn_up`, `ffn_down`) |
| state_dict | 2 matrices | 3 matrices: `[I, D]`, `[I, D]`, `[D, I]` |

## 4. Mathematics

```
ReLU(x) = max(0, x)          GELU(x) = x·Φ(x)          SiLU(x) = x·σ(x) = x / (1 + e^−x)
SwiGLU-FFN(x) = W_down ( SiLU(W_gate x) ⊙ (W_up x) )
```

Worked values (from the script): at x = −1: ReLU 0, GELU −0.159, SiLU −0.269; at x = 2: 2, 1.954, 1.762. SiLU's
minimum is −0.2785 at x ≈ −1.28; GELU's −0.170.

**Parameters / FLOPs per token:** classic `2·D·I` params, `4·D·I` FLOPs; SwiGLU `3·D·I` params, `6·D·I` FLOPs. To match a
classic I = 4D budget, SwiGLU uses I = 8D/3 (Shazeer 2020; Llama rounds it to a multiple of 256). Qwen2.5-0.5B uses
I = 4864 = 5.43·D, i.e. 2× the parameter-matched size: `3 × 896 × 4864 = 13,074,432` params = 26.1 MFLOP/token per layer.

**Worked example** (D = 2, I = 2): x = [1, −1], W_gate = [[1, 0], [0, 1]], W_up = [[2, 1], [1, 1]], W_down = I.
gate = [1, −1] → SiLU = [0.731, −0.269]; up = [1, 0]; product = [0.731, 0]; output = [0.731, 0].

## 5. Practical implementation

```bash
cd modules/02-transformer-architecture/code && python activations_norms.py
```

Output on the reference machine (parts 1–3):

```
1. activation values
      x   -4.00   -2.00   -1.00   -0.50    0.00    0.50    1.00    2.00    4.00
     ReLU   0.000   0.000   0.000   0.000   0.000   0.500   1.000   2.000   4.000
     GELU  -0.000  -0.046  -0.159  -0.154   0.000   0.346   0.841   1.954   4.000
GELU~tanh  -0.000  -0.045  -0.159  -0.154   0.000   0.346   0.841   1.955   4.000
     SiLU  -0.072  -0.238  -0.269  -0.189   0.000   0.311   0.731   1.762   3.928
   max |ours - torch|: relu 0.0e+00, gelu 4.8e-07, gelu tanh 1.0e-07, silu 2.4e-07
   minimum of SiLU = -0.2785 (at x ~ -1.28); GELU min = -0.1700

2. FFN designs at hidden size D = 896 (params = FLOPs/2 per token)
   classic GELU, I = 4D                  6,422,528 params     12.8 MFLOP/token
   SwiGLU, I = 8D/3 (param-matched)      6,421,632 params     12.8 MFLOP/token
   SwiGLU, Qwen2.5-0.5B I = 4864        13,074,432 params     26.1 MFLOP/token

3. SwiGLU from formula vs nn.Linear modules: max |diff| = 1.8e-07
```

From `block_anatomy.py` (Lesson 2.1) on the real model: 60–79 % of SiLU gate outputs are negative and only 1–4 % are
within 0.01 of zero — SwiGLU activations are **not sparse** the way ReLU's are, which is why ReLU-sparsity tricks
(skipping zero neurons) do not apply directly to Llama/Qwen-style models.

## 6. Performance implications

- **Memory/bandwidth:** FFN weights are ~88 % of block bytes; at batch 1, decode time ≈ bytes read, so the FFN is most
  of decode time and the biggest win from quantization (Module 5).
- **Compute:** at prefill the FFN is 3 large matmuls — efficient on tensor cores (Lesson 2.1 measured 0.74 ms for
  13.4 GFLOP at 512 tokens).
- **Activations:** the intermediate `[T, I]` tensors (two of them before the product) are the largest per-layer
  activation: 2 × 4096 × 4864 × 2 B = 76 MiB for a 4,096-token prefill.
- **Fusion:** runtimes fuse gate and up into one `[2I, D]` matmul and fuse SiLU·multiply into one kernel.

## 7. Experiments

1. Replace SwiGLU by a classic GELU MLP of equal parameters in `tiny_lm.py`'s block and compare loss at 100 s.
2. Measure the fraction of exactly-zero activations for ReLU vs SiLU on real hidden states (modify `block_anatomy.py`).
3. Fuse `gate_proj` and `up_proj` into one matrix (`torch.cat` weights) and verify identical output.

## 8. Common mistakes

- Swapping `gate_proj` and `up_proj` (SiLU must be on the gate) — runs without error, wrong outputs.
- Counting 2 matrices for a SwiGLU FFN (underestimates parameters by 1/3).
- Using `gelu` vs `gelu_new` (tanh approximation) interchangeably in exact re-implementations.

## 9. Best practices

- Read `hidden_act` and check for `gate_proj` before re-implementing an MLP.
- Budget memory for the `[T, I]` intermediates at long prefill and large batches.

## 10. Knowledge checks

1. Params and FLOPs/token of a SwiGLU FFN with D = 4096, I = 14336 (Llama-3.1-8B)?
2. Why does SwiGLU use I ≈ 8D/3 to match a classic 4D FFN?
3. Compute SiLU(1) and GELU(1) (Φ(1) = 0.8413).

<details>
<summary>Answers</summary>

1. `3 × 4096 × 14336 = 176,160,768` params; ×2 = 352 MFLOP per token per layer.
2. SwiGLU has 3 matrices vs 2: `3·D·I = 2·D·4D` → `I = 8D/3`.
3. SiLU(1) = 1/(1 + e⁻¹) = 0.731; GELU(1) = 0.841.
</details>

## References

- Shazeer (2020). *GLU Variants Improve Transformer.* https://arxiv.org/abs/2002.05202
- Hendrycks & Gimpel (2016). *Gaussian Error Linear Units (GELUs).* https://arxiv.org/abs/1606.08415
- Ramachandran, Zoph, Le (2017). *Searching for Activation Functions* (Swish). https://arxiv.org/abs/1710.05941
- Geva et al. (2021). *Transformer Feed-Forward Layers Are Key-Value Memories.* https://arxiv.org/abs/2012.14913
- Touvron et al. (2023). *LLaMA* (SwiGLU, 2/3·4D). https://arxiv.org/abs/2302.13971

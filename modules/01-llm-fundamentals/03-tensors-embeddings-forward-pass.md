# Lesson 1.3 — Tensors, embeddings, layers, forward pass

> **Track notes:** `embedding_neighbors.py` reads one tensor from the checkpoint and runs anywhere (CPU, ~1 GiB
> RAM). `forward_pass_trace.py` loads the full model: NVIDIA → GPU bf16; Apple → `--device mps`; CPU →
> `--device cpu` (fp32, ~2.5 GiB RAM). **Prerequisites:** Lessons 1.1–1.2; you should be able to read basic
> Python. No calculus is needed. **Effort:** 2–2.5 hours.

## 1. Learning objectives

After this lesson you can:

1. Explain what scalars, vectors, matrices and **tensors** are, read a tensor **shape** such as `[1, 5, 896]`, and
   compute a tensor's memory from its shape and **dtype**.
2. Describe a **neural network layer** (`y = x Wᵀ + b`), why **activation functions** are needed, and compute a
   two-layer network's **forward propagation** by hand.
3. Explain **embeddings**: how a token ID becomes a vector, why vectors can represent meaning, and how to measure
   similarity between them.
4. Locate where all 494 million **parameters** of Qwen2.5-0.5B live, and follow every tensor shape from token IDs
   to logits in a real forward pass.

## 2. Conceptual explanation

### 2.1 Tensors

| Name | Rank (number of axes) | Example shape | Example in an LLM |
|---|---|---|---|
| scalar | 0 | `[]` | the loss value |
| vector | 1 | `[896]` | one token's hidden state |
| matrix | 2 | `[4864, 896]` | the weights of one linear layer |
| tensor | any | `[1, 5, 896]` | hidden states for batch 1, 5 positions, 896 features |

A **tensor** is an n-dimensional array of numbers of a single **dtype** (data type: `float32`, `bfloat16`,
`int64`, …) stored on one **device** (CPU RAM or GPU VRAM). The **shape** lists the size of each axis. In LLM code
the axes have conventional meanings, and the letters used throughout this course are:

```
B = batch size (independent sequences processed together)
T = sequence length (token positions)
D = hidden size / model width (Qwen2.5-0.5B: 896)
V = vocabulary size (151,936 rows)        I = MLP intermediate size (4,864)
```

**Memory of a tensor** = number of elements × bytes per element. `[1, 5, 896]` in bf16 = 4,480 × 2 = 8,960 bytes.
Everything about LLM memory (Module 6) is this one multiplication, applied to weights, activations and the KV cache.

### 2.2 Layers and neural networks

A **neuron** computes a weighted sum of its inputs plus a bias, then (usually) applies a non-linear function. A
**linear layer** (`nn.Linear`, also *dense* or *fully-connected* layer) is many neurons side by side, written as a
matrix multiplication:

```
y = x Wᵀ + b        x: [..., in]   W: [out, in]   b: [out]   y: [..., out]
```

PyTorch stores `W` as `[out_features, in_features]` — which is why Qwen's `mlp.down_proj.weight` has shape
`[896, 4864]` (it maps 4864 → 896). The `...` means the same weights are applied independently to every leading
index: every batch element and every token position. **Parameters** (weights) are the entries of `W` and `b`.

A **neural network** is a composition of layers. Stacking linear layers alone is pointless: `W₂(W₁x) = (W₂W₁)x`
is again one linear layer. An **activation function** `φ` applied element-wise between them breaks the
linearity, so that the composition can approximate complicated functions:

| Activation | Formula | Used in |
|---|---|---|
| ReLU | `max(0, x)` | original transformer, CNNs |
| GELU | `x · Φ(x)` (Φ = normal CDF) | BERT, GPT-2 |
| SiLU / Swish | `x · sigmoid(x)` | inside SwiGLU: Llama, Qwen, Mistral (Lesson 2.4) |

The word **activations** has a second meaning you will meet constantly: the *intermediate tensors* produced
during a forward pass (outputs of layers). "Activation memory" (Module 6) means the memory for these tensors,
not for activation *functions*.

**Forward propagation** (forward pass) = computing the output from the input by applying the layers in order.
Inference is forward passes only. Training adds a **backward pass** that computes how the loss changes with
every parameter (gradients) and nudges the parameters accordingly.

### 2.3 Embeddings: from IDs to vectors

A token ID is a *name*, not a quantity: ID 12095 is not "bigger" than ID 5562 in any meaningful way. So the first
layer of every LLM is an **embedding table** `E` of shape `[V, D]`: one learned row of D numbers per vocabulary
entry. **Embedding a token = reading row `id` of E.** The result is the token's **vector representation**.

During training, tokens that behave similarly in text receive similar vectors, because similar vectors make
similar predictions downstream. Similarity is measured with the **cosine similarity** (the cosine of the angle
between two vectors, 1 = same direction, 0 = unrelated, −1 = opposite). You will verify below that in Qwen's
table `" dog"` is closest to `" Dog"`, `" dogs"` and `"狗"` (Chinese "dog") — the model learned cross-lingual,
case-insensitive word identity without anyone telling it.

These **input** embeddings are only the starting point. As the vector flows through the 24 transformer blocks it
becomes a *contextual* representation: the hidden state of `" bank"` ends up different in "river bank" and
"bank account". The final hidden state of the last position is what the output layer turns into the next-token
prediction.

### 2.4 The output layer and weight tying

After the last block, a final normalisation and a linear layer `lm_head` of shape `[V, D]` map each D-vector to
V scores — the **logits** (Lesson 1.4). When `tie_word_embeddings` is true in `config.json` (Qwen2.5-0.5B: yes;
Llama-3-8B: no), `lm_head` *is* the embedding matrix: score for token `j` = dot product of the final hidden state
with embedding row `j`. Tying saves `V × D` = 136 M parameters here — 27.6 % of the model.

## 3. Internal mechanics

The forward pass of a decoder-only LLM, with Qwen2.5-0.5B's shapes for a 5-token prompt:

```
input_ids          [1, 5]          int64     [785, 6722, 315, 9625, 374]  "The capital of France is"
   │ embed_tokens: E[input_ids]                E: [151936, 896]
   ▼
h                  [1, 5, 896]     bf16
   │ ┌───────────────────────── × 24 Qwen2DecoderLayer ──────────────────────────┐
   │ │ a = input_layernorm(h)                      [1, 5, 896]                     │
   │ │ q = a Wqᵀ + bq      [1, 5, 896]  (14 heads × 64)                            │
   │ │ k = a Wkᵀ + bk      [1, 5, 128]  ( 2 heads × 64)   ← grouped-query attention │
   │ │ v = a Wvᵀ + bv      [1, 5, 128]                     (Lesson 2.3)            │
   │ │ attn = softmax(q kᵀ/√64 + causal mask) v → o_proj   [1, 5, 896]             │
   │ │ h = h + attn                                     ← residual connection      │
   │ │ m = post_attention_layernorm(h)                                             │
   │ │ mlp = down( SiLU(gate(m)) * up(m) )   gate/up: [1, 5, 4864] → [1, 5, 896]   │
   │ │ h = h + mlp                                                                 │
   │ └─────────────────────────────────────────────────────────────────────────────┘
   ▼
norm(h)            [1, 5, 896]
   │ lm_head (= Eᵀ, tied)
   ▼
logits             [1, 5, 151936]   one row of V scores PER POSITION
   │ take position −1 → softmax → sample
   ▼
next token " Paris"
```

Two things are worth noting before Module 2 explains the block:

- **Every position gets logits.** Position *t*'s logits predict token *t+1*. Training uses all of them at once
  (that is why training is parallel over the sequence); generation only needs the last one. Hugging Face
  `generate()` passes `logits_to_keep=1` to skip computing the others — for an 8,192-token prompt the full
  logits tensor would be 8,192 × 151,936 × 2 bytes = **2.3 GiB**.
- **The hidden size D stays constant** from the embedding to the last block (896 here). This is what lets blocks
  be stacked and residual connections (`h = h + f(h)`) be simple additions.

## 4. Mathematics

**Linear layer.** For input `x ∈ ℝ^in`, weights `W ∈ ℝ^{out×in}`, bias `b ∈ ℝ^out`:
`y_j = Σ_i W_{j,i} x_i + b_j`. Cost: `in × out` multiplications and as many additions → **2·in·out FLOPs per
token**. Parameters: `in·out + out`.

**Worked example — a 2-layer network by hand.** Input `x = [1, 2]`.

Layer 1 (2 → 3): `W₁ = [[1, −1], [0.5, 0.5], [−1, 2]]`, `b₁ = [0, 0.5, −1]`

```
z = W₁x + b₁ = [1·1 + (−1)·2 + 0,   0.5·1 + 0.5·2 + 0.5,   −1·1 + 2·2 − 1] = [−1, 2, 2]
h = ReLU(z)  = [0, 2, 2]
```

Layer 2 (3 → 2, our "logits" for a 2-word vocabulary): `W₂ = [[1, 0.5, −1], [0, 1, 1]]`, `b₂ = [0, 0]`

```
y = W₂h = [1·0 + 0.5·2 − 1·2,   0·0 + 1·2 + 1·2] = [−1, 4]
softmax(y) = [e^−1, e^4] / (e^−1 + e^4) = [0.368, 54.598] / 54.966 = [0.0067, 0.9933]
```

Without the ReLU, `y = W₂z = [−1 + 1 − 2, 0 + 2 + 2] = [−2, 4]` — a different answer: the non-linearity
zeroed the first hidden unit and changed the result. Parameter count: `(2·3 + 3) + (3·2 + 2) = 17`.

**Embedding lookup as a matrix product.** With a one-hot row vector `o_i ∈ {0,1}^V` (1 at position `i`),
`o_i E = E_i` (row i). Mathematically an embedding layer is a linear layer applied to a one-hot input; in code it
is an indexed read costing 0 FLOPs and `D × bytes` of memory traffic per token.

**Cosine similarity:** `cos(u, v) = (u · v) / (‖u‖ ‖v‖)`, where `u · v = Σ_k u_k v_k` and `‖u‖ = √(u · u)`.

**Parameter count of Qwen2.5-0.5B** (all exact, from `config.json`; D = 896, I = 4864, V = 151,936,
L = 24 layers, H = 14 query heads, H_kv = 2 key/value heads, head dim d = 64):

| Component | Formula | Count |
|---|---|---|
| embedding (tied with lm_head) | V·D | 136,134,656 |
| attention per layer | q: D·D + D, k: D·(H_kv·d) + H_kv·d, v: same, o: D·D | 1,836,160 |
| MLP per layer | 3·D·I | 13,074,432 |
| 2 RMSNorms per layer | 2·D | 1,792 |
| final norm | D | 896 |
| **total** | 136,134,656 + 24·(1,836,160 + 13,074,432 + 1,792) + 896 | **494,032,768** |

**Forward FLOPs per token** ≈ 2 × (non-embedding params + lm_head params) = 2 × (357,898,112 + 136,134,656) ≈
**0.99 GFLOP**, plus attention-score work that grows with context (Lesson 2.2).

## 5. Practical implementation

### 5.1 Embeddings are meaningful vectors

[`code/embedding_neighbors.py`](code/embedding_neighbors.py) reads only `model.embed_tokens.weight` from the
safetensors file and prints the nearest neighbours (by cosine similarity) of a few tokens.

```bash
python modules/01-llm-fundamentals/code/embedding_neighbors.py
```

Output on the reference machine:

```
embedding matrix (151665, 896); mean row norm 0.453
' Paris'    (id  12095, |e| = 0.376) nearest: 'Paris' 0.79, '巴黎' 0.65, ' paris' 0.53, ' France' 0.45, ' French' 0.40, '法国' 0.39
' king'     (id  11477, |e| = 0.429) nearest: ' King' 0.82, 'King' 0.74, ' kings' 0.71, ' KING' 0.63, ' queen' 0.63, '国王' 0.62
' dog'      (id   5562, |e| = 0.408) nearest: ' Dog' 0.83, 'Dog' 0.73, ' dogs' 0.72, 'dog' 0.70, ' Dogs' 0.63, '狗' 0.59
' seven'    (id   8094, |e| = 0.400) nearest: ' six' 0.76, ' eight' 0.75, ' Seven' 0.74, ' nine' 0.74, 'seven' 0.73, ' five' 0.73
' running'  (id   4303, |e| = 0.437) nearest: ' Running' 0.85, 'running' 0.81, 'Running' 0.80, ' runs' 0.69, '_running' 0.69, ' run' 0.68
' happy'    (id   6247, |e| = 0.387) nearest: 'happy' 0.67, ' Happy' 0.64, ' happier' 0.57, ' unhappy' 0.55, 'Happy' 0.55, ' happiness' 0.52

cosine(' dog', ' Paris') = 0.025; average cosine between random token pairs = 0.159
```

The tokenizer treats `" dog"`, `"Dog"`, `" dogs"` and `"狗"` as unrelated IDs (Lesson 1.2); training placed their
vectors close together. Numbers cluster with numbers, and `" Paris"` sits near `"巴黎"` (Paris in Chinese) and
`" France"`. Note the random-pair baseline of 0.159, not 0: learned embedding tables are *anisotropic* (vectors
share a common direction), so judge similarities relative to that baseline. Antonyms such as `" unhappy"` are close
to `" happy"` — embeddings encode "used in similar contexts", not "means the same".

### 5.2 Tracing a real forward pass

[`code/forward_pass_trace.py`](code/forward_pass_trace.py) groups the parameters by role, registers **forward
hooks** (callbacks PyTorch runs after a module computes its output) on selected modules to record output shapes
and magnitudes, then shows the prediction at the last position and at every position.

```bash
python tools/gpu_lock_run.py python modules/01-llm-fundamentals/code/forward_pass_trace.py
```

Output on the reference machine (CUDA, bf16):

```
model Qwen/Qwen2.5-0.5B-Instruct on cuda, dtype torch.bfloat16
total parameters: 494,032,768  -> 0.920 GiB in bf16, 1.840 GiB in fp32
  token embedding (tied with lm_head)       136,134,656  ( 27.6%)
  attention (q,k,v,o + biases)               44,067,840  (  8.9%)
  MLP / feed-forward                        313,786,368  ( 63.5%)
  RMSNorm scales                                 43,904  (  0.0%)
lm_head shares storage with embed_tokens: True

prompt 'The capital of France is' -> ids [785, 6722, 315, 9625, 374] -> pieces ['The', 'Ġcapital', 'Ġof', 'ĠFrance', 'Ġis']

module                                       output shape   RMS of values
embed_tokens                                  (1, 5, 896)        0.013
layers.0.self_attn.q_proj                     (1, 5, 896)        7.923
layers.0.self_attn.k_proj                     (1, 5, 128)       32.485
layers.0.self_attn (output)                   (1, 5, 896)        0.013
layers.0.mlp.up_proj                         (1, 5, 4864)        0.294
layers.0.mlp (output)                         (1, 5, 896)        0.218
layers.0 (block output)                       (1, 5, 896)        0.218
layers.1.self_attn.q_proj                     (1, 5, 896)        1.428
layers.1.self_attn.k_proj                     (1, 5, 128)       18.518
layers.1.self_attn (output)                   (1, 5, 896)        0.096
layers.1.mlp.up_proj                         (1, 5, 4864)        0.354
layers.1.mlp (output)                         (1, 5, 896)        0.116
layers.1 (block output)                       (1, 5, 896)        0.289
layers.23.self_attn.q_proj                    (1, 5, 896)        1.929
layers.23.self_attn.k_proj                    (1, 5, 128)        1.892
layers.23.self_attn (output)                  (1, 5, 896)        0.459
layers.23.mlp.up_proj                        (1, 5, 4864)        1.381
layers.23.mlp (output)                        (1, 5, 896)        2.491
layers.23 (block output)                      (1, 5, 896)        2.634
norm (final)                                  (1, 5, 896)        9.808
lm_head                                    (1, 5, 151936)        3.886

logits shape (1, 5, 151936) = [batch, seq_len, vocab_size=151936]
top-5 next tokens after the LAST position:
  id  12095 ' Paris'       logit   17.12  prob 0.2929
  id  32671 ' ______'      logit   16.25  prob 0.1221
  id    510 ':\n'          logit   15.62  prob 0.0653
  id   1447 ':\n\n'        logit   15.50  prob 0.0577
  id   1304 ' __'          logit   15.38  prob 0.0509
prediction at EVERY position (what the model thinks follows each prefix):
  after 'The'                          -> ' following'
  after 'The capital'                  -> ' of'
  after 'The capital of'               -> ' the'
  after 'The capital of France'        -> ' is'
  after 'The capital of France is'     -> ' Paris'
```

Reading it:

- **The parameter table matches §4 exactly** (494,032,768), and 63.5 % of the weights are in the MLPs.
  The MLPs are therefore where most of the bytes are read per token, which is why quantizing them matters most.
- **Shapes**: `k_proj` outputs 128 features while `q_proj` outputs 896 — 2 key/value heads vs 14 query heads of 64
  dimensions (grouped-query attention, Lesson 2.3). `up_proj` expands to 4,864 = 5.4 × D, then `down_proj` returns
  to 896. Every block keeps `[1, 5, 896]`, as promised.
- **Magnitudes change a lot along the way.** Raw embeddings are tiny (RMS 0.013), the residual stream grows to
  RMS 2.6 after layer 23, and the final norm rescales it (RMS 9.8) before `lm_head`. The very large `k_proj`
  values in early layers (RMS 32) come partly from Qwen's large k biases. These ranges are why 16-bit formats need
  a wide exponent (bf16, Module 4) and why norms exist (Lesson 2.1).
- **The prediction at every position** shows the training objective at work: each position predicts the token
  that follows its prefix, in one parallel pass. `' the'` after "The capital of" is a sensible guess that the
  actual text did not follow.

## 6. Performance implications

| Tensor (Qwen2.5-0.5B, bf16) | Shape | Memory | Scales with |
|---|---|---|---|
| all weights | — | 0.920 GiB | parameters (fixed) |
| embedding = lm_head (tied) | [151936, 896] | 260 MiB | V·D |
| one layer's weights | — | 28.4 MiB | D², D·I |
| hidden state, 1 token | [1, 1, 896] | 1.75 KiB | D |
| hidden states, 4,096-token prompt | [1, 4096, 896] | 7 MiB | T·D |
| MLP intermediate, 4,096 tokens | [1, 4096, 4864] | 38 MiB | T·I |
| logits for the last position | [1, 151936] | 297 KiB (bf16) / 594 KiB (fp32) | V |
| logits for all 4,096 positions | [1, 4096, 151936] | **1.16 GiB** | T·V |

Consequences:

- For a small model with a big vocabulary, **the output layer is expensive**: 272 MFLOP of the ~1 GFLOP per token
  and 27.6 % of the weight bytes. Computing logits for every prompt position during prefill would cost more memory
  than the whole model; `logits_to_keep=1` avoids it.
- Activations are small per token but scale with T (and with batch size): long prompts and big batches turn them
  into a real VRAM term (Module 6), and the MLP intermediate (I = 5.4·D) is the largest per-layer activation.
- **fp32 doubles everything** (1.84 GiB weights) and on GPUs runs on slower paths than bf16 tensor cores; use fp32
  only for numerical checks (as Lesson 1.6 and 2.6 do) or on CPUs without fast bf16.

## 7. Experiments

1. **Your own neighbours.** `embedding_neighbors.py --words " doctor" " Monday" " blue" " Python"`. *Observe* which
   neighbours are synonyms, which are case/plural variants, which are translations, and which are antonyms or
   siblings (Monday → Tuesday). Explain why "similar context" produces each.
2. **Hook a different layer.** Edit `forward_pass_trace.py` to hook every layer's block output and print its RMS.
   *Expect* a mostly increasing trend: each residual block *adds* to the stream (Lesson 2.1 measures this).
3. **Embedding vs output role.** In the trace, compute
   `final_hidden @ E[12095]` by hand (hook `norm (final)`) and check it equals the logit 17.12. This proves the
   tied output layer is a dot product with embedding rows.
4. **Linear algebra check.** In Python, build the §4 worked example with `torch.nn.Linear` layers, copy in the
   weights, and confirm `[-1, 4]` and `[0.0067, 0.9933]`.

## 8. Common mistakes

- **Transposed weights.** `nn.Linear.weight` is `[out, in]`; the operation is `x @ W.T`. Writing `x @ W` fails —
  or worse, silently works for square matrices like `q_proj` (896 × 896) and gives wrong results.
- **Assuming lm_head is a separate matrix** when the config says `tie_word_embeddings: true` (and counting its
  memory twice).
- **Confusing the two meanings of "activations"** (functions vs intermediate tensors).
- **Using raw cosine values without a baseline**: here unrelated tokens average 0.16, not 0.
- **Reading `logits[:, 0]`** (prediction after the *first* token) instead of `logits[:, -1]` (after the last).
- **Forgetting `torch.no_grad()` / `model.eval()`** at inference: autograd then keeps every intermediate
  activation alive for a backward pass that never comes, multiplying memory use.

## 9. Best practices

- Annotate tensor shapes in comments next to every reshape and matmul (Module 2's code does this throughout);
  most bugs are shape bugs.
- Use forward hooks to inspect real models instead of editing library code.
- Count parameters by role (`named_parameters()` grouped by name) for any new model you deploy; it tells you
  where memory and bandwidth go.
- Verify the dtype and device of every input tensor before blaming the model for errors or slowness.

## 10. Knowledge checks

1. What is the memory of a `[2, 1024, 4864]` tensor in bf16, in MiB?
2. Why is a stack of linear layers without activation functions no more expressive than a single linear layer?
3. Qwen's `mlp.gate_proj.weight` has shape `[4864, 896]`. What are its input and output sizes, and how many
   FLOPs does it cost per token?
4. Why does the embedding layer cost no FLOPs, while the tied `lm_head` using the same matrix costs 272 MFLOP per
   token?
5. Which position's logits does generation use, and what do the other positions' logits predict?
6. *Implementation:* write `count_params(model)` that returns a dict `{"embedding": …, "attention": …, "mlp": …,
   "norm": …}` for any Llama/Qwen-style model, and check it sums to `sum(p.numel() for p in model.parameters())`.
7. *Implementation:* compute the logit for `" Paris"` manually from the final normed hidden state and the
   embedding matrix (Experiment 3), with an `assert torch.allclose(...)`.

<details>
<summary>Answers</summary>

1. 2 × 1024 × 4864 × 2 bytes = 19,922,944 bytes = 19.0 MiB.
2. Matrix products compose into a single matrix: `W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂)`, which is one
   linear layer. Non-linear activations prevent this collapse.
3. Input 896, output 4,864 (weights are `[out, in]`). FLOPs per token: 2 × 896 × 4864 = 8.72 MFLOP.
4. Embedding is an indexed read of one row (memory traffic, no arithmetic). `lm_head` computes a dot product of
   the 896-vector with all 151,936 rows: 2 × 896 × 151,936 = 272 MFLOP.
5. The last position's. Position t's logits predict token t+1; during training all of them are scored against the
   true next tokens.
6. Group `named_parameters()` by substrings `embed_tokens`/`lm_head`, `self_attn`, `mlp`, `norm`; for tied models
   use `model.parameters()` (deduplicated) for the total.
7. Hook `model.model.norm` to capture `n = out[0, -1]`; then
   `assert torch.allclose(n.float() @ model.model.embed_tokens.weight[12095].float(), logits[0, -1, 12095].float(), atol=0.1)`
   (bf16 tolerance; use fp32 for a tight check).
</details>

## References

- Goodfellow, Bengio, Courville (2016). *Deep Learning*, ch. 6 (feed-forward networks). https://www.deeplearningbook.org/
- Mikolov et al. (2013). *Efficient Estimation of Word Representations in Vector Space* (word2vec). https://arxiv.org/abs/1301.3781
- Press & Wolf (2017). *Using the Output Embedding to Improve Language Models* (weight tying). https://arxiv.org/abs/1608.05859
- Ethayarajh (2019). *How Contextual are Contextualized Word Representations?* (anisotropy of embeddings). https://arxiv.org/abs/1909.00512
- PyTorch documentation: `torch.nn.Linear`, `torch.nn.Embedding`, forward hooks. https://pytorch.org/docs/stable/nn.html
- Hugging Face Transformers, Qwen2 model documentation. https://huggingface.co/docs/transformers/model_doc/qwen2

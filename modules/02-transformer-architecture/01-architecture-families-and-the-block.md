# Lesson 2.1 — Architecture families & the block

> **Track notes:** `inspect_architecture.py` and `activations_norms.py` need no GPU and load no weights (they
> download a few KB of config files for the comparison). `block_anatomy.py` loads the model: NVIDIA → GPU (part 4,
> the timing, runs only on CUDA); Apple/CPU → `--device mps|cpu` (parts 1–3). **Prerequisites:** Module 1.
> **Effort:** 2–2.5 hours.

## 1. Learning objectives

After this lesson you can:

1. Distinguish **encoder-only**, **decoder-only** and **encoder-decoder** transformers by attention pattern,
   training objective and use, and tell which one a model is from its files.
2. Draw a modern **pre-norm decoder block** and explain the purpose, math, compute/memory cost and inference effect
   of each part: **residual connections**, **LayerNorm / RMSNorm**, attention, feed-forward network.
3. Identify every component of a real model from `config.json` keys, printed module names and `state_dict`
   tensor names and shapes — without loading the weights.
4. Read measurements of the **residual stream** of a real model and explain what they say about the block.

## 2. Conceptual explanation

### 2.1 Three families from one paper

The transformer (Vaswani et al., 2017) was an **encoder-decoder** for translation. Its two halves became separate
families:

| Family | Attention | Pretraining objective | Generates text? | Examples | Typical use |
|---|---|---|---|---|---|
| **Encoder-only** | bidirectional: every token sees every token | masked-LM: predict hidden (masked) tokens | no (not autoregressively) | BERT, RoBERTa, DeBERTa, ModernBERT | embeddings for search/RAG, classification, NER, rerankers |
| **Decoder-only** | **causal**: token *t* sees tokens ≤ *t* | next-token prediction | yes | GPT-2/3/4, Llama, Qwen, Mistral, Gemma, DeepSeek | every chat LLM, code models |
| **Encoder-decoder** | encoder bidirectional; decoder causal + **cross-attention** to the encoder | span corruption / denoising, seq2seq | yes, conditioned on an input | T5, BART, mT5, Whisper (speech → text) | translation, summarisation, speech recognition |

Decoder-only won for general LLMs because one objective (next-token prediction) on raw text scales simply, every
token of the training text provides a training signal, and the same model handles any task phrased as text.
Its inference has a property you will exploit in Module 7: since token *t* never looks at later tokens, the
computation for earlier tokens never changes when new ones are appended, so it can be cached.

The rest of this module is about the **decoder-only** block as used by Llama-2/3, Mistral, Qwen2/2.5/3 and most
open models. Their blocks differ mainly in a handful of switches you will learn to read from `config.json`.

### 2.2 The decoder block

A decoder-only model is: embedding → **L identical blocks** → final norm → output layer. Each block
(Qwen2.5-0.5B: 24 of them) is:

```
            x  (the residual stream, [B, T, D])
            │
            ├──────────────────────┐
            ▼                      │
   RMSNorm (input_layernorm)       │
            ▼                      │
   Self-attention                  │   mixes information ACROSS positions
   (q,k,v projections, RoPE,       │   (the only place tokens interact)
    causal softmax, o_proj)        │
            ▼                      │
            + ◄────────────────────┘   residual add #1
            │
            ├──────────────────────┐
            ▼                      │
   RMSNorm (post_attention_layernorm)
            ▼                      │
   MLP / FFN (SwiGLU)              │   transforms EACH position independently
   gate, up, down projections      │
            ▼                      │
            + ◄────────────────────┘   residual add #2
            │
            x'
```

This is the **pre-norm** arrangement: normalise the *input* of each sub-block and add its output back to the
un-normalised stream. The original 2017 transformer used **post-norm** (`x = LayerNorm(x + f(x))`); GPT-2 moved to
pre-norm because it trains deep stacks far more stably (Xiong et al., 2020).

### 2.3 Residual connections and the residual stream

A **residual connection** (He et al., 2015) adds a layer's input to its output: `x ← x + f(x)`. Two reasons:

1. **Optimisation**: gradients flow straight through the additions from the loss to early layers, so 24–100+ layers
   can be trained.
2. **Incremental refinement**: each sub-block only has to compute a *change* to the representation. It is useful to
   picture a single vector per token — the **residual stream** — that every attention and MLP sub-block reads
   (through a norm) and writes to (by addition).

Because blocks only add, the stream's magnitude tends to grow with depth, and a few channels develop very large
values ("massive activations", Sun et al., 2024). You will measure both below. Large outliers matter for
quantization (Module 5): one channel at 65 next to typical values of 0.5 forces a quantizer's scale to waste
resolution.

### 2.4 LayerNorm and RMSNorm

A **normalisation layer** rescales each token's vector to a standard size before a sub-block reads it, so the
sub-block sees inputs of predictable magnitude no matter how large the residual stream has grown.

- **LayerNorm** (Ba et al., 2016): subtract the vector's mean, divide by its standard deviation, then apply a
  learned per-channel scale γ and shift β. Used by GPT-2, BERT, T5 (as RMS-style), Falcon.
- **RMSNorm** (Zhang & Sennrich, 2019): divide by the root-mean-square only — no mean subtraction, no β. Cheaper and,
  empirically, as good. Used by Llama, Mistral, Qwen, Gemma, DeepSeek.

## 3. Internal mechanics — identifying components in a real model

Every architectural fact is visible in three places. For Qwen2.5-0.5B (run in §5):

| Component | `config.json` key(s) | Module name (`print(model)`) | `state_dict` tensor (layer 0) & shape |
|---|---|---|---|
| vocabulary / embedding | `vocab_size: 151936`, `hidden_size: 896` | `model.embed_tokens: Embedding(151936, 896)` | `model.embed_tokens.weight [151936, 896]` |
| number of blocks | `num_hidden_layers: 24` | `(0-23): 24 x Qwen2DecoderLayer` | `model.layers.{0..23}.*` |
| pre-attention norm | `rms_norm_eps: 1e-06` | `input_layernorm: Qwen2RMSNorm((896,))` | `model.layers.0.input_layernorm.weight [896]` |
| attention heads | `num_attention_heads: 14`, `num_key_value_heads: 2` (head_dim = 896/14 = 64) | `self_attn: Qwen2Attention` with `q_proj 896→896`, `k_proj 896→128`, `v_proj 896→128`, `o_proj 896→896` | `q_proj.weight [896, 896]`, `q_proj.bias [896]`, `k_proj.weight [128, 896]`, `k_proj.bias [128]`, `v_proj.*` likewise, `o_proj.weight [896, 896]` (no bias) |
| positions | `rope_theta: 1000000.0`, `max_position_embeddings: 32768` | `model.rotary_emb: Qwen2RotaryEmbedding` | *none* — RoPE has no weights (Lesson 2.5) |
| pre-MLP norm | — | `post_attention_layernorm: Qwen2RMSNorm` | `post_attention_layernorm.weight [896]` |
| MLP | `intermediate_size: 4864`, `hidden_act: silu` | `mlp: Qwen2MLP` with `gate_proj`, `up_proj` 896→4864, `down_proj` 4864→896, `act_fn: SiLUActivation` | `gate_proj.weight [4864, 896]`, `up_proj.weight [4864, 896]`, `down_proj.weight [896, 4864]` |
| final norm | — | `model.norm: Qwen2RMSNorm` | `model.norm.weight [896]` |
| output layer | `tie_word_embeddings: true` | `lm_head: Linear(896 → 151936)` | **absent** from the file — tied to `embed_tokens` |
| sliding window | `use_sliding_window: false` | — | — |

Rules of thumb for reading other models:

- **`num_key_value_heads` < `num_attention_heads`** → grouped-query attention (Lesson 2.3); equal → MHA; 1 → MQA.
- **`k_proj.bias` present** → q/k/v biases (Qwen2/2.5 have them; Llama and Qwen3 do not).
- **`gate_proj` present** → a gated MLP (SwiGLU/GeGLU, Lesson 2.4); only `fc1/fc2` or `c_fc/c_proj` → classic MLP.
- **Norm weights only (no `.bias`)** → RMSNorm; `.weight` + `.bias` → LayerNorm.
- **A positional-embedding matrix** (`wpe`, `position_embeddings`) → learned absolute positions; none plus a
  `rope_theta` → RoPE.
- **`lm_head.weight` absent** and `tie_word_embeddings: true` → tied output layer.
- Family: `architectures` ends in `ForCausalLM`/`LMHeadModel` → decoder-only; `ForMaskedLM` → encoder-only;
  `is_encoder_decoder: true` / `ForConditionalGeneration` with `encoder.*` and `decoder.*` tensors → encoder-decoder.

## 4. Mathematics

Notation: `x ∈ ℝ^D` one token's residual-stream vector; `γ, β ∈ ℝ^D` learned; `ε` a small constant
(`rms_norm_eps` = 10⁻⁶ for Qwen) that prevents division by zero.

**LayerNorm:**
```
μ = (1/D) Σ_i x_i,     σ² = (1/D) Σ_i (x_i − μ)²
LN(x)_i = γ_i · (x_i − μ) / √(σ² + ε) + β_i
```

**RMSNorm:**
```
RMS(x) = √( (1/D) Σ_i x_i² + ε )
RMSNorm(x)_i = γ_i · x_i / RMS(x)
```

If the mean μ is 0 and β = 0 the two are identical (`σ² = mean(x²)`), which is why dropping the centring costs so
little: the residual stream's per-token mean is already close to 0 (measured: average |μ| = 0.012 against an RMS of
~0.5, §5.3).

**Worked example.** `x = [2, −1, 3, 0]`, γ = 1, β = 0, ε ≈ 0.

- RMSNorm: `mean(x²) = (4 + 1 + 9 + 0)/4 = 3.5`, RMS = 1.871 → `[1.069, −0.535, 1.604, 0]`.
- LayerNorm: μ = 1, deviations `[1, −2, 2, −1]`, σ² = (1+4+4+1)/4 = 2.5, σ = 1.581 → `[0.632, −1.265, 1.265, −0.632]`.

**Pre-norm block:**
```
x  ← x + Attn( RMSNorm₁(x) )
x  ← x + MLP ( RMSNorm₂(x) )
```

**Cost of a norm per token:** D squares + D adds + 1 rsqrt + 2D multiplies ≈ 4D FLOPs (LayerNorm ≈ 6–7D), and
2D parameters for LayerNorm vs D for RMSNorm. For Qwen: 896 parameters and ~3.6 kFLOP per norm per token, vs
~30 MFLOP for the rest of the block — **under 0.03 % of the arithmetic**. Norms matter for *latency* only through
memory traffic and kernel launches (read D values, write D values), which is why they are fused into neighbouring
kernels in optimised runtimes.

**Cost of a residual add:** D additions per token, 0 parameters, again memory-bound.

**Parameters per block (Qwen2.5-0.5B, exact; from Lesson 2.6's script):** attention 1,836,160 (12.3 %), MLP
13,074,432 (87.7 %), norms 1,792. FLOPs per token per block ≈ 2 × 14,910,592 = 29.8 MFLOP plus attention scores
(Lesson 2.2).

## 5. Practical implementation

### 5.1 Reading an architecture without loading weights

[`code/inspect_architecture.py`](code/inspect_architecture.py) prints `config.json`, builds the model on PyTorch's
**meta device** (tensors with shapes but no storage — zero bytes), and reads tensor names/shapes/dtypes from the
`.safetensors` **header** (the file starts with a JSON index of its tensors; reading it costs nothing).

```bash
cd modules/02-transformer-architecture/code && python inspect_architecture.py
```

Output on the reference machine (abridged only where marked):

```
=== 1. Qwen/Qwen2.5-0.5B-Instruct config.json ===
  model_type                 qwen2
  architectures              ['Qwen2ForCausalLM']
  hidden_size                896
  num_hidden_layers          24
  num_attention_heads        14
  num_key_value_heads        2
  intermediate_size          4864
  hidden_act                 silu
  vocab_size                 151936
  max_position_embeddings    32768
  rope_theta                 1000000.0
  rms_norm_eps               1e-06
  tie_word_embeddings        True
  sliding_window             32768
  use_sliding_window         False
  torch_dtype                bfloat16

=== 2. module tree (meta device: no memory used) ===
Qwen2ForCausalLM(
  (model): Qwen2Model(
    (embed_tokens): Embedding(151936, 896)
    (layers): ModuleList(
      (0-23): 24 x Qwen2DecoderLayer(
        (self_attn): Qwen2Attention(
          (q_proj): Linear(in_features=896, out_features=896, bias=True)
          (k_proj): Linear(in_features=896, out_features=128, bias=True)
          (v_proj): Linear(in_features=896, out_features=128, bias=True)
          (o_proj): Linear(in_features=896, out_features=896, bias=False)
        )
        (mlp): Qwen2MLP(
          (gate_proj): Linear(in_features=896, out_features=4864, bias=False)
          (up_proj): Linear(in_features=896, out_features=4864, bias=False)
          (down_proj): Linear(in_features=4864, out_features=896, bias=False)
          (act_fn): SiLUActivation()
        )
        (input_layernorm): Qwen2RMSNorm((896,), eps=1e-06)
        (post_attention_layernorm): Qwen2RMSNorm((896,), eps=1e-06)
      )
    )
    (norm): Qwen2RMSNorm((896,), eps=1e-06)
    (rotary_emb): Qwen2RotaryEmbedding()
  )
  (lm_head): Linear(in_features=896, out_features=151936, bias=False)
)

=== 3. tensors stored in model.safetensors (header only) ===
  model.embed_tokens.weight                            [151936, 896]    BF16
  model.layers.0.input_layernorm.weight                [896]            BF16
  model.layers.0.mlp.down_proj.weight                  [896, 4864]      BF16
  model.layers.0.mlp.gate_proj.weight                  [4864, 896]      BF16
  model.layers.0.mlp.up_proj.weight                    [4864, 896]      BF16
  model.layers.0.post_attention_layernorm.weight       [896]            BF16
  model.layers.0.self_attn.k_proj.bias                 [128]            BF16
  model.layers.0.self_attn.k_proj.weight               [128, 896]       BF16
  model.layers.0.self_attn.o_proj.weight               [896, 896]       BF16
  model.layers.0.self_attn.q_proj.bias                 [896]            BF16
  model.layers.0.self_attn.q_proj.weight               [896, 896]       BF16
  model.layers.0.self_attn.v_proj.bias                 [128]            BF16
  model.layers.0.self_attn.v_proj.weight               [128, 896]       BF16
  model.norm.weight                                    [896]            BF16
  ... 276 more tensors (layers 1..23); 290 tensors, 494,032,768 parameters stored
  'lm_head.weight' in file: False  (tie_word_embeddings=True: the output layer reuses embed_tokens)

=== config.json of openai-community/gpt2 ===
  model_type=gpt2, architectures=['GPT2LMHeadModel'], vocab_size=50257, n_embd=768, n_layer=12, n_head=12, n_positions=1024, activation_function=gelu_new

=== config.json of google-bert/bert-base-uncased ===
  model_type=bert, architectures=['BertForMaskedLM'], hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072, hidden_act=gelu, vocab_size=30522, max_position_embeddings=512, layer_norm_eps=1e-12, type_vocab_size=2, position_embedding_type=absolute

=== config.json of google-t5/t5-small ===
  model_type=t5, architectures=['T5ForConditionalGeneration'], vocab_size=32128, n_positions=512, d_model=512, num_layers=6, num_heads=8, d_ff=2048, is_encoder_decoder=True, relative_attention_num_buckets=32
```

Notice how the three families announce themselves: GPT-2 (decoder-only, 2019) uses its own key names (`n_embd`,
`n_layer`), learned absolute positions limited to 1,024 (`n_positions`) and GELU; BERT is `ForMaskedLM` with
`layer_norm_eps` (LayerNorm), absolute positions (512) and `type_vocab_size` (segment embeddings for sentence pairs);
T5 is `ForConditionalGeneration` with `is_encoder_decoder` and *relative* position buckets. Qwen2.5 has none of
these: RMSNorm (`rms_norm_eps`), RoPE (`rope_theta`), GQA (`num_key_value_heads`), gated SiLU MLP.

transformers 5 detail: inside the library, RoPE settings now live in `config.rope_parameters` (a dict with
`rope_type`, `rope_theta`, …), even though older `config.json` files store a top-level `rope_theta`.

### 5.2 LayerNorm vs RMSNorm in code

[`code/activations_norms.py`](code/activations_norms.py) implements both from the formulas and checks them against
PyTorch (`F.layer_norm`, `nn.RMSNorm`). Relevant part of the output (reference machine, CPU):

```
4. LayerNorm ours vs F.layer_norm: 4.8e-07;  RMSNorm ours vs nn.RMSNorm: 0.0e+00
   on zero-mean input they agree (beta=0): max |LN - RMS| = 7.2e-07
   LayerNorm on [4096, 896] fp32 CPU: 1.214 ms per call
   RMSNorm   on [4096, 896] fp32 CPU: 2.827 ms per call
   per-token parameter count: LayerNorm 1792 (gamma+beta), RMSNorm 896 (gamma)
```

RMSNorm does *less* arithmetic, yet here it is 2.3× **slower**: PyTorch 2.8 has a single fused CPU kernel for
`layer_norm`, while `nn.RMSNorm` on CPU runs as several separate element-wise operations, each reading and writing
the whole tensor. Theoretical FLOP savings only become speed when the implementation is fused — a theme that returns
in Module 8. (Inference engines such as llama.cpp and vLLM ship fused RMSNorm kernels.)

### 5.3 Looking inside the blocks of the running model

[`code/block_anatomy.py`](code/block_anatomy.py) hooks every block of Qwen2.5-0.5B during a 50-token forward pass.

```bash
python tools/gpu_lock_run.py python modules/02-transformer-architecture/code/block_anatomy.py
```

Output on the reference machine (CUDA, bf16):

```
Qwen/Qwen2.5-0.5B-Instruct, 50 tokens, torch.bfloat16 on cuda

1. residual stream: RMS of x entering each block, and the relative size of each sub-block's update
layer    RMS(x)    max|x|  |attn|/|x|  |mlp|/|x|
    0     0.015       0.1       0.856     11.313
    3     0.290       5.1       0.250      0.544
    6     0.383       7.1       0.241      0.477
    9     0.472       8.6       0.182      0.318
   12     0.500       9.4       0.235      0.279
   15     0.619      12.2       0.221      0.357
   18     1.030      24.2       0.130      0.246
   21     1.751      44.2       0.226      0.320
   23     2.369      65.0       0.240      0.913
position 0 (first token) RMS entering layer 23: 2.5 vs other positions 2.4

2. what RMSNorm removes: per-token mean and scale of the stream entering layer 12
   mean over channels: avg |mean| = 0.0120;  RMS per token ranges 0.43 .. 0.58
   our RMSNorm vs the model's module (fp32 input): max |diff| = 0.00e+00
   learned gamma of that norm: min -0.121, median 1.484, max 6.719

3. SwiGLU gate activations SiLU(W_gate x) in the MLP (all positions)
layer      <0  |.|<0.01     min      max
    0   60.2%      3.9%  -0.279      2.7
   12   75.5%      2.3%  -0.279      6.9
   23   78.6%      1.1%  -0.279     16.9

4. time split inside one block at a 512-token prefill (layer 12, repeated 50x)
   input RMSNorm                  0.171 ms
   attention (q,k,v,o + SDPA)     1.389 ms
   MLP (SwiGLU)                   0.737 ms
```

What the numbers say:

- **The residual stream grows ~160× in RMS** from layer 0 (0.015, raw embeddings) to layer 23 (2.37), and its
  largest channel reaches 65 — 27× its RMS. Without the norms, later sub-blocks would see inputs 100× larger than
  early ones; with RMSNorm each sees unit-RMS input (times its learned γ).
- **Each sub-block makes a modest update**: in the middle of the network attention changes the stream by ~13–25 %
  of its norm and the MLP by ~25–50 %. The first MLP writes 11× the (tiny) embedding — layer 0 essentially builds the
  real initial representation — and the last MLP writes 0.9× to prepare the prediction.
- **The per-token mean is already ~0**: |μ| = 0.012 vs RMS 0.43–0.58, so LayerNorm's centring would change almost
  nothing — the empirical reason RMSNorm works.
- **γ is not ~1**: median 1.48, max 6.7, and some channels slightly negative. The learned scale re-emphasises
  particular channels for the sub-block that follows.
- **Section 3** belongs to Lesson 2.4: 60–79 % of SiLU gate outputs are negative (SiLU's minimum is −0.28), and few
  are exactly near zero — unlike ReLU, which would zero all negatives.
- **Section 4 is a lesson in FLOPs vs time.** At 512 tokens the MLP does ~13.4 GFLOP and attention (projections +
  scores) ~2.4 GFLOP, yet attention takes 1.9× longer and the 3.6 kFLOP/token norm takes 0.17 ms. Small operations
  are dominated by **kernel launch and memory-traffic overhead**, not arithmetic. Attention in eager PyTorch is a
  chain of ~10 kernels (4 projections, reshapes, RoPE, KV repetition, mask handling, SDPA); the MLP is 3 big
  matmuls the GPU executes efficiently.

## 6. Performance implications

| Component | Params / block (Qwen 0.5B) | FLOPs / token / block | Memory traffic | Inference effect |
|---|---|---|---|---|
| RMSNorm × 2 | 1,792 | ~7 k | read+write 2·D values each | negligible arithmetic; kernel overhead unless fused |
| residual add × 2 | 0 | 2·D | read 2, write 1 vector | same |
| attention projections | 1,836,160 | 3.67 M | weights read once per step | ~12 % of weight bytes |
| attention scores (context S) | 0 | 4·H·d·S | reads the KV cache: grows with S | dominates at long context (Lesson 2.2) |
| MLP | 13,074,432 | 26.1 M | weights read once per step | ~88 % of block weight bytes: the main decode cost |

- **Depth vs width.** Each block is a sequential step: decode latency per token ≈ L × (per-block time); more,
  thinner layers mean more kernel launches per token. That overhead is why tiny models run far below their
  bandwidth ceiling in eager PyTorch (Lesson 1.1: 20 tok/s measured vs ~136 tok/s bound).
- **Encoder-only models** process the whole input in one pass (no decode loop) — excellent throughput for
  embeddings/classification; **encoder-decoder** models encode once and decode with cross-attention to a fixed
  encoder output; **decoder-only** models pay one full pass per generated token.
- **Outliers in the residual stream** (max 65 vs RMS 2.4) are the reason naive INT8 quantization of activations
  fails and why methods like LLM.int8() and SmoothQuant exist (Module 5).

## 7. Experiments

1. **Read three more models' configs** (a few KB each):
   `python inspect_architecture.py --model Qwen/Qwen3-0.6B --compare HuggingFaceTB/SmolLM2-135M Qwen/Qwen2.5-7B-Instruct`
   (only `Qwen3-0.6B` downloads a 1.5 GB weight file for part 3 — skip the model argument if you do not want it).
   Fill in the §3 table for each: GQA ratio, biases, head_dim, tied embeddings, rope_theta.
2. **Remove a block.** In a copy of `forward_pass_trace.py` (Lesson 1.3), delete layer 12
   (`del model.model.layers[12]`, then set `model.config.num_hidden_layers = 23`) and compare the top-5 predictions
   and the answer quality. Then delete layer 0. *Expect* the model to survive losing a middle block (each makes a
   modest update) but break when losing layer 0 (which builds the initial representation, ~11× the embedding).
3. **Post-norm vs pre-norm.** Using `tiny_lm.py` from Lesson 1.6, change `Block.forward` to post-norm
   (`x = ln1(x + attn(x))`) and compare loss curves at the same learning rate. *Expect* slower or unstable training,
   increasingly so with more layers.
4. **Fused RMSNorm.** Wrap the RMSNorm in `torch.compile` and re-time it on CPU (or GPU). *Expect* it to approach or
   beat LayerNorm once fused.

## 8. Common mistakes

- **Calling a model "BERT-like" or "GPT-like" from its name** instead of reading `architectures` and the attention
  pattern. Some "encoders" are decoder-only LLMs used for embeddings.
- **Implementing post-norm when the model is pre-norm** (or vice versa) — the outputs will be wrong although every
  weight is loaded correctly.
- **Forgetting the eps or computing RMSNorm in bf16.** Reference implementations upcast to fp32 for the mean of
  squares; doing it in bf16 changes results measurably.
- **Expecting `lm_head.weight` in a tied checkpoint**, or untying by accident when saving a fine-tuned model
  (doubling its size).
- **Assuming FLOPs predict time** for small operations (see §5.3, part 4).

## 9. Best practices

- Before running any new model, read `config.json` and the safetensors header (or the GGUF metadata, Module 9):
  family, L, D, heads, KV heads, head_dim, intermediate size, positions, norm type, tied embeddings, max context.
- Inspect with the meta device or headers — zero memory — before committing VRAM.
- Verify your understanding by re-implementing one block and matching outputs (Lesson 2.6).
- Keep norms, softmax and residual accumulations in fp32 when writing your own kernels or reference code.

## 10. Knowledge checks

1. Why can a decoder-only model cache the computation of earlier tokens while generating, but an encoder-only model
   with bidirectional attention cannot?
2. Compute RMSNorm and LayerNorm of `x = [1, 1, 1, 5]` (γ = 1, β = 0, ε = 0).
3. From these tensor names, identify family, norm type and MLP type:
   `encoder.layer.0.attention.self.query.weight`, `encoder.layer.0.output.LayerNorm.bias`,
   `encoder.layer.0.intermediate.dense.weight`.
4. A config has `num_attention_heads: 32`, `num_key_value_heads: 8`, `hidden_size: 4096`. What are head_dim and the
   output sizes of `q_proj` and `k_proj`?
5. Why does the residual stream's RMS grow with depth, and what prevents that from destabilising later blocks?
6. In §5.3 part 4 the MLP does ~5× more FLOPs than attention but takes about half the time. Give two reasons.
7. *Implementation:* write `describe(config_dict) -> str` that prints family, attention type (MHA/GQA/MQA), norm
   type, MLP type, tied embeddings and max context for any HF `config.json`; test it on the four configs printed
   above.

<details>
<summary>Answers</summary>

1. In a causal model token *t*'s representation depends only on tokens ≤ *t*, so appending a token does not change
   earlier tokens' keys/values — they can be cached. With bidirectional attention every token's representation
   depends on every other token, so appending one changes all of them.
2. RMS: mean(x²) = (1+1+1+25)/4 = 7, RMS = 2.646 → `[0.378, 0.378, 0.378, 1.890]`. LayerNorm: μ = 2, deviations
   `[−1, −1, −1, 3]`, σ² = 12/4 = 3, σ = 1.732 → `[−0.577, −0.577, −0.577, 1.732]`.
3. Encoder-only (BERT naming: `encoder.layer`, `attention.self`), LayerNorm (it has a `.bias`), classic two-matrix
   MLP (`intermediate.dense` then `output.dense`, no gate).
4. head_dim = 4096/32 = 128; `q_proj` outputs 32 × 128 = 4096; `k_proj` outputs 8 × 128 = 1024 (GQA, 4 query heads
   per KV head).
5. Each sub-block adds its output to the stream and nothing ever subtracts or rescales the stream itself, so the
   norm accumulates. Pre-norm feeds every sub-block a normalised copy (`RMSNorm(x)`), so each sees unit-scale input
   regardless of the stream's size.
6. The MLP is three large matmuls that keep tensor cores busy; attention is many small kernels (projections with
   small outputs for k/v, reshapes, RoPE, repeat_kv, mask preparation, SDPA), so launch overhead and memory traffic
   dominate. Also the attention path includes non-matmul work (softmax, RoPE) with low arithmetic intensity.
7. Check `is_encoder_decoder`, the `architectures` suffix, compare `num_key_value_heads` with
   `num_attention_heads` (missing → MHA), `rms_norm_eps` vs `layer_norm_eps`/`layer_norm_epsilon`,
   `hidden_act`/`feed_forward_proj` containing "gated" or a SiLU MLP family, `tie_word_embeddings`, and
   `max_position_embeddings`/`n_positions`.
</details>

## References

- Vaswani et al. (2017). *Attention Is All You Need.* https://arxiv.org/abs/1706.03762
- Devlin et al. (2018). *BERT.* https://arxiv.org/abs/1810.04805
- Raffel et al. (2019). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5). https://arxiv.org/abs/1910.10683
- He et al. (2015). *Deep Residual Learning for Image Recognition.* https://arxiv.org/abs/1512.03385
- Ba, Kiros, Hinton (2016). *Layer Normalization.* https://arxiv.org/abs/1607.06450
- Zhang & Sennrich (2019). *Root Mean Square Layer Normalization.* https://arxiv.org/abs/1910.07467
- Xiong et al. (2020). *On Layer Normalization in the Transformer Architecture* (pre-norm vs post-norm). https://arxiv.org/abs/2002.04745
- Sun et al. (2024). *Massive Activations in Large Language Models.* https://arxiv.org/abs/2402.17762
- Elhage et al. (2021). *A Mathematical Framework for Transformer Circuits* (the residual-stream view). https://transformer-circuits.pub/2021/framework/index.html
- Hugging Face safetensors format. https://huggingface.co/docs/safetensors

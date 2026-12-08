# Lesson 1.6 — Lab: a language model from scratch

> **Track notes:** Part A (`tiny_lm.py`) is CPU-only on every track (~100 s; no download). Part B
> (`qwen_manual_step.py`) loads Qwen2.5-0.5B: NVIDIA → GPU in fp32 (~2 GiB VRAM); Apple → `--device mps`;
> CPU → `--device cpu` (~2.5 GiB RAM, a few minutes). **Prerequisites:** Lessons 1.1–1.5. **Effort:** 2–3 hours.

## 1. Learning objectives

1. Train a small decoder-only transformer on CPU with the next-token cross-entropy objective, and read its loss
   against meaningful baselines (uniform, bigram, irreducible entropy).
2. Sample from it with your own decoding code (greedy, temperature, top-k, top-p) and *measure* what it learned.
3. Reproduce a real model's generation by hand — tokenize → forward → logits → softmax → choose — and prove it
   equals `model.generate()` for greedy decoding and for the sampling distribution.

## 2. Conceptual explanation

Part A builds every piece of Lessons 1.2–1.5 at toy scale: a character-level tokenizer (vocabulary = the 38
characters in the corpus), an embedding table, 4 pre-norm transformer blocks (attention treated as a black box
until Module 2), a tied output layer, cross-entropy training, and the `sampling.py` decoder.

The training text is **generated from a known grammar**, so we can check outputs objectively:

```
the quick fox chased the cat near the river.
alice has 3 apples. bob gives her 4 more. now alice has 7 apples.
```

Animal sentences test *syntax* (right word class in each slot). Arithmetic lines test *consistency across the
line*: the pronoun must match the receiver's gender, the receiver must be repeated, and the sum must be right.

Part B shows that nothing more is happening inside a production model's `generate()`.

## 3. Internal mechanics

`TinyGPT` (in [`code/tiny_lm.py`](code/tiny_lm.py)): `tok_emb [38, 128]` + learned `pos_emb [64, 128]` → 4 ×
`Block` (LayerNorm → causal attention via `F.scaled_dot_product_attention(is_causal=True)` → residual; LayerNorm
→ GELU MLP 128→512→128 → residual) → LayerNorm → `head` (tied to `tok_emb`). Training samples random 64-character
windows; targets are the same window shifted by one character, so every position is a training example. AdamW,
warm-up + cosine learning-rate schedule, gradient clipping at 1.0, a wall-clock budget (`--max-seconds`).
Weights are initialised with N(0, 0.02) so the first loss is ≈ ln(38).

`qwen_manual_step.py` runs the Qwen loop **without** a KV cache (recomputing the full sequence each step) and
compares with `generate()` (which uses one). It uses fp32 so the two numerically different paths agree to ~1e-5;
in bf16, near-ties can flip (Lesson 2.6 shows bf16 differences of this size).

## 4. Mathematics

- **Loss**: `L = −(1/N) Σ log p(x_{t+1} | x_{≤t})` in nats/char; perplexity `exp(L)`.
- **Uniform baseline**: `ln 38 = 3.638`. **Bigram baseline** (count model with add-one smoothing): 1.682.
- **Irreducible loss** of the grammar: each line's random choices are equally likely, so a perfect model pays
  `ln(#choices)` per line: animal lines `ln(5·5·4·5·3·4) = ln 6000 = 8.70` nats, arithmetic lines
  `ln(6·5·8·8·4) = ln 7680 = 8.95` nats, plus `ln 2` for the line type, divided by the characters per line →
  **0.170 nats/char** (`entropy_floor()` computes it exactly). Loss above 0.170 is what the model has not learned yet.
- **Parameters**: 806,400 (3.08 MiB fp32). Training FLOPs ≈ 6 · N · tokens = 6 × 0.81 M × 3.4 M ≈ 1.6 × 10¹³ in
  the 100-s run.

## 5. Practical implementation

### Part A — train and sample

```bash
cd modules/01-llm-fundamentals/code
python ../../../tools/gpu_lock_run.py python tiny_lm.py       # CPU job; the lock keeps it off others' benchmarks
```

Output on the reference machine (Core Ultra 7 165H, 16 threads, fp32):

```
baselines on validation text: uniform loss ln(38) = 3.638 nats/char, bigram loss = 1.682
irreducible loss of the grammar (what a perfect model would reach) = 0.170 nats/char
CPU threads used by torch: 16
TinyGPT: 4 layers, d_model 128, 4 heads, context 64 -> 806,400 parameters (3.08 MiB in fp32)

 step  time s train loss  val loss
    0     0.2      3.700     3.642
  250    38.1      0.280     0.282
  500    65.0      0.263     0.266
  750    92.2      0.265     0.260
done: 820 steps in 100.1 s (33,555 tokens/s), final val loss 0.260 nats/char = perplexity 1.30

--- samples (prompt = newline; stop token = newline) ---
greedy           'the quick bird followed the bird behind the road.'
T=0.8            'the happy cat watched the horse under the tree.'
T=1.0 top-k=5    'the happy cat watched the horse under the tree.'
T=1.0 top-p=0.9  'the happy cat watched the horse under the tree.'
T=2.0            'bob has 6 mander the river.'

--- validity of generated text (1500 chars per setting) ---
T=1.0: 28 lines | animal sentences valid 15/15 | arithmetic lines fully correct 1/10 | unparseable 3
T=0.5: 29 lines | animal sentences valid 25/25 | arithmetic lines fully correct 1/4 | unparseable 0
T=2.0: 23 lines | animal sentences valid 0/0 | arithmetic lines fully correct 0/1 | unparseable 22
```

Same script with `--max-seconds 280` (output abridged to the end):

```
 2500   273.2      0.246     0.248
done: 2564 steps in 280.0 s (37,501 tokens/s), final val loss 0.247 nats/char = perplexity 1.28
T=1.0: 27 lines | animal sentences valid 16/16 | arithmetic lines fully correct 10/11 | unparseable 0
T=0.5: 31 lines | animal sentences valid 29/29 | arithmetic lines fully correct 2/2 | unparseable 0
T=2.0: 20 lines | animal sentences valid 0/0 | arithmetic lines fully correct 0/0 | unparseable 20
```

What it shows: in ~40 s the model goes from 3.64 to 0.28 nats/char and produces perfect *syntax*. Consistency and
addition take longer: 1/10 arithmetic lines correct after 100 s, **10/11 after 280 s**, while the loss moved only
from 0.260 to 0.247 — small loss changes can hide large capability changes. T = 2.0 destroys everything (Lesson
1.5); lower temperatures produce more animal lines because those are the higher-probability line type at the start.
Results are logged to `~/llm-lab/results/m01_tiny_lm.jsonl`.

### Part B — one generation step of Qwen, by hand

```bash
python tools/gpu_lock_run.py python modules/01-llm-fundamentals/code/qwen_manual_step.py
```

Output on the reference machine (CUDA, fp32):

```
1. tokenize: 39 prompt tokens, last 5 = ['<|im_end|>', 'Ċ', '<|im_start|>', 'assistant', 'Ċ']
2. forward:  logits tensor (1, 39, 151936) (batch, positions, vocab)
3. last position logits: max 23.526 for id 32
4. softmax:  p(top) = 0.9491, sum = 1.000000
5. greedy choice: id 32 = 'A'

manual greedy (24 tokens): 'A token is a small, immutable unit of data that can be used to represent a single piece of information or a single'
generate greedy (24 tokens): 'A token is a small, immutable unit of data that can be used to represent a single piece of information or a single'
token-for-token identical: True

model's generation_config defaults: temperature=0.7 top_k=20 top_p=0.8 repetition_penalty=1.1
sampled text: 'A token, or token of origin, refers to the smallest unit of value or property that can be legally transferred and recorded'
step 0 raw logits equal our forward pass: True
24 steps; tokens surviving the filters per step: [1, 1, 3, 3, 5, 3, 6, 1, 2, 1, 3, 4, 1, 1, 6, 2, 9, 1, 1, 1, 6, 4, 2, 6]
same surviving set at every step: True; max |p_ours - p_generate| over all steps = 0.00e+00
the most uncertain step (16) after filtering: ' property':0.188, ' ownership':0.185, ' currency':0.166, ' identity':0.140, ' resource':0.131, ' control':0.053, ' data':0.049, ' information':0.045, ' representation':0.042
sampling distribution matches generate(): OK
```

Our hand-written loop reproduces `generate()` exactly, and our `sampling.process_logits` yields bit-identical
filtered distributions at all 24 sampled steps. Note how aggressive Qwen's defaults are: after top-k 20 + top-p 0.8
at T = 0.7, most steps keep 1–6 tokens.

## 6. Performance implications

- Tiny LM throughput: ~34–37 k tokens/s training on 16 CPU threads; a 0.8 M-parameter model is all a laptop CPU can
  train in minutes. Scaling the same code to Qwen-0.5B would need ~600× the parameters × ~5 million× the tokens.
- The manual (no-cache) Qwen loop does `N·P + N²/2` position-passes vs `P + N` for `generate()` (Lesson 1.4) — it is
  correct but only suitable for verification.
- fp32 doubles memory vs bf16 (1.84 vs 0.92 GiB) — use it for correctness checks, not deployment.

## 7. Experiments

1. Train with `--layers 2 --d-model 64` and `--layers 6 --d-model 192` for the same 100 s. Record val loss and
   arithmetic accuracy. *Expect* the small model to plateau higher, the big one to do fewer steps per second.
2. Remove positional embeddings (`x = self.tok_emb(idx)`). *Expect* worse loss: attention alone is order-blind
   (Lesson 2.5).
3. Train on real text: `--text-file input.txt` with Tiny Shakespeare
   (https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt), 280 s.
4. Run `qwen_manual_step.py --dtype bfloat16` and see whether greedy outputs still match token-for-token.

## 8. Common mistakes

- Forgetting to shift targets by one (the model learns to copy the input; loss → 0 and generation fails).
- Default N(0, 1) embedding init with weight tying: the first loss was 76 instead of 3.6 in our first run.
- Not cropping the context to `block_size` during generation (index error in `pos_emb`).
- Judging progress only by loss; measure the capability you care about.
- Comparing bf16 cached vs uncached outputs and calling small differences bugs.

## 9. Best practices

- Always print baselines (uniform, simple n-gram) and, when known, the entropy floor next to a loss.
- Verify custom generation/sampling code against the reference implementation once, then reuse it.
- Log configuration and hardware with every training result (`save_result`).

## 10. Knowledge checks

1. Why is the uniform baseline exactly `ln 38`?
2. The loss fell only 0.013 nats/char between 100 s and 280 s, yet arithmetic accuracy went from 10 % to 91 %. Why?
3. Why does the manual loop need fp32 to match `generate()` exactly?
4. *Implementation:* add a KV cache to `TinyGPT` generation and check outputs are unchanged.

<details>
<summary>Answers</summary>

1. A model that knows nothing assigns 1/38 to each character; `−ln(1/38) = ln 38`.
2. Arithmetic errors affect only the few digits and pronoun characters per 66-character line; fixing them lowers
   the per-character average only slightly, though it changes the line's correctness completely.
3. The cached and uncached paths compute the same math in different orders/shapes; in bf16 rounding differs enough
   to flip near-tied argmaxes; fp32 rounding differences (~1e-5) are far smaller than the logit gaps.
4. Store each block's k, v per step (Lesson 2.2's `GroupedQueryAttention(past_kv=...)` shows how) and feed one token
   at a time with the correct position index; assert identical greedy output.
</details>

## References

- Karpathy, *nanoGPT* (minimal GPT training code). https://github.com/karpathy/nanoGPT
- Radford et al. (2019), GPT-2 paper. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Loshchilov & Hutter (2017). *Decoupled Weight Decay Regularization* (AdamW). https://arxiv.org/abs/1711.05101
- Hugging Face, *Generation strategies*. https://huggingface.co/docs/transformers/generation_strategies

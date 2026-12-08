# Lesson 12.1 — Likelihood metrics

> **Track notes:** `likelihood_demo.py` runs on NVIDIA (reference), on CPU with `--device cpu --tokens 4096`
> (a few minutes), and on Apple with `--device mps`. It downloads WikiText-2 (~1 MB) once and uses GPT-2 (124M,
> ~0.5 GB) as the second tokenizer. **Prerequisites:** M01 (logits, softmax, autoregressive generation), M05.
> **Effort:** 3 h.

## 1. Learning objectives

1. Define **log-likelihood**, **cross-entropy**, **perplexity** and **bits per byte**, and convert between them.
2. Compute them by hand from a model's logits for one sentence, and over a long text.
3. Implement **sliding-window perplexity** with a stride, and explain how window and stride change the number.
4. Explain why **perplexity is not comparable across tokenizers**, and compare models with bits per byte instead.
5. Explain what perplexity is good for (detecting degradation from quantization, comparing variants of the *same*
   model) and what it is not (predicting task accuracy or chat quality).
6. Reproduce llama.cpp's `llama-perplexity` convention in PyTorch so numbers from both runtimes are comparable.

## 2. Conceptual explanation

A causal language model assigns a probability to every possible next token given the previous ones (Module 1). The
probability of a whole text `x₁…x_N` factorises:

```
p(x₁…x_N) = p(x₁) · p(x₂ | x₁) · p(x₃ | x₁x₂) · … · p(x_N | x₁…x_{N−1})
```

Likelihood metrics ask: *how probable does the model find this real text?* A model that has learned the language
(and the domain) assigns high probability to real text and low probability to scrambled text. They need no labels,
no answer extraction and no judge — just text and a forward pass — which makes them the cheapest, most sensitive
measure of whether a model has been *changed* (by quantization, a bug, a different KV-cache precision).

- **Log-likelihood (LL):** `Σ_t log p(x_t | x_<t)`, a negative number (in nats if natural log). Higher is better.
- **Cross-entropy (CE):** the average negative log-likelihood per token, `−LL / N`. Lower is better. Training loss is
  exactly this quantity.
- **Perplexity (PPL):** `exp(CE)`. Interpretation: the model is, on average, as uncertain as if it were choosing
  uniformly among PPL tokens at each step. A PPL of 13 is "as confused as a fair 13-sided die".
- **Bits per byte (BPB):** total NLL converted to bits (÷ ln 2), divided by the number of UTF-8 bytes in the text.
  Tokenizer-independent: the same text has the same bytes whatever the tokenizer.

### 2.1 What perplexity is and is not good for

| Good for | Not good for |
|---|---|
| comparing quantizations / precisions / KV-cache types of the **same** model on the **same** text (12.4) | comparing models with different tokenizers (use BPB) |
| detecting broken inference (wrong RoPE, wrong template, bad kernel) — PPL explodes | predicting instruction-following or chat quality |
| monitoring continued pretraining / domain adaptation | evaluating chat/instruct models on raw web text (they were tuned away from it) |
| a cheap first gate before expensive task evaluations | small differences: PPL averages hide rare catastrophic token changes — also look at KL divergence and flips (12.4) |

## 3. Internal mechanics

### 3.1 From logits to per-token log-probabilities

A forward pass over `n` tokens returns logits of shape `(n, V)`. Position `t`'s logits predict token `t+1`:

```
tokens:   x0    x1    x2    x3   ...  x_{n-1}
logits:   L0    L1    L2    L3   ...  L_{n-1}
              ↘     ↘     ↘
predicts:      x1    x2    x3   ...           (L_{n-1} predicts the token after the window)
log p(x_{t+1} | x_≤t) = log_softmax(L_t)[x_{t+1}]
```

So one forward pass scores `n−1` tokens; the first token has no prediction. Always compute log-softmax in fp32 (we
`.float()` the logits): in bf16 the log-probabilities of unlikely tokens lose precision.

### 3.2 Long texts: windows and strides

A model has a maximum context, and memory/time grow with the window, so long texts are scored in windows:

```
disjoint chunks (stride = window = 512):
  [ 0 ............ 511 ][ 512 ......... 1023 ][ 1024 ...
  token 512 is predicted with ZERO context (and is not even scored); token 1023 with 511 tokens

sliding window (window 512, stride 256): score only the tokens not scored before
  [ 0 ............ 511 ]
            [ 256 ....... 767 ]     <- scores 512..767, each with >= 256 tokens of context
                      [ 512 ....... 1023 ]
```

Disjoint chunks are fast but pessimistic: many tokens are predicted with little context. Smaller strides give every
token at least `window − stride` tokens of context: lower (better) PPL, more forward passes (`N/stride`).

**llama.cpp's `llama-perplexity` convention** (read from `tools/perplexity/perplexity.cpp`, build b12952): disjoint
chunks of `n_ctx` tokens, but only the **second half** of each chunk is scored ("so the model always has some
context"): with `-c 512`, tokens 257…511 of each chunk (255 per chunk). A BOS token is inserted at the start of each
chunk only if the model's vocabulary asks for one. `evalkit.chunked_second_half_nll` implements the same rule, so the
Transformers and llama.cpp numbers in 12.4 are directly comparable.

### 3.3 Tokenizer dependence

Perplexity is per *token*. A tokenizer with a bigger vocabulary packs more characters into each token, so each
prediction is harder (more possible outcomes) but there are fewer of them. Two models that compress the *text*
equally well can have very different PPL purely because of the tokenizer. Per-byte (or per-character, per-word)
normalisation removes this: `BPB = total NLL / (ln 2 · bytes)`.

## 4. Mathematics

### 4.1 Definitions

For scored tokens `t = 1…N` with model probabilities `p_t = p(x_t | x_<t)`:

```
LL  = Σ_t ln p_t                       (nats; ≤ 0)
CE  = −LL / N                          (nats per token)
PPL = exp(CE) = (Π_t p_t)^(−1/N)       (geometric mean of 1/p_t)
bits per token = CE / ln 2
BPB = −LL / (ln 2 · B)                 (B = UTF-8 bytes of the scored text)
PPL_word = exp(−LL / W)                (W = words; the per-word perplexity used in older papers)
```

Conversions: `PPL = 2^(bits per token)`; `BPB = bits per token × tokens / bytes`.

### 4.2 Worked example

Suppose a 4-token continuation gets probabilities 0.5, 0.25, 0.8, 0.1:
`LL = ln 0.5 + ln 0.25 + ln 0.8 + ln 0.1 = −0.693 − 1.386 − 0.223 − 2.303 = −4.605`;
`CE = 1.151` nats/token = 1.661 bits/token; `PPL = e^1.151 = 3.16`. The single 0.1 token contributes half of the loss:
PPL is dominated by the tokens the model finds surprising.

### 4.3 Why perplexities differ across tokenizers — numerically

Same text, `B` bytes. Tokenizer A produces `N_A` tokens, B produces `N_B`. If both models assign the *same total*
NLL `L` (equal compression), then `PPL_A = exp(L/N_A)` and `PPL_B = exp(L/N_B)`. With `B = 20,000` bytes,
`L = 12,000` nats, `N_A = 4,000` (5 bytes/token) and `N_B = 5,000` (4 bytes/token): `PPL_A = e³ = 20.1`,
`PPL_B = e^2.4 = 11.0`. Same model quality, PPL differs by 1.8×. BPB is `12,000 / (0.693 × 20,000) = 0.866` for both.

## 5. Practical implementation

The core functions live in [`code/evalkit.py`](code/evalkit.py):

```python
def token_logprobs(model, input_ids):
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[0, :-1].float()
    return torch.log_softmax(logits, -1).gather(1, input_ids[0, 1:, None])[:, 0]

def sliding_window_nll(model, ids, window=512, stride=256, device="cuda"):
    nll, count, prev_end = 0.0, 0, 0
    for begin in range(0, len(ids) - 1, stride):
        end = min(begin + window, len(ids))
        lp = token_logprobs(model, torch.tensor([ids[begin:end]], device=device))
        new = end - max(prev_end, begin + 1)          # tokens not scored by an earlier window
        nll -= lp[-new:].sum().item(); count += new; prev_end = end
        if end == len(ids):
            break
    return nll, count
```

`tests/test_eval.py` checks with a uniform "model" (every token has probability 1/V) that every token is scored
exactly once for overlapping windows and that the per-token NLL equals `ln V`.

[`code/likelihood_demo.py`](code/likelihood_demo.py) runs three parts:

```bash
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/12-evaluation/code/likelihood_demo.py
```

Output on the reference machine (Qwen2.5-0.5B-Instruct bf16, GPT-2 bf16):

*Not yet run on the reference machine* (the run was cut short; execute the command above to produce it). The first attempt crashed on the Windows console's cp1252 encoding when printing BPE tokens such as `Ġ`; the script now calls `sys.stdout.reconfigure(encoding="utf-8", errors="replace")` to avoid this.

What to look for: PPL falls as stride shrinks (more context per token); the llama.cpp convention lands between disjoint and stride-128; GPT-2 and Qwen give very different PPL/token but BPB is the comparable number. A related measured number: the 12.4 lab got WikiText-2 PPL 13.78 for Qwen2.5-0.5B-Instruct bf16 with the llama.cpp convention (ctx 512, 40 chunks, 10,200 tokens scored).

## 6. Performance implications

- **Cost.** Perplexity is prefill-only: `N/stride` forward passes of `window` tokens. On the reference GPU 16k tokens at
  window 512 / stride 512 take about a second; stride 128 costs 4× more passes.
- **Memory.** Logits for one window are `window × V × 4 bytes` in fp32: 512 × 151,936 × 4 = 297 MiB — larger than the
  KV cache for that window (6 MiB). Long windows on big-vocabulary models are logits-bound; that is why llama.cpp and
  our code process one chunk at a time.
- **Sensitivity.** In 12.4 (measured), fp16 vs bf16 changes WikiText-2 PPL by 0.2 %, int8 by 0.05 %, NF4 by +9.6 %, and a q4_0 KV cache
  by 7× — PPL is a sensitive *relative* metric within one model family.

## 7. Experiments

1. Rerun with `--tokens 65536`. Does the window-512 PPL change? (It should change little: more text, same model.)
2. Add a window-4096 stride-1024 row. How much lower is PPL with long context, and how much slower?
3. Compute PPL on a shuffled version of the text (shuffle words). Predict the BPB before you run it.
4. Score the same text with the base model `Qwen/Qwen2.5-0.5B` (not instruct; ~1 GB download) and explain the
   difference: instruction tuning moves probability mass toward chat-style text.
5. Apply `chunked_second_half_nll` and compare it with `llama-perplexity -m qwen2.5-0.5b-instruct-fp16.gguf -f
   wikitext.txt -c 512 --chunks 40` (12.4 does this).

## 8. Common mistakes

- Comparing PPL of models with different tokenizers (or the same model with a different text preprocessing).
- Comparing PPL computed with different windows/strides/conventions (disjoint vs sliding vs llama.cpp halves).
- Computing log-softmax in bf16/fp16.
- Forgetting the shift: logits at position t predict token t+1.
- Evaluating an instruct model's PPL on raw text and concluding it is "worse" than its base model at the task.
- Reading a 0.5 % PPL change as meaningful without checking KL/flips and the run-to-run noise (with greedy and fixed
  inputs PPL is deterministic on one machine, but different kernels — e.g. llama.cpp vs Transformers — differ slightly).

## 9. Best practices

- Fix the text, the tokenizer, window, stride and convention; record them with the result.
- Use BPB to compare across tokenizers; PPL only within one tokenizer.
- Use PPL as a gate: if a quantized model's PPL is close to baseline, proceed to task metrics, KL and flips; if it
  explodes, something is broken.
- Prefer a held-out text from your own domain over WikiText-2 when deciding about deployment.

## 10. Knowledge checks

1. A model's training loss is 2.3 nats/token. What is its perplexity, and how many bits per token is that?
2. Tokenizer A uses 3.2 bytes/token, B 4.1 bytes/token; both models report BPB = 0.9. Which has the higher PPL?
3. Why does a smaller stride give a lower perplexity?
4. Why is the logits tensor a memory problem for perplexity on Qwen2.5 but not on GPT-2-sized vocabularies?
5. What does llama-perplexity score in each 512-token chunk, and why?
6. **Implementation:** add a `bits_per_byte(model, tok, text, window, stride)` helper to `evalkit.py` that returns
   BPB directly, with a unit test using the uniform model (BPB = ln V / ln 2 × tokens / bytes).

<details>
<summary>Answers</summary>

1. `PPL = e^2.3 = 9.97`; bits/token = 2.3 / 0.693 = 3.32.
2. bits/token = BPB × bytes/token: A = 2.88 (PPL = 2^2.88 = 7.4), B = 3.69 (PPL = 12.9). B has the higher PPL
   despite equal compression.
3. Each scored token sees more preceding context (at least window − stride tokens), so predictions are better.
4. Logits are `tokens × V × 4` bytes in fp32: V = 151,936 makes them ~3× GPT-2's (V = 50,257) for the same window,
   and larger than the model's KV cache by orders of magnitude.
5. Tokens n_ctx/2+1 … n_ctx−1 (255 of 512), so every scored token has at least 256 tokens of context; the first half
   of each chunk only provides context.
6. `nll, _ = sliding_window_nll(...)` then `return nll / math.log(2) / len(text.encode("utf-8"))`.

</details>

## References

- Hugging Face Transformers, *Perplexity of fixed-length models* (sliding-window method) — https://huggingface.co/docs/transformers/perplexity
- llama.cpp `tools/perplexity` (README and `perplexity.cpp`) — https://github.com/ggml-org/llama.cpp/tree/master/tools/perplexity
- Merity et al., *Pointer Sentinel Mixture Models* (WikiText), 2016 — https://arxiv.org/abs/1609.07843
- Gao et al., *The Pile* (bits-per-byte evaluation), 2020 — https://arxiv.org/abs/2101.00027
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019 — https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf

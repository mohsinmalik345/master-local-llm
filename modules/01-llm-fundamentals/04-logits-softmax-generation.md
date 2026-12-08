# Lesson 1.4 — Logits, softmax, autoregressive generation

> **Track notes:** `sampling.py`'s self-check is CPU-only. `logits_walkthrough.py` loads the model: NVIDIA → GPU
> bf16; Apple → `--device mps`; CPU → `--device cpu` (each greedy step takes ~0.1–0.3 s on a laptop CPU).
> **Prerequisites:** Lessons 1.1–1.3. **Effort:** 1.5–2 hours.

## 1. Learning objectives

After this lesson you can:

1. Explain what **logits** are and turn them into **probabilities** with **softmax**, by hand and in code.
2. Implement a **numerically stable** softmax and explain exactly when the naive formula overflows (fp32 and fp16).
3. Use **log-probabilities**, **entropy** and **temperature** to describe how confident a model is.
4. Write the **autoregressive generation loop** — next-token prediction, append, repeat — and stop it correctly at
   **EOS / stop tokens**.
5. Explain why the naive loop recomputes work quadratically, and what prefill, decode and the KV cache change.

## 2. Conceptual explanation

### 2.1 Logits

The last layer of an LLM (`lm_head`, Lesson 1.3) outputs one real number per vocabulary entry for each position:
the **logits**. A logit is an *unnormalised score*: higher means "more likely next", but logits can be any real
number (negative, larger than 1) and do not sum to anything in particular. For Qwen2.5-0.5B a logits vector has
151,936 entries; in the run below they range from −15.9 to +23.6.

Only *differences* between logits matter: adding the same constant to all of them changes nothing after softmax.

### 2.2 Softmax: scores → probabilities

**Softmax** converts a vector of logits into a probability distribution: exponentiate every entry (making all
values positive and stretching differences), then divide by the sum (so they add up to 1). A logit that is larger
by 1 gets `e ≈ 2.72` times the probability; larger by 3 → 20×; by 10 → 22,000×. That is why a distribution often
looks almost one-hot even though the top logits differ by only a few units.

### 2.3 Next-token prediction and the generation loop

**Next-token prediction** is the model's only skill: given tokens `x_1 … x_t`, produce `P(x_{t+1} | x_1 … x_t)`.
**Autoregressive generation** chains it:

```
ids = tokenize(prompt)
loop:
    logits = model(ids)[last position]       # [V]
    probs  = softmax(logits)                 # [V], sums to 1
    next   = choose(probs)                   # greedy argmax, or sample (Lesson 1.5)
    ids.append(next)
    if next is a stop token or len(new) == max_new_tokens: stop
return detokenize(new tokens)
```

### 2.4 Stopping: EOS and stop tokens

The model must be able to say "I am done". During instruction tuning every assistant reply ended with an
end-of-turn token, so the model learned to predict it when an answer is complete:

- **EOS** (end of sequence) — the token(s) listed as `eos_token_id` in `generation_config.json`. For
  Qwen2.5-0.5B-Instruct: `[151645, 151643]` = `<|im_end|>` (end of a chat turn) and `<|endoftext|>` (end of a
  document). Generation stops when *either* is produced.
- **Stop tokens / stop strings** — extra conditions you add (e.g. stop at `"\nUser:"`). Runtimes call these
  `stop`, `stop_strings` or `--reverse-prompt`; Module 9 compares them.
- **`max_new_tokens`** — the hard cap, always set it: a model that never emits EOS (wrong chat template, base model)
  would otherwise run until the context window is full.

The EOS token itself is normally *not* shown to the user (`skip_special_tokens=True` when decoding).

### 2.5 The full path from prompt to next token, revisited

```
text ─tokenizer→ IDs [T] ─embedding→ [T, D] ─24 blocks→ [T, D] ─norm, lm_head→ logits [T, V]
     ─take row T−1→ [V] ─(rep. penalty, temperature, top-k, top-p)→ [V] ─softmax→ probs [V]
     ─argmax or random draw→ next ID ─append→ … ─EOS→ detokenize → text
```

The bracketed processing step between logits and softmax is where *decoding strategies* act (Lesson 1.5). The rest
of this lesson treats the simplest choice, **greedy decoding** (always take the argmax).

## 3. Internal mechanics

### 3.1 What the naive loop costs

The loop above calls `model(ids)` on the *whole* sequence every step. At step *k* (prompt length P), the model
processes P + k positions although only the last one is new:

```
step 0: positions 1 … P        (P positions)        ← "prefill"
step 1: positions 1 … P+1      (P+1 positions; P of them recomputed, identical to before)
step k: positions 1 … P+k
```

Because the network is **causal** (position *t* only looks at positions ≤ *t*, Lesson 2.2), the intermediate
results for old positions never change when tokens are appended. Real engines therefore:

1. **Prefill**: run the whole prompt once, in parallel, and keep each layer's attention keys and values — the
   **KV cache** (Module 7).
2. **Decode**: for each new token run *one* position through the network, attending to the cached keys/values.

`model.generate()` does this by default; our hand-written loops in this module deliberately do not (simplicity
first), which is why Lesson 1.6 checks that both give identical tokens.

### 3.2 Where the probabilities are computed

Logits are produced in the model's dtype (bf16 on GPU) and Hugging Face converts them to fp32 before softmax and
sampling. Our code does the same (`.float()`). Section 4 shows why: Qwen's logits reach 23.6, and `e^23.6 ≈
1.8 × 10¹⁰` overflows fp16 (max 65,504).

## 4. Mathematics

**Softmax.** For logits `z ∈ ℝ^V` (V = vocabulary size):

```
softmax(z)_i = exp(z_i) / Σ_{j=1..V} exp(z_j)
```

Properties: every output is in (0, 1); outputs sum to 1; `softmax(z + c) = softmax(z)` for any constant `c`
(the `exp(c)` factor cancels); order is preserved (larger logit → larger probability).

**Worked example.** `z = [2.0, 1.0, 0.1]`:

```
exp:  e^2.0 = 7.389,  e^1.0 = 2.718,  e^0.1 = 1.105        sum = 11.212
p  =  [7.389, 2.718, 1.105] / 11.212 = [0.659, 0.242, 0.099]
```

**Numerical stability.** fp32 can represent numbers up to ~3.4 × 10³⁸, so `exp(z)` overflows to `inf` for
`z > 88.7`; in fp16 (max 65,504) already for `z > 11.09`. Then `inf / inf = nan`. Using the shift property with
`c = −max(z)`:

```
softmax(z)_i = exp(z_i − m) / Σ_j exp(z_j − m),    m = max_j z_j
```

The largest exponent is now `exp(0) = 1`; all others are ≤ 1. Nothing can overflow, and the sum is ≥ 1 so the
division is safe. Same example: `z − m = [0, −1, −1.9]` → `[1, 0.368, 0.150]`, sum 1.518 →
`[0.659, 0.242, 0.099]`, identical. For `z = [1000, 999, 998]`, naive softmax returns `[nan, nan, nan]` while the
stable one returns `[0.665, 0.245, 0.090]` (you will see both printed below).

**Log-probabilities.** Long products of probabilities underflow, so we work with logs:

```
log softmax(z)_i = z_i − logsumexp(z),     logsumexp(z) = m + log Σ_j exp(z_j − m)
```

The log-probability of a whole generated sequence is the *sum* of per-token log-probabilities (chain rule, Lesson
1.1). Training minimises the negative of this sum (cross-entropy).

**Entropy** measures how spread the distribution is: `H(p) = −Σ_i p_i ln p_i` (nats). `H = 0` for a one-hot
distribution; `H = ln V = 11.93` for uniform over Qwen's 151,936 entries. `exp(H)` is the "effective number of
choices".

**Temperature** (detailed in Lesson 1.5) divides logits before softmax: `p = softmax(z / T)`. `T < 1` exaggerates
differences (sharper), `T > 1` shrinks them (flatter), `T → 0` approaches argmax.

**Greedy decoding**: `next = argmax_i z_i` (softmax is monotonic, so argmax of logits = argmax of probabilities —
greedy never needs the softmax at all).

**Cost of the naive loop.** Generating N tokens after a P-token prompt processes
`Σ_{k=0..N−1} (P + k) = N·P + N(N−1)/2` positions; with a KV cache it processes `P + (N − 1)`. For P = 39, N = 24
(the Lesson 1.6 run): 1,212 vs 62 positions — 19.5× more work for the naive loop. (Positions processed is the right
unit for the linear-layer work; attention work grows even faster, Lesson 2.2.)

## 5. Practical implementation

### 5.1 Softmax and filters, checked against Hugging Face

[`code/sampling.py`](code/sampling.py) is the course's decoding library: `softmax`, `naive_softmax`,
`apply_repetition_penalty`, `top_k_filter`, `top_p_filter`, `process_logits`, `sample_next` and a generic
`generate` loop. Lesson 1.5 explains the filters; here we only need softmax. Its self-check compares our
filtered logits with transformers' own `LogitsProcessor` classes:

```bash
cd modules/01-llm-fundamentals/code && python sampling.py
```

Output on the reference machine:

```
kept tokens: ours=43 hf=43; same set=True; max |logit diff| on kept=0.00e+00
naive softmax of [1000, 999, 998]  = [nan, nan, nan]
stable softmax of [1000, 999, 998] = [0.6652, 0.2447, 0.09]
self-check against transformers logits processors: OK
```

### 5.2 Logits → probabilities → a greedy loop on Qwen

[`code/logits_walkthrough.py`](code/logits_walkthrough.py) applies the chat template, runs one forward pass,
prints statistics of the last position's logits, the top-10 tokens with logit / probability / log-probability,
the effect of temperature, and then runs a greedy loop (no KV cache) until EOS.

```bash
python tools/gpu_lock_run.py python modules/01-llm-fundamentals/code/logits_walkthrough.py
```

Output on the reference machine (CUDA, bf16):

```
prompt: 39 tokens (chat template applied)
logits: shape (151936,), min -15.88, max 23.62, mean -2.59
probabilities sum to 1.000000; entropy 0.480 nats (uniform over the vocab would be ln(151936) = 11.93)

rank      id token            logit     prob  log-prob
   0    6033 'Red'            23.62   0.9060    -0.099
   1   10331 'Blue'           20.75   0.0511    -2.974
   2   47699 'Yellow'         19.50   0.0146    -4.224
   3   19576 'Green'          18.75   0.0069    -4.974
   4   41969 'Orange'         18.25   0.0042    -5.474
   5   74513 'Purple'         18.00   0.0033    -5.724
   6   12203 'blue'           18.00   0.0033    -5.724
   7    1151 'red'            17.75   0.0025    -5.974
   8   14417 'Black'          17.62   0.0022    -6.099
   9   14075 'White'          16.75   0.0009    -6.974
tokens needed to cover 90% of the probability mass: 1

same logits, different temperatures (probability of the top 3 tokens):
  T=0.1  'Red':1.000  'Blue':0.000  'Yellow':0.000   entropy 0.00
  T=0.5  'Red':0.996  'Blue':0.003  'Yellow':0.000   entropy 0.03
  T=0.7  'Red':0.979  'Blue':0.016  'Yellow':0.003   entropy 0.12
  T=1.0  'Red':0.906  'Blue':0.051  'Yellow':0.015   entropy 0.48
  T=1.5  'Red':0.640  'Blue':0.094  'Yellow':0.041   entropy 2.15
  T=3.0  'Red':0.019  'Blue':0.007  'Yellow':0.005   entropy 10.69

greedy autoregressive loop (argmax, append, repeat) until EOS:
  step  0: seq_len  39 -> id   6033 'Red'          p=0.906
  step  1: seq_len  40 -> id 151645 '<|im_end|>'   p=0.866
  stop: generated EOS token '<|im_end|>' (id 151645)
answer: 'Red'  (0.15 s on cuda)
```

Reading it:

- **Logit gaps → probability ratios.** `Red` (23.62) vs `Blue` (20.75): gap 2.87, ratio `e^2.87 = 17.6`, and
  indeed 0.9060 / 0.0511 = 17.7. Log-probabilities are just `logit − logsumexp`: −0.099 = 23.62 − 23.72.
- **bf16 logits are quantized.** Notice logits like 18.00, 17.75, 17.62: bf16 keeps 8 significant bits (7 stored), so between 16 and 32
  it can only represent steps of 0.125. `Purple` and `blue` tie at 18.00. This is one reason Lesson 1.6 uses fp32
  when it needs bit-exact comparisons.
- **The distribution is confident** (entropy 0.48 nats, `exp(0.48) ≈ 1.6` effective choices). The *sum* of all
  probabilities outside the top 10 is still ~0.5 % — spread over 151,926 tokens.
- **Temperature reshapes, never reorders.** At T = 3.0 the entropy (10.69) approaches uniform (11.93) and `Red` falls
  to 1.9 %: sampling at high temperature draws mostly from the long tail of junk tokens. This is the mechanism
  behind the gibberish you will see at T = 1.5 in Lesson 1.5.
- **EOS works.** After "Red" the model predicts `<|im_end|>` with p = 0.866 and the loop stops. Two forward passes
  produced the answer.
- **Case and space variants compete**: `'Red'`, `'red'`, `'blue'` are distinct tokens (Lesson 1.2), so probability
  mass for "the same word" is split across several IDs.

## 6. Performance implications

- **Softmax over the vocabulary is cheap but not free**: ~3 operations per entry × 151,936 entries ≈ 0.5 MFLOP per
  token, vs ~1 GFLOP for the network — negligible at batch 1. Sorting for top-p (Lesson 1.5) is the more expensive
  sampling step; optimised runtimes fuse or approximate it.
- **Logits must be computed in fp32 when values are large.** fp16 overflows above logit 11.09 in a naive softmax;
  the max-subtraction trick avoids the overflow in any dtype, but fp32 is still used for accuracy of small
  probabilities.
- **Recomputation vs caching**: the naive loop does `N·P + N²/2` position-passes; the KV-cache loop `P + N`. For a
  2,000-token prompt and a 500-token answer: 1,125,000 vs 2,500 — 450× more linear-layer work. Never ship a
  generation loop without a KV cache (Module 7 builds one and measures its memory: for Qwen2.5-0.5B, 12 KiB per
  token in bf16).
- **Each step's latency is dominated by the forward pass**, not by sampling: in the run above, two forward passes
  of a 40-token sequence took 0.15 s including Python overhead.

## 7. Experiments

1. **Overflow by dtype.** In Python: `naive_softmax(torch.tensor([12.0, 0.0]).half())` (edit `naive_softmax` to
   skip `.float()`), then the same in fp32. *Expect* `nan` in fp16 (e¹² = 162,755 > 65,504) and correct values in
   fp32.
2. **Uncertain prompts.** Run `logits_walkthrough.py --question "Write a word."` and `--question "What is 7*8?"`.
   *Record* entropy and "tokens to cover 90 %". *Expect* high entropy for open-ended prompts, near zero for factual
   ones — which is exactly when sampling strategies (Lesson 1.5) matter.
3. **Trailing space** (from Lesson 1.2): compare the top-5 next tokens for the raw (non-chat) prompts
   `"The capital of France is"` and `"The capital of France is "`. *Expect* the second to put much less mass on
   `" Paris"` (the model must now produce `"Paris"` without the leading space).
4. **Time the naive loop.** Increase `--max-new-tokens` to 200 with a prompt that elicits a long answer and time
   it; compare with `hello_llm.py` (which uses `generate()` and a KV cache) at the same length.

## 8. Common mistakes

- **Applying softmax over the wrong axis** (e.g. over positions instead of the vocabulary). The vocabulary is the
  last axis: `softmax(logits, dim=-1)`.
- **Naive softmax in fp16/bf16** → `nan` or badly rounded probabilities.
- **Applying softmax twice** (e.g. to already-normalised probabilities) — it flattens the distribution.
- **Not stopping on all EOS IDs.** Qwen has two; checking only `tokenizer.eos_token_id` (151645) misses
  `<|endoftext|>`. Use `generation_config.eos_token_id`.
- **Forgetting `max_new_tokens`**, or confusing it with `max_length` (which includes the prompt).
- **Comparing logits across models or prompts** as if they were calibrated; compare probabilities or
  log-probabilities.

## 9. Best practices

- Always compute probabilities with a library softmax (`torch.softmax`, `log_softmax`) on fp32 logits.
- Work in log space for sequence scores; sum log-probabilities instead of multiplying probabilities.
- Read EOS IDs from `generation_config`, set `max_new_tokens`, and strip special tokens when displaying output.
- Log entropy or top-token probability when debugging generation quality: it tells you whether the model is
  uncertain (sampling matters) or confidently wrong (sampling will not fix it).

## 10. Knowledge checks

1. Compute softmax of `[3, 1, 0]` by hand (3 decimals).
2. Two tokens have logits 20.0 and 15.0. What is the ratio of their probabilities?
3. Why does subtracting the maximum logit not change the softmax result? Why does it prevent overflow?
4. Why can greedy decoding skip the softmax entirely?
5. The model's entropy at some step is 2.3 nats. Roughly how many tokens is it effectively choosing between?
6. With a 1,000-token prompt and 100 generated tokens, how many position-passes does the naive loop perform, and
   how many with a KV cache?
7. *Implementation:* write `sequence_logprob(model, prompt_ids, answer_ids)` that returns the total log-probability
   of an answer given a prompt using **one** forward pass (hint: logits at positions `P−1 … P+N−2` predict the N
   answer tokens).
8. *Implementation:* modify the greedy loop in `logits_walkthrough.py` to stop on a stop *string* (e.g. `"."`)
   by decoding the generated tokens after each step.

<details>
<summary>Answers</summary>

1. `e³ = 20.086, e¹ = 2.718, e⁰ = 1`; sum 23.804 → `[0.844, 0.114, 0.042]`.
2. `e^(20−15) = e⁵ ≈ 148.4`.
3. `exp(z_i − m) = exp(z_i)·exp(−m)`; the factor `exp(−m)` appears in numerator and denominator and cancels. After
   the shift the largest exponent is `exp(0) = 1` and all others are ≤ 1, so nothing overflows; the denominator is
   ≥ 1, so no division by ~0.
4. Softmax is strictly increasing in each logit, so the argmax of the logits is the argmax of the probabilities.
5. `exp(2.3) ≈ 10` tokens.
6. Naive: `Σ_{k=0..99} (1000 + k) = 100·1000 + 4950 = 104,950`. Cached: `1000 + 99 = 1,099` (prefill 1,000, then
   99 single-position steps after the first token).
7. `ids = cat(prompt, answer)`; `lp = log_softmax(model(ids).logits[0].float(), -1)`; positions
   `P−1 … P+N−2` predict `answer[0 … N−1]`: `lp[P-1:P+N-1].gather(-1, answer[:, None]).sum()`.
8. After appending, `text = tok.decode(seq[0, P:])`; `if "." in text: break`. Note a stop string can be split across
   tokens or be part of a larger token (`".\n"`), which is why runtimes check decoded text, not IDs.
</details>

## References

- Goodfellow, Bengio, Courville (2016). *Deep Learning*, §4.1 (overflow/underflow, stable softmax) and §6.2.2. https://www.deeplearningbook.org/
- Hugging Face, *Generation strategies* and `GenerationConfig` documentation. https://huggingface.co/docs/transformers/generation_strategies
- PyTorch documentation, `torch.softmax`, `torch.log_softmax`, `torch.logsumexp`. https://pytorch.org/docs/stable/torch.html
- IEEE 754 half precision limits (max 65,504): see Module 4 and https://en.wikipedia.org/wiki/Half-precision_floating-point_format
- Kwon et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention* (prefill/decode and KV cache in serving). https://arxiv.org/abs/2309.06180

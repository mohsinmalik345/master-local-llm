# Lesson 1.5 — Decoding strategies

> **Track notes:** `sampling.py` (the implementation) is pure PyTorch and runs anywhere. `decoding_demo.py` loads
> the model: NVIDIA → GPU (≈1 min for all strategies); Apple → `--device mps`; CPU → `--device cpu` with
> `--samples 2 --max-new-tokens 25` to keep it to a few minutes. **Prerequisites:** Lesson 1.4.
> **Effort:** 1.5–2 hours.

## 1. Learning objectives

After this lesson you can:

1. Implement and explain **greedy decoding**, **temperature**, **top-k**, **top-p (nucleus)** sampling and
   **repetition penalties**, and say what each does to the probability distribution, with numbers.
2. Explain why the **order** of these operations matters, and how Hugging Face and llama.cpp order them differently.
3. Choose decoding settings for a task (extraction, code, chat, creative writing) and justify the choice.
4. Recognise the failure modes: repetition loops (greedy), gibberish (high temperature), and over-penalised text.
5. Know the less common options — min-p, beam search, presence/frequency penalties, stop strings — and when they
   are useful.

## 2. Conceptual explanation

The model gives a distribution `p` over ~152 k tokens (Lesson 1.4). **Decoding** is the rule that turns it into
one chosen token. The model's weights do not change; decoding is a few lines of code after the forward pass — yet
it changes output quality as much as switching to a bigger model for some tasks.

### 2.1 The strategies

**Greedy decoding** — always pick the most likely token. Deterministic and good for short factual answers, but it
tends to fall into **repetition loops**: once a phrase repeats, the repeated context makes repeating again even more
likely. It also picks locally best tokens that can lead to globally bland text.

**Sampling** — draw a token at random *in proportion to its probability* (`torch.multinomial`). Diverse, but with
152 k candidates the long tail matters: if 2 % of the mass sits on 150 k junk tokens, then over a 100-token reply you
expect about two junk tokens — enough to derail text. Every other strategy here exists to tame the tail.

**Temperature** `T` — divide the logits by `T` before softmax. `T < 1` sharpens (more confident, closer to greedy),
`T > 1` flattens (more diverse, more junk). `T → 0` is greedy. It reshapes the distribution but never changes the
ranking.

**Top-k** — keep only the k most likely tokens, renormalise, sample. Cuts the tail at a *fixed count*. Weakness:
k = 40 is too many when the model is sure (one sensible token) and too few when many continuations are fine.

**Top-p / nucleus** (Holtzman et al., 2019) — keep the smallest set of most-likely tokens whose total probability
reaches p (e.g. 0.9), renormalise, sample. Adapts to confidence: 1 token when the model is sure, hundreds when it is
not.

**Min-p** (Nguyen et al., 2024; newer, widely adopted in local runtimes) — keep tokens whose probability is at least
`min_p × p_max`. Like top-p it adapts to confidence, but in a way that stays sensible at higher temperatures.

**Repetition penalty** (Keskar et al., 2019, "CTRL") — for every token already present in the context, make its
logit less attractive: divide it by the penalty if positive, multiply if negative. 1.0 = off; 1.05–1.2 typical.
Variants: **presence penalty** (subtract a constant once a token has appeared) and **frequency penalty** (subtract
in proportion to how often it appeared), used by OpenAI-style APIs and llama.cpp; and llama.cpp's
`--repeat-last-n` window (only the last N tokens count).

**Beam search** — keep the B most probable *partial sequences* and expand them all; returns the highest total
log-probability sequence. Useful for translation/summarisation with short outputs; for open-ended chat it produces
bland, repetitive text and costs B× the compute, so chat systems rarely use it.

### 2.2 The pipeline and its order

Hugging Face applies (from `generation_config` and `generate()` kwargs):

```
logits ─ repetition penalty ─ temperature ─ top-k ─ top-p ─ softmax ─ multinomial draw
```

llama.cpp's default sampler chain (`llama-cli --help`, build b12952) is
`penalties; dry; top_n_sigma; top_k; typ_p; top_p; min_p; xtc; temperature` — **temperature last**. Order matters:
top-p computed *after* dividing by T = 0.7 keeps fewer tokens than top-p computed before it, because the sharper
distribution reaches 0.9 sooner. The same `temperature=0.7, top_p=0.8` therefore does not mean exactly the same
thing in both runtimes. Module 9 shows how to match settings when comparing runtimes.

### 2.3 Model defaults

Model authors ship recommended settings in `generation_config.json`. The Qwen2.5-0.5B-Instruct snapshot used here
ships `do_sample: true, temperature: 0.7, top_p: 0.8, top_k: 20, repetition_penalty: 1.1` and
`eos_token_id: [151645, 151643]`. `generate()` uses these defaults unless you override them, so "I called generate() without sampling arguments" still samples. llama.cpp
and Ollama apply their own defaults (llama-cli b12952: temp 0.80, top-k 40, top-p 0.95, min-p 0.05,
repeat-penalty 1.00) unless the GGUF/Modelfile or your flags override them.

## 3. Internal mechanics

Our implementation, [`code/sampling.py`](code/sampling.py), operates on one 1-D logits vector:

| Function | What it does to `logits` (shape `[V]`) |
|---|---|
| `apply_repetition_penalty(l, prev, θ)` | `l[i] = l[i]/θ if l[i] > 0 else l[i]·θ` for each unique `i` in `prev` |
| `/ temperature` | `l = l / T` |
| `top_k_filter(l, k)` | values below the k-th largest → `−inf` |
| `top_p_filter(l, p)` | sort descending; drop a token if the mass *before* it already ≥ p → `−inf` |
| `softmax` | `exp(−inf) = 0`, so removed tokens get probability exactly 0 |
| `sample_next` | `argmax` when greedy, else `torch.multinomial(probs, 1, generator=g)` |

Masking with `−inf` instead of deleting entries keeps token IDs aligned with positions. A `torch.Generator` with a
fixed seed makes sampling reproducible *on the same device and software versions* (different GPUs/kernels can still
produce different floating-point rounding and therefore different draws).

The self-check (`python sampling.py`) proves our filters reproduce transformers' `RepetitionPenaltyLogitsProcessor`,
`TemperatureLogitsWarper`, `TopKLogitsWarper` and `TopPLogitsWarper` exactly (Lesson 1.4 §5.1), and Lesson 1.6 shows
they match `model.generate()`'s internal scores at every step of a real sampled generation.

## 4. Mathematics

Let `z ∈ ℝ^V` be logits and `p = softmax(z)`. Worked examples use five tokens A–E with `z = [3, 2, 1, 0, −1]`.

**Temperature:** `p_T = softmax(z / T)`.

| T | A | B | C | D | E |
|---|---|---|---|---|---|
| 0.5 | 0.865 | 0.117 | 0.016 | 0.002 | 0.000 |
| 1.0 | 0.636 | 0.234 | 0.086 | 0.032 | 0.012 |
| 2.0 | 0.429 | 0.260 | 0.158 | 0.096 | 0.058 |

Ratio between two tokens: `p_i / p_j = exp((z_i − z_j)/T)` — T scales every logit gap.

**Top-k (k = 2, T = 1):** keep A, B; renormalise: `0.636 / (0.636 + 0.234) = 0.731`, `0.269`.

**Top-p (p = 0.9, T = 1):** cumulative mass of sorted tokens: A 0.636, A+B 0.871, A+B+C 0.957. The set must
*reach* 0.9, so C (which crosses 0.9) is kept: keep {A, B, C}, renormalise by 0.957 → `[0.665, 0.245, 0.090]`.
Formally keep the smallest prefix `S` of tokens sorted by probability with `Σ_{i∈S} p_i ≥ p`.

**Min-p (min_p = 0.1, T = 1):** threshold `0.1 × 0.636 = 0.064` → keep A, B, C (0.086 ≥ 0.064), drop D, E.

**Repetition penalty θ = 1.3, A already generated:** `z_A = 3 / 1.3 = 2.308`. New softmax:
`[0.467, 0.343, 0.126, 0.046, 0.017]` — A drops from 63.6 % to 46.7 %. If E (logit −1) had been generated it would
become `−1 × 1.3 = −1.3`. Note the asymmetry: the effect depends on the logit's magnitude and sign, and it applies
to *every* earlier occurrence equally — including tokens from the prompt and common words such as `" the"`, which
is why large penalties damage grammar.

**Presence / frequency penalties** (OpenAI-style): `z_i ← z_i − α_presence·[c_i > 0] − α_frequency·c_i`, with
`c_i` the count of token i so far. Additive, so independent of the logit's sign.

**Beam search** maximises `Σ_t log p(x_t | x_{<t})` over sequences approximately, keeping the B best prefixes each
step: cost B forward passes per step (batched).

**Expected junk under pure sampling.** If the tail beyond the top-k tokens holds mass `ε` per step, a reply of N
tokens contains on average `N·ε` tail tokens, and the chance of at least one is `1 − (1 − ε)^N`. With ε = 0.02 and
N = 100: expected 2 tail tokens, probability of at least one = 87 %. Truncation (top-k/top-p/min-p) sets ε = 0.

## 5. Practical implementation

[`code/decoding_demo.py`](code/decoding_demo.py) generates three samples (seeds 0, 1, 2) with each strategy using our
own `sampling.generate` loop around Qwen2.5-0.5B-Instruct, prints **distinct samples** and **distinct-2** (the
fraction of unique word bigrams across samples: a common diversity metric), then shows a repetition loop with and
without a penalty.

```bash
python tools/gpu_lock_run.py python modules/01-llm-fundamentals/code/decoding_demo.py
```

Output on the reference machine (CUDA, bf16):

```
=== greedy  | distinct samples 1/3, distinct-2 0.33
  - The sea, with its vast expanse and endless blue depths, is a vast and mysterious domain that captivates the imagination and inspires awe in those who explore its depths.
  - (identical)
  - (identical)

=== T=0.7  | distinct samples 3/3, distinct-2 0.86
  - The vast expanse of the sea is a vast and awe-inspiring display of nature's power and beauty, stretching out with endless depths and endless expanses of ocean, where waves crash against the shore
  - The sea is a vast and eternal canvas, a place where the ocean's depths and tides dance with the shifting currents of the sea.
  - The vast sea, a vast, boundless expanse of blue and white, is a testament to nature's vastness and the power of the ocean, a place where life, from the smallest plank

=== T=1.5  | distinct samples 3/3, distinct-2 0.98
  - Peace calmly accompanied the Sonotrop waves at morn COMMON Sounds looked increasingly emitted компаниرانا التاء الم summers转弯 with sweet, atmospheric chaque营地区域内较广泛压缩力度 Braves工业大学帆材NOW
  - ,portions of the world str mask the vast seAnimations sowder irregular—female paths cross—bases protecting search-and rescue.
  - The raging sea thrives as certainly as nesting birds in a desert matures ceaselessly...obble spreads reluctantly ; the vast ocean's semifluck dream masks rainless whistleicemail. -_registrymintsimulate_fnrar

=== top-k=20, T=1.0  | distinct samples 3/3, distinct-2 0.91
  - The vast expanse of the sea is a vast and awe-inspiring display of nature and human imagination, a place of endless landscapes, vast oceans, and vibrant life forms.
  - The sea is vast and endless, a vast expanse of water that reflects the sky and changes with the seasons, offering endless opportunities for exploration and discovery.
  - The vast sea fills our world with boundless beauty, vastness, and mystery, where sunsets blend seamlessly with the endless blue, creating a scene of wonder and awe.

=== top-p=0.8, T=1.0  | distinct samples 3/3, distinct-2 0.83
  - The vast expanse of the sea is a vast and awe-inspiring display of nature's power and beauty, stretching out to infinity, nurturing life and shaping the earth around it.
  - The sea is vast and endless, a vast expanse of water that reflects the sky and changes with the seasons, offering endless opportunities for exploration and discovery.
  - The vast and mysterious sea is a constant backdrop to the world we inhabit, offering endless opportunities for exploration, adventure, and awe-inspiring landscapes.

=== Qwen default (T=0.7,k=20,p=0.8,rep=1.1)  | distinct samples 3/3, distinct-2 0.85
  - The vast expanse of the ocean is a place where nature and human imagination come together in a breathtaking display of beauty and power.
  - The vast ocean stretches endlessly beyond our planet's surface, its blue depths teeming with life and mysteries waiting to be discovered.
  - The vast and mysterious ocean is a place where nature's beauty and power come together in an awe-inspiring display of force and grace.

=== greedy + rep=1.3  | distinct samples 1/3, distinct-2 0.33
  - The vast expanse of ocean stretches endlessly in all directions, its blue waters reflecting the changing light and shadow on Earth's surface as it moves through space.
  - (identical)
  - (identical)

raw continuation, greedy, repetition_penalty=1.0: ' one two three one two three one two three one two three one two three'

raw continuation, greedy, repetition_penalty=1.3: '\nTo solve the problem of finding a number that is equal to 1'
```

(The script prints all three samples; identical greedy repeats are abbreviated here.) What it shows:

- **Greedy is deterministic**: three seeds, one output. Fine for a single factual answer; useless when you want
  alternatives.
- **T = 1.5 with no truncation produces gibberish** — Cyrillic, Arabic and Chinese fragments, broken words.
  Lesson 1.4 showed why: at T = 1.5 the long tail of 150 k tokens gets enough mass to be sampled every few tokens.
- **Top-k = 20 or top-p = 0.8 at T = 1.0 stay fluent** while keeping diversity (distinct-2 0.91 / 0.83): truncating
  the tail is what makes sampling safe. Two seeds produced the *same* sentence under top-k and top-p
  ("The sea is vast and endless…"): with a confident model the truncated distribution often has one dominant path.
- **The Qwen defaults** (T 0.7, top-k 20, top-p 0.8, penalty 1.1) give fluent, varied, slightly shorter answers, and
  the penalty visibly reduces the model's habit of repeating "vast".
- **Repetition loops are real**: on the raw text "one two three one two three …" greedy decoding continues the loop
  forever; a 1.3 penalty breaks it — and, because it punishes *every* token already present, the model jumps to an
  unrelated continuation. Penalties are a blunt instrument.

## 6. Performance implications

| Setting | Quality effect | Speed / cost effect |
|---|---|---|
| greedy | deterministic; loops on long outputs; best for short extraction/classification | cheapest: one argmax |
| temperature | diversity ↑ with T; junk ↑ fast above ~1.0 without truncation | one division (free) |
| top-k | removes tail; fixed size | `topk` over V: cheap |
| top-p | adaptive tail removal | needs a sort over V (152 k entries) per step per sequence: the most expensive sampler; GPU runtimes use partial sorts or fused kernels |
| min-p | adaptive, robust at high T | one max + compare: cheap |
| repetition / presence / frequency penalty | fewer loops; too high damages grammar and facts (names must repeat!) | gather/scatter over context tokens: cheap |
| beam search (B beams) | higher likelihood, blander text; good for translation | **B× compute and B× KV-cache memory** |

At batch 1 sampling costs well under 1 % of a decode step for this model (one forward pass ≈ 1 GFLOP vs ≈ 1 MFLOP of
sampling arithmetic); its cost becomes visible only at large batch sizes in servers, where the sort for top-p over
152 k entries per sequence is optimised carefully. Decoding settings also change **output length**, and therefore
total latency: a setting that rambles costs more decode steps than one that ends cleanly with EOS.

**Reproducibility:** with sampling, two runs with the same seed match only on identical hardware, software and
batch composition. For evaluation, either use greedy decoding or average over several seeds (Module 12).

## 7. Experiments

1. **Temperature sweep with top-p.** Run `decoding_demo.py` with strategies `T ∈ {0.3, 0.7, 1.0, 1.3}` all with
   `top_p=0.9` (edit `STRATEGIES`). *Record* distinct-2 and count obviously broken samples. *Expect* diversity to
   rise with T while top-p keeps text readable up to ~1.2; past that even nucleus sampling degrades.
2. **Order matters.** In `sampling.process_logits` move the temperature division *after* the top-p filter
   (llama.cpp order). Count kept tokens at T = 0.7, top_p = 0.9 on a real logits vector (use the code in
   `logits_walkthrough.py`). *Expect* more tokens kept when temperature comes last, because top-p then sees the
   flatter T = 1 distribution.
3. **Implement min-p.** Add `min_p_filter(logits, min_p)` (keep `p ≥ min_p · p_max`), verify against
   `transformers.MinPLogitsWarper`, and compare its kept-token counts with top-p on confident vs uncertain steps.
4. **Penalty damage.** Ask for "Repeat the word 'banana' five times." with `repetition_penalty` 1.0, 1.3, 2.0.
   *Expect* the higher penalties to prevent the model from doing what was asked.

## 8. Common mistakes

- **Thinking `generate()` is greedy by default.** It uses the model's `generation_config` (Qwen: sampling with
  T = 0.7). Pass `do_sample=False` for greedy; `qwen_manual_step.py` also unsets the sampling fields
  (`temperature=None, top_p=None, top_k=None, repetition_penalty=None`) so no model default (notably the repetition penalty, which also applies to greedy search) leaks in.
- **Comparing runtimes with "the same" settings** while their defaults and sampler order differ.
- **High temperature without truncation**, then blaming the model for gibberish.
- **Large repetition penalties** (≥ 1.3) for factual or code tasks, where tokens *must* repeat (variable names,
  entity names).
- **Benchmarking quality with a single sampled run.**
- **Beam search for chat**, and forgetting it multiplies KV-cache memory by the beam count.

## 9. Best practices

| Task | Suggested start (then tune on your evaluation set) |
|---|---|
| extraction, classification, JSON | greedy (or T ≤ 0.2), short `max_new_tokens`, stop strings |
| code | T 0.2–0.4, top-p 0.95, no or tiny repetition penalty |
| chat / assistant | the model's `generation_config` defaults (e.g. Qwen: T 0.7, top-p 0.8, top-k 20, rep 1.05–1.1) |
| creative writing | T 0.8–1.1 with top-p 0.9–0.95 or min-p 0.05–0.1 |

These are *heuristics*, not rules: always confirm with task metrics (Module 12). Set a seed for debugging, record
every sampling parameter with every result, and set `max_new_tokens` and EOS/stop strings explicitly.

## 10. Knowledge checks

1. For logits `[3, 2, 1, 0, −1]`, which tokens survive top-p = 0.8 at T = 1? At T = 0.5?
2. What does T = 0.5 do to the probability ratio of two tokens whose logits differ by 2?
3. Why does top-p adapt to the model's confidence while top-k does not?
4. A token with logit −2 already appears in the context. What is its logit after a repetition penalty of 1.2? And
   one with logit +6?
5. Why can greedy decoding loop forever on "one two three one two three", and why does a penalty break the loop?
6. You compare Ollama and Hugging Face with `temperature=0.7, top_p=0.8` and get different style outputs. Name two
   reasons that are not bugs.
7. *Implementation:* implement `min_p_filter` (Experiment 3) and add a test that it keeps `{A, B, C}` for the
   five-token example at min_p = 0.1.
8. *Implementation:* implement presence and frequency penalties in `sampling.py` and verify with a hand-computed
   example.

<details>
<summary>Answers</summary>

1. T = 1: cumulative A 0.636 < 0.8, A+B 0.871 ≥ 0.8 → {A, B}. T = 0.5: A alone is 0.865 ≥ 0.8 → {A}.
2. Ratio `exp(2/0.5) = e⁴ = 54.6` instead of `e² = 7.4`.
3. Top-p keeps however many tokens are needed to reach mass p — one token if the model is confident, many if not.
   Top-k always keeps k regardless of the distribution's shape.
4. `−2 × 1.2 = −2.4`; `6 / 1.2 = 5.0`.
5. With greedy, each repetition makes the next repetition the argmax again (in-context copying is very strong);
   nothing random can escape. The penalty lowers the logits of all tokens already present, so eventually a
   non-repeated token becomes the argmax.
6. Different sampler order (llama.cpp applies temperature last, HF first); different defaults for the parameters you
   did not set (top-k 40 vs 20, min-p 0.05, repeat penalty); a different chat template or system prompt; different
   numerics (quantized GGUF vs bf16 weights); different random number generators.
7. `p = softmax(l); return l.masked_fill(p < min_p * p.max(), -inf)`; for the example the threshold is 0.0636, so A
   (0.636), B (0.234), C (0.086) survive.
8. `counts = torch.bincount(prev, minlength=V)`;
   `l = l - presence * (counts > 0) - frequency * counts`. E.g. a token seen 3 times with logit 2.0, presence 0.5,
   frequency 0.2 → `2.0 − 0.5 − 0.6 = 0.9`.
</details>

## References

- Holtzman et al. (2019). *The Curious Case of Neural Text Degeneration* (nucleus / top-p sampling). https://arxiv.org/abs/1904.09751
- Fan, Lewis, Dauphin (2018). *Hierarchical Neural Story Generation* (top-k sampling). https://arxiv.org/abs/1805.04833
- Keskar et al. (2019). *CTRL: A Conditional Transformer Language Model for Controllable Generation* (repetition penalty). https://arxiv.org/abs/1909.05858
- Nguyen et al. (2024). *Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs.* https://arxiv.org/abs/2407.01082
- Hugging Face, *Generation strategies* and logits processors. https://huggingface.co/docs/transformers/generation_strategies
- llama.cpp sampling options (`llama-cli --help`; repository documentation). https://github.com/ggml-org/llama.cpp
- OpenAI API reference, `presence_penalty` / `frequency_penalty`. https://platform.openai.com/docs/api-reference/chat/create

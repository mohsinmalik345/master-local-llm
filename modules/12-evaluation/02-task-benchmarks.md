# Lesson 12.2 — Task benchmarks

> **Track notes:** The scoring functions (`evalkit.py`) are pure Python and run anywhere. `benchmarks_demo.py`
> loads Qwen2.5-0.5B-Instruct and expects a CUDA GPU (it would take ~30 minutes on CPU; Apple users can change
> `device_map` to `mps`). lm-evaluation-harness runs on CUDA, CPU and MPS. **Prerequisites:** 12.1.
> **Effort:** 3–4 h.

## 1. Learning objectives

1. Implement **exact match** and **token F1** (SQuAD normalisation) and say when each is appropriate.
2. Implement **log-likelihood multiple-choice scoring** (the way lm-evaluation-harness scores MMLU) and contrast it with
   generative letter answering; explain why the same model gets different "MMLU scores".
3. Implement **GSM8K answer extraction** (strict vs flexible) and explain why extraction rules move scores.
4. Know what knowledge (MMLU and successors), maths (GSM8K, MATH), instruction-following (IFEval), multilingual and
   long-context (needle-in-a-haystack, RULER) benchmarks measure, and their known weaknesses (contamination,
   saturation, format sensitivity).
5. Build a small **needle-in-a-haystack** test and a mini **IFEval**, and think about **hallucination** assessment.
6. Run **lm-evaluation-harness** on a limited task subset and read its output.

## 2. Conceptual explanation

### 2.1 Task-specific evaluation first

The best benchmark is your own task: a few hundred real inputs with answers a program can check (Module 11's triage
set is an example: strict JSON exact match plus per-field accuracy). Public benchmarks are a *proxy* used to shortlist
models and detect regressions. Every benchmark score is a function of (model, dataset, prompt format, few-shot
examples, scoring rule, answer extraction, decoding) — change any of them and the number moves.

### 2.2 Scoring rules

- **Exact match (EM):** prediction equals reference after normalisation (lowercase, strip punctuation and articles,
  collapse whitespace). All-or-nothing; right for short factual answers, labels, numbers.
- **Token F1:** harmonic mean of token-level precision and recall between prediction and reference (bag of words).
  Gives partial credit for "the Eiffel Tower in Paris" vs "Eiffel Tower". Used by SQuAD-style extractive QA.
- **Log-likelihood multiple choice:** do not generate at all. For each option, compute `log p(option | question)`
  and pick the highest. Robust to formatting failures (the model never has to "say" a letter), cheap (one forward pass
  per option), and the standard for MMLU, HellaSwag, ARC in lm-evaluation-harness. Variants: raw sum (`acc`),
  length-normalised (`acc_norm`, normalised by the option's character length in the harness; `acc_bytes` uses UTF-8 bytes).
- **Generative + extraction:** let the model answer freely, then parse the answer (a letter, the last number, the
  content of `\boxed{}`). Closer to real use; sensitive to the extraction regex.
- **Programmatic checkers:** IFEval-style verifiable constraints ("no commas", "exactly 3 bullet points").
- **Judges / humans:** for open-ended quality (lesson 12.3).

### 2.3 The benchmark landscape (what each measures, what it misses)

| Benchmark | Measures | Format | Known issues |
|---|---|---|---|
| **MMLU** (Hendrycks et al., 2020) | knowledge across 57 subjects | 4-option MC, 14,042 test questions | saturated at the top; some wrong labels; contamination; format sensitivity |
| MMLU-Pro (Wang et al., 2024) | harder knowledge + reasoning | 10-option MC | fewer guessable answers |
| ARC, HellaSwag, Winogrande | science QA, commonsense completion | MC | largely saturated by large models |
| **GSM8K** (Cobbe et al., 2021) | grade-school maths word problems | free-form number, 1,319 test | saturated by frontier models; answer extraction matters |
| MATH (Hendrycks et al., 2021) | competition maths | free-form, `\boxed{}` | equivalence checking is hard |
| **IFEval** (Zhou et al., 2023) | following verifiable instructions | ~500 prompts, 25 instruction types | only *verifiable* constraints |
| MGSM, Global-MMLU, FLORES | multilingual reasoning/knowledge/translation | translated benchmarks | translation artefacts; tokenizer disadvantages for some scripts |
| **Needle-in-a-haystack**, RULER, LongBench | long-context retrieval and reasoning | synthetic / real long inputs | NIAH is easy; passing it does not mean using long context well |
| TruthfulQA, SimpleQA, HaluEval | hallucination / factuality | MC or short answer | narrow; judge-dependent for free-form |

**Contamination:** if benchmark questions appeared in pretraining data, scores measure memorisation. **Saturation:**
when top models all score 90 %+, the benchmark no longer separates them. **Format sensitivity:** small models in
particular change by many points between log-likelihood and generative scoring, or between prompt templates — the
demo below shows this directly.

### 2.4 Multilingual, long-context and hallucination evaluation

- **Multilingual.** Scores drop for languages under-represented in pretraining; tokenizers fragment non-Latin scripts
  into more tokens (12.1), which also shrinks effective context and raises cost. Evaluate in the languages you serve,
  with native-written (not machine-translated) test items where possible.
- **Long context.** NIAH hides a fact ("the passcode is 73190") at a chosen depth of a long filler text and asks for
  it. It tests retrieval, not reasoning over the whole context; RULER adds multi-needle, aggregation and multi-hop
  tasks. Quantized KV caches and RoPE-scaling tricks can fail first at long lengths, so test at your deployed context.
- **Hallucination.** There is no single metric. Practical approaches: closed-book short-answer QA with exact match
  (SimpleQA-style), *abstention-aware* scoring (reward "I don't know" over a wrong answer), checking generated claims
  against provided documents in RAG settings (faithfulness), and adversarial questions (TruthfulQA). Always separate
  "wrong" from "refused".

## 3. Internal mechanics

### 3.1 Log-likelihood MC scoring, step by step

For a question context `c` and options `o₁…o₄`:

```
for each option o_k:
    ids = tokenize(c + o_k)                 # e.g. "...Answer:" + " B"
    run one forward pass, take log-softmax
    score_k = Σ_{t in option tokens} log p(token_t | everything before it)
prediction = argmax_k score_k
```

The context tokens must be a prefix of the joint tokenization (true for " A"…" D" after "Answer:"; check it for
arbitrary option text, because BPE can merge across the boundary). MMLU in lm-evaluation-harness uses the letters
" A"…" D" as continuations after a prompt listing the options — the model only ranks four single tokens.

### 3.2 Answer extraction for GSM8K

GSM8K references end with `#### 18`. Model outputs are free text. lm-evaluation-harness reports two filters:
*strict-match* (the answer must follow the expected format) and *flexible-extract* (take the last number in the
response). Our `extract_last_number` prefers explicit markers (`####`, `\boxed{}`, "the answer is") and falls back to
the last number, normalising commas, `$` and trailing periods (`1,234.` → `1234`).

### 3.3 lm-evaluation-harness

The harness (EleutherAI) packages hundreds of tasks as YAML configs: dataset, prompt template, few-shot settings,
metric and filters. Its `hf` model backend calls Transformers; `vllm`, `local-completions` (any OpenAI-compatible
server, e.g. llama-server) and others exist. `--limit N` evaluates only the first N items per task — useful for smoke
tests, **never** for reporting.

## 4. Mathematics

**Token F1.** With `P` = predicted tokens and `G` = gold tokens (multisets after normalisation),
`common = |P ∩ G|`, `precision = common/|P|`, `recall = common/|G|`, `F1 = 2·precision·recall/(precision+recall)`.
Example: pred "the cat sat" → `[cat, sat]` (article removed); gold "cat sat down" → `[cat, sat, down]`;
common = 2, precision = 1, recall = 2/3, F1 = 0.8 (a unit test in `tests/test_eval.py`).

**Log-likelihood choice.** Score `s_k = Σ_t log p(o_{k,t} | c, o_{k,<t})`. The sum penalises long options (more
negative terms); the per-token mean `s_k/|o_k|` removes the length effect but over-rewards options with one very
likely token. The harness's `acc_norm` divides by the option's *character* length (`acc_bytes` by its UTF-8 byte length); both are tokenizer-independent.

**Chance level.** 4-option MC: 25 %. A 0.5B model at 45 % on 100 items has a Wilson 95 % CI of roughly ±10 points:
benchmark differences between small models on ~100 items are mostly noise (12.3).

## 5. Practical implementation

[`code/benchmarks_demo.py`](code/benchmarks_demo.py) implements four mini-benchmarks on Qwen2.5-0.5B-Instruct
(bf16, greedy) using `evalkit.py`:

```python
def mc_loglik(model, tok, context, choices, device="cuda"):
    ctx_ids = tok(context, add_special_tokens=False)["input_ids"]
    for ch in choices:
        ch_ids = tok(context + ch, add_special_tokens=False)["input_ids"][len(ctx_ids):]
        lp = token_logprobs(model, torch.tensor([ctx_ids + ch_ids], device=device))[len(ctx_ids) - 1:]
        sums.append(lp.sum().item()); means.append(lp.mean().item())
```

```bash
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/12-evaluation/code/benchmarks_demo.py
```

Output on the reference machine:

```
MMLU (100 items, seed 1234, all subjects)
   (a) log-lik of letter ' A'..' D'     : 44/100 = 44.0% (95% CI 34.7%-53.8%)   [64.3s incl. (b)]
   (b) log-lik of answer text, sum      : 39/100 = 39.0% (95% CI 30.0%-48.8%)
       log-lik of answer text, mean/tok : 32/100 = 32.0% (95% CI 23.7%-41.7%)
   (c) generate + parse first letter    : 39/100 = 39.0% (95% CI 30.0%-48.8%)   [4.9s], unparseable=2
   (a) and (c) pick the same letter on 65/100 items
   example generation: 'C'
GSM8K (40 items, chat, greedy, 88.0s)
   strict  ('The answer is N')  : 1/40 = 2.5% (95% CI 0.4%-12.9%)
   flexible (answer phrase or last number) : 17/40 = 42.5% (95% CI 28.5%-57.8%)
   example tail: '...Therefore, the answer is:\n\n\\[\n\\boxed{\\text{The answer is } \\$8.00}\n\\]'
Needle in a haystack (1 = passcode retrieved exactly)
   tokens     d=0%   d=25%   d=50%   d=75%  d=100%
     1000        0       1       0       0       1
     4000        1       1       1       1       1
torch.AcceleratorError: CUDA error: out of memory        <- at 8,000 tokens
```

Read it:

- **Same model, same 100 questions, four "MMLU scores" from 32 % to 44 %**, and the two most common methods agree on
  only 65 % of items. Scoring method is part of the benchmark definition.
- **GSM8K extraction moves the score 17×** (2.5 % strict vs 42.5 % flexible): the model writes `\boxed{\text{The answer
  is } \$8.00}`, which the strict regex does not accept. Always read raw outputs.
- **NIAH** misses at 1,000 tokens but succeeds at 4,000: small models are noisy retrievers; one probe per cell is not
  evidence (12.3). The run then hit **out-of-memory at 8,000 tokens** on the 6 GiB GPU. A likely cause (not verified here)
  is PyTorch SDPA falling back to the memory-hungry "math" attention backend on Windows, where the flash backend is not
  available (Module 8 measured "No available kernel" for flash). `benchmarks_demo.py --niah-lengths 1000 2000 4000` stays
  within memory; long-context NIAH is better run through llama-server with `-fa on`.
- The mini-IFEval part did not run (the script stopped at the OOM): *not yet run on the reference machine*.

### 5.1 lm-evaluation-harness on a limited subset

```bash
lm_eval run --model hf --model_args pretrained=Qwen/Qwen2.5-0.5B-Instruct,dtype=bfloat16 \
    --tasks arc_easy --limit 100 --batch_size 16 --device cuda:0 --seed 0
```

Output on the reference machine (lm-eval 0.4.13, through the GPU lock):

*Not yet run on the reference machine* (the run was cut short; execute the command above to produce it). (lm-eval 0.4.13 was installed into the venv and its CLI verified with `lm_eval run --help`.)

`--limit 100` evaluates only the first 100 test items: a smoke test of the setup, not a reportable score (the
harness itself prints a warning to that effect). For llama-server or Ollama, the `local-completions` /
`local-chat-completions` model types point the harness at an OpenAI-compatible endpoint; log-likelihood tasks need
the completions endpoint to return prompt log-probabilities, which not every server supports — generative tasks
(GSM8K, IFEval) work everywhere.

## 6. Performance implications

- **Cost per item:** log-likelihood MC costs one prefill per option (4 short forward passes for MMLU), no decoding.
  Generative tasks cost a full decode (GSM8K: ~100–300 tokens per item) — in the demo GSM8K takes far longer than
  MMLU per item.
- **Batching** helps both: lm-eval's `--batch_size` and our batched `generate` (left padding).
- **Long-context tests** are prefill-bound: a 16k-token NIAH probe on the 6 GiB GPU costs ~1–2 s of prefill and KV
  memory of 16,000 × 12 KiB = ~188 MiB for Qwen2.5-0.5B in bf16 (Module 7's formula).

## 7. Experiments

1. Change the MMLU prompt (remove "The following is a multiple choice question about ...") and rerun `--only mmlu`.
   How many points does each scoring method move?
2. Score MMLU options with `pred_mean` vs `pred_sum` on 400 items; compute a McNemar test between them (12.3).
3. Make the NIAH filler harder: use sentences that mention other numbers ("There are 41 trains."). Does retrieval
   still succeed at 16k?
4. Add three more IFEval-style checks (no commas; ends with a given phrase; a title in `<<double angle brackets>>`).
5. Run `lm_eval` with `--tasks gsm8k --limit 20` and compare its strict/flexible numbers with ours on the same model.

## 8. Common mistakes

- Reporting a `--limit`ed harness run as "the MMLU score".
- Comparing benchmark numbers produced with different prompts, few-shot counts, scoring methods or harness versions.
- Trusting a free-form answer parser without reading 20 raw outputs.
- Assuming the joint tokenization of context + option starts with the context's tokens (BPE merges at the boundary).
- Treating NIAH success as proof of long-context reasoning.
- Counting refusals as hallucinations (or as correct).

## 9. Best practices

- Build a task-specific eval set first; use public benchmarks for shortlisting and regression tests.
- Fix and log the prompt template, few-shot examples, extraction rules, decoding and harness version.
- Prefer log-likelihood scoring for MC knowledge tests when comparing *base* models; use generative scoring when you
  care about how the deployed (chat) model actually answers.
- Report n and a confidence interval with every score.
- Re-read raw outputs whenever a score changes unexpectedly.

## 10. Knowledge checks

1. Compute token F1 for pred "Paris, France" vs gold "Paris".
2. Why can a chat model score much lower on generative MMLU than on log-likelihood MMLU?
3. Why does GSM8K need an extraction rule, and what does "flexible-extract" do?
4. What does a perfect needle-in-a-haystack grid prove, and what does it not?
5. What is wrong with `--limit 50` results in a paper table?
6. **Implementation:** add `acc_norm` (normalise each option's log-likelihood by its character length, as the harness does) to
   `mc_loglik` and compare it with the sum and per-token mean on 100 MMLU items.

<details>
<summary>Answers</summary>

1. Normalised pred tokens `[paris, france]`, gold `[paris]`: precision 1/2, recall 1, F1 = 2·0.5·1/1.5 = 0.667.
2. It must produce the letter in a parseable form (it may add text, refuse, or pick a letter its likelihoods do not
   favour after instruction tuning); log-likelihood scoring only ranks options and never fails to parse. Small models
   are especially format-sensitive.
3. Answers are free text with intermediate numbers; the score depends on which number is taken as "the answer".
   Flexible-extract takes the last number in the response (after normalisation); strict requires the trained format.
4. That the model can retrieve a single distinctive fact from anywhere in that length of (easy) filler. Not that it
   can combine information spread across the context, reason over it, or ignore distractors.
5. The items are the first 50 of the test set (a biased, tiny sample), CIs are ±13 points, and the result is not
   comparable with full-set numbers.
6. `s_norm = s_sum / len(option)` (use `len(option.encode("utf-8"))` for `acc_bytes`); on MMLU letters all options have equal length, so differences only
   appear when scoring full option text.

</details>

## References

- Hendrycks et al., *Measuring Massive Multitask Language Understanding*, 2020 — https://arxiv.org/abs/2009.03300
- Wang et al., *MMLU-Pro*, 2024 — https://arxiv.org/abs/2406.01574
- Cobbe et al., *Training Verifiers to Solve Math Word Problems* (GSM8K), 2021 — https://arxiv.org/abs/2110.14168
- Hendrycks et al., *Measuring Mathematical Problem Solving With the MATH Dataset*, 2021 — https://arxiv.org/abs/2103.03874
- Zhou et al., *Instruction-Following Evaluation for Large Language Models* (IFEval), 2023 — https://arxiv.org/abs/2311.07911
- Hsieh et al., *RULER: What's the Real Context Size of Your Long-Context Language Models?*, 2024 — https://arxiv.org/abs/2404.06654
- Kamradt, *Needle In A Haystack — pressure testing LLMs* — https://github.com/gkamradt/LLMTest_NeedleInAHaystack
- Lin et al., *TruthfulQA*, 2021 — https://arxiv.org/abs/2109.07958
- Shi et al., *Language Models are Multilingual Chain-of-Thought Reasoners* (MGSM), 2022 — https://arxiv.org/abs/2210.03057
- Rajpurkar et al., *SQuAD*, 2016 — https://arxiv.org/abs/1606.05250
- EleutherAI lm-evaluation-harness — https://github.com/EleutherAI/lm-evaluation-harness

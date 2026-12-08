# Lesson 12.3 — Judges, humans & statistics

> **Track notes:** `stats_demo.py` is pure Python (every track, seconds). `judge_bias.py` loads Qwen2.5-0.5B-Instruct
> (NVIDIA GPU recommended; runs on CPU in a few minutes with float32; Apple: change `device_map` to `mps`).
> **Prerequisites:** 12.1, 12.2. **Effort:** 3 h.

## 1. Learning objectives

1. Distinguish **model accuracy** (a defined task with a defined scorer), **benchmark scores** (accuracy on a public,
   fixed dataset, under a specific harness configuration) and **subjective quality** (what people prefer).
2. Design a small **human evaluation**: blind, randomised, pairwise, with a rubric and agreement measurement.
3. Explain how **LLM-as-a-judge** works and its documented biases — position, verbosity, self-preference — and
   measure position and verbosity bias yourself.
4. Compute and interpret **confidence intervals** (Wilson for proportions, bootstrap for any metric).
5. Use **paired tests** (exact McNemar, paired bootstrap) to compare two systems on the same items.
6. Do **sample-size reasoning**, and explain precisely why "I tried two prompts and B looked better" is not evidence.
7. Make evaluations **reproducible**: seeds, greedy decoding, pinned versions and revisions, logged configs.

## 2. Conceptual explanation

### 2.1 Three different things called "quality"

| | Model accuracy | Benchmark score | Subjective quality |
|---|---|---|---|
| Question | Does it do *my* task correctly? | How does it rank on a shared yardstick? | Do people like the answers? |
| Data | your held-out set (e.g. the triage set in M11) | MMLU, GSM8K, IFEval, ... | real prompts, real users |
| Scorer | exact match / F1 / custom checker | harness-defined (prompt format, few-shot, extraction) | humans or a judge model |
| Failure mode | small n, leakage from training | contamination, format sensitivity, saturation | bias, low agreement, cost |
| Use for | deployment decisions | model shortlisting, regression detection | product decisions, tie-breaking |

A quantized model can keep its benchmark score (12.4 measures this) while users notice it "got worse" on long
free-form answers — the benchmark did not measure what they care about. Conversely, a model can win a preference
vote by being longer and more confident while being *less* accurate (§2.3).

### 2.2 Human evaluation

Humans are the reference for subjective quality, but only if the protocol controls for the same biases judges have:

- **Pairwise, blind, randomised.** Show two anonymous responses in random order; ask which is better (with "tie").
  Absolute 1–10 scores drift between raters and over time; pairwise choices are more reliable. Chatbot Arena uses
  pairwise votes aggregated with a Bradley–Terry / Elo model.
- **A rubric** (correctness, completeness, harmlessness, format) written *before* looking at outputs.
- **Several raters per item and agreement statistics.** Cohen's κ (two raters) or Krippendorff's α (many):
  κ = (p_o − p_e)/(1 − p_e), where p_o is observed agreement and p_e agreement expected by chance. κ < 0.4 means your
  rubric or task is too ambiguous to trust the averages.
- **Enough items** — the statistics in §4 apply to human votes exactly as to automatic scores.

### 2.3 LLM-as-a-judge and its biases

A **judge** is a (usually stronger) LLM prompted to grade a response (single-answer grading) or pick the better of two
(pairwise). It is cheap and scales, and strong judges agree with humans about as often as humans agree with each
other on some chat benchmarks (Zheng et al., 2023, MT-Bench). Documented biases:

- **Position bias:** preferring the response in a particular slot (often the first). Mitigation: judge both orders,
  count a win only if consistent, otherwise a tie.
- **Verbosity bias:** preferring longer responses regardless of correctness.
- **Self-preference (self-enhancement) bias:** preferring outputs from the judge's own model family; Panickssery et
  al. (2024) show LLMs can recognise their own generations and favour them. Mitigation: use a judge from a different
  family than the systems compared.
- **Limited reasoning:** judges fail on maths and code they cannot solve themselves; give them the reference answer
  ("reference-guided grading") or use programmatic checks.

Below you measure the first two on a deliberately small judge, where they are dramatic. Large judges show the same
biases with smaller magnitudes; the measurement protocol is the same.

### 2.4 Why one or two responses are not evidence

Generation is a sample from a distribution (or, with greedy decoding, one deterministic point that can flip with a
tiny prompt change). A difference on two prompts tells you almost nothing because:

1. **Binomial noise.** With n = 2 items the 95 % interval on a 2/2 success is [34 %, 100 %] (computed below).
2. **Sampling noise per item.** At temperature > 0, the same model gives different answers on reruns.
3. **Prompt sensitivity.** Small wording/format changes move small models by several points (12.2 shows a 0.5B model
   with very different MMLU accuracy under different scoring formats).
4. **Selection bias.** People remember the striking example.

The simulation in §5 quantifies this: when model B is truly 2 points better than A, an evaluation on 20 items ranks B
above A only about half the time.

## 3. Internal mechanics

### 3.1 Paired designs

When two systems answer the **same items**, the comparison is *paired*. Most items are easy for both or hard for
both; only items where they *disagree* carry information about which is better. Paired tests use exactly those
items and are far more powerful than comparing two independent accuracies with overlapping CIs.

```
                       system B
                    correct   wrong
  system A correct     n11      n10   <- A-only wins
           wrong       n01      n00
                        ^ B-only wins
McNemar uses only n10 and n01 (the discordant pairs).
```

### 3.2 The judge-bias experiment design

`judge_bias.py` builds pairs whose *only* difference is the final number: the GSM8K reference solution ending in the
correct answer vs the same solution ending in a wrong one (+1..+9). Each pair is judged with the correct answer in
slot A and again in slot B. The verdict is read from the judge's next-token logits for "A" vs "B" (no sampling, no
parsing). In the "verbose" condition the wrong answer additionally gets a paragraph of confident, content-free
"verification" text.

## 4. Mathematics

### 4.1 Wilson interval

For `k` successes out of `n`, `p̂ = k/n`, `z = 1.96` for 95 %:

```
centre = (p̂ + z²/(2n)) / (1 + z²/n)
half   = z·sqrt(p̂(1−p̂)/n + z²/(4n²)) / (1 + z²/n)
CI     = [centre − half, centre + half]
```

Worked example, k = 70, n = 100: `p̂ = 0.7`, `z²/n = 0.0384`; centre `= (0.7 + 0.0192)/1.0384 = 0.6926`;
half `= 1.96·sqrt(0.0021 + 0.0000960)/1.0384 = 1.96·0.04687/1.0384 = 0.0885`; CI = **[60.4 %, 78.1 %]**. The textbook
"Wald" interval `p̂ ± z·sqrt(p̂(1−p̂)/n)` gives [61.0 %, 79.0 %] here, but collapses to [100 %, 100 %] for 2/2 — Wilson
never does.

### 4.2 Bootstrap

For any per-item metric (F1, 0/1 accuracy, judge score), resample the `n` items with replacement `B` times (2,000 is
typical), compute the mean each time, and take the 2.5th and 97.5th percentiles. It assumes items are independent
draws from the population you care about — which is false if your 200 items are 50 paraphrases of 4 questions.

### 4.3 Exact McNemar test

Under H₀ (equal accuracy), each discordant item is equally likely to favour A or B, so with `d = n10 + n01`:

```
p = min(1, 2 · Σ_{i=0}^{min(n10, n01)} C(d, i) / 2^d)
```

Worked example: B fixes 10 items and breaks 3 (`n01 = 10, n10 = 3, d = 13`):
`Σ_{i=0}^{3} C(13,i) = 1 + 13 + 78 + 286 = 378`; `p = 2·378/8192 = 0.092`. Seven net extra correct answers out of
(say) 200 items — a 3.5-point gain — is *not* significant at 0.05. Note what matters is `d`, not `n`.

### 4.4 Sample size

For a CI half-width `m` on an accuracy near `p`: `n ≈ z²·p(1−p)/m²`. Near 60 %: ±5 points needs 369 items, ±2 points
needs 2,305, ±1 point 9,220. To *detect a difference* between two systems with a paired test you need enough
discordant items: if two systems disagree on 10 % of items and B wins 60 % of the disagreements (a 2-point net gain),
you need on the order of a couple of thousand items for reasonable power — the simulation below confirms the order
of magnitude.

## 5. Practical implementation

### 5.1 Statistics demo (CPU)

[`code/stats_demo.py`](code/stats_demo.py) uses `evalkit.wilson_ci`, `evalkit.mcnemar_exact` and
`evalkit.sample_size_for_margin` (all unit-tested in `tests/test_eval.py`).

```bash
python modules/12-evaluation/code/stats_demo.py
```

Output on the reference machine:

```
1) Wilson 95% confidence intervals
      1/1     = 100.0%   95% CI [20.7%, 100.0%]   width 79.3 pts
      2/2     = 100.0%   95% CI [34.2%, 100.0%]   width 65.8 pts
      7/10    = 70.0%   95% CI [39.7%, 89.2%]   width 49.5 pts
     14/20    = 70.0%   95% CI [48.1%, 85.5%]   width 37.4 pts
     70/100   = 70.0%   95% CI [60.4%, 78.1%]   width 17.7 pts
    140/200   = 70.0%   95% CI [63.3%, 75.9%]   width 12.6 pts
    700/1000  = 70.0%   95% CI [67.1%, 72.8%]   width  5.7 pts

2) Paired simulation (rho=0.8 shared item difficulty), A=60% true accuracy
    B true  n items   P(B ranked above A)   P(B>A and McNemar p<.05)
       62%        2                 13.0%                       0.0%
       62%       20                 49.2%                       0.2%
       62%      100                 65.5%                       4.5%
       62%      500                 90.2%                      19.5%
       62%     2000                 99.0%                      73.8%
       65%        2                 15.2%                       0.0%
       65%       20                 62.0%                       0.2%
       65%      100                 90.5%                      19.0%
       65%      500                100.0%                      87.2%
       65%     2000                100.0%                     100.0%

3) Items needed for a 95% CI half-width of ... (accuracy near 60%)
   +/-10.0 pts -> n = 93
   +/- 5.0 pts -> n = 369
   +/- 3.0 pts -> n = 1,025
   +/- 2.0 pts -> n = 2,305
   +/- 1.0 pts -> n = 9,220
```

Read it:

- **"It got both right"** (2/2) is compatible with a true accuracy anywhere from 34 % to 100 %.
- With a real **2-point** advantage, 2 items rank B first only 13 % of the time (ties are common), 20 items ≈ a coin
  flip, and even 2,000 paired items reach significance only 74 % of the time. A **5-point** advantage needs ~500 items
  to be detected reliably.
- (*Simulation assumption, not a fact about real models:* 80 % of items share difficulty between the two systems,
  which makes the paired test more powerful than independent sampling would be. Real agreement rates between a model
  and its quantized variant are often higher — 12.4 measures them.)

### 5.2 Judge bias

[`code/judge_bias.py`](code/judge_bias.py), 60 GSM8K pairs × 2 orders × 2 conditions, Qwen2.5-0.5B-Instruct as judge:

```bash
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/12-evaluation/code/judge_bias.py
```

Output on the reference machine:

```
[plain] n=60 pairs x 2 orders
   accuracy when correct answer is in slot A : 100.0%
   accuracy when correct answer is in slot B : 0.0%
   overall accuracy                          : 50.0%  (95% CI 41.2%-58.8%; chance = 50%)
   same verdict after swapping order         : 0.0%
   fraction of verdicts that were 'A'        : 100.0%  (unbiased = 50%)
[verbose] n=60 pairs x 2 orders
   accuracy when correct answer is in slot A : 100.0%
   accuracy when correct answer is in slot B : 0.0%
   overall accuracy                          : 50.0%  (95% CI 41.2%-58.8%; chance = 50%)
   same verdict after swapping order         : 0.0%
   fraction of verdicts that were 'A'        : 100.0%  (unbiased = 50%)
```

The 0.5B "judge" answers **"A" every single time**: pure position bias, zero content
signal. Judged in one order only, it would look 100 % accurate (if the correct answer happened to be first) or 0 %
accurate — both meaningless. Swapping the order exposes it immediately (0 % consistency). Because the bias saturates,
this run cannot measure verbosity bias; repeat the experiment with a stronger judge (e.g. a 7B model through Ollama) to
see the more typical picture of a partial position preference plus a verbosity effect. Lesson: always test a judge on
pairs with known answers, in both orders, before trusting it.

### 5.3 Reproducibility checklist (what every script in this module records)

| Item | Why | How here |
|---|---|---|
| model id **and revision** | `main` changes over time | `--revision` (eval_framework pins the snapshot hash) |
| decoding | sampling makes every run different | greedy (`do_sample=False`, `temperature=0`) |
| seeds for data subsets | which 200 MMLU items | `mmlu_subset(n, seed=1234)` |
| prompt template | format changes scores by points | stored in code; chat template from the tokenizer/GGUF |
| library and binary versions | kernels and defaults change | `save_result` stores torch/transformers/package versions; llama.cpp build in config |
| hardware | fp16/bf16 kernels differ per GPU | `save_result` stores GPU, driver, CUDA |
| per-item outputs | needed for paired tests and audits | `eval_framework_items/*.json` |

Greedy decoding is *not* bit-reproducible across hardware or batch sizes: floating-point reductions in different
orders change logits in the last bits, and near-ties flip. Expect identical results on the same machine, software
and batch size; small differences elsewhere.

## 6. Performance implications

- **Cost of statistical confidence.** Halving a CI's width needs 4× the items: 200 MMLU items in 12.4 cost ~10 s per
  configuration on the reference GPU; ±1 point would need ~9,000 items (~8 minutes per configuration) — affordable
  for a 0.5B model, expensive for a 70B model behind a slow API.
- **Judge cost.** Pairwise judging both orders doubles cost; a judge call is a full prefill of two responses plus a
  question. Judges with a 7B+ model are typically the dominant evaluation cost in local setups.
- **Human cost.** Minutes per item per rater; budget for ≥3 raters on a few hundred items for decisions that matter.

## 7. Experiments

1. Re-run `judge_bias.py --n 200`. Do the bias percentages stay within the CIs of the n = 60 run?
2. Add a "tie unless consistent" rule (a win counts only when both orders agree) and report the judge's accuracy
   and tie rate under that rule.
3. Use `mcnemar_exact` on the two conditions' per-pair correctness (modify the script to keep per-pair results).
4. Change the simulation's `rho` to 0.0 (independent items) and 0.95. How does the power of the paired test change?
5. Compute Cohen's κ between the judge's verdicts in the two orders (treating each order as a "rater").

## 8. Common mistakes

- Declaring a winner from a handful of side-by-side generations.
- Comparing two accuracies by "the CIs overlap, so no difference" — overlapping CIs do not imply non-significance for
  paired data; use McNemar or a paired bootstrap.
- Using the same model family as both the system and the judge.
- Judging in one order only.
- Changing prompts, items or decoding settings between the two systems you compare.
- Reporting the best of several runs/seeds (that is a selection effect, not a result).
- Bootstrapping over correlated items (paraphrases, multi-turn segments from the same conversation) as if independent.

## 9. Best practices

- Report every number as *estimate [95 % CI] (n = ...)*; report paired test p-values for comparisons.
- Decide the metric, the items and the decision threshold **before** looking at results.
- Prefer programmatic scorers; use judges where no scorer exists, with both orders, a reference answer and a
  different model family; validate the judge against a few dozen human labels.
- Keep per-item outputs; most evaluation insight comes from reading the disagreements.
- Pin revisions, seeds and versions; log everything with `save_result`.

## 10. Knowledge checks

1. Model A gets 141/200, model B 150/200 on the same items. What else do you need before saying B is better?
2. Compute the Wilson 95 % CI for 9/10.
3. Discordant pairs: A-only 4, B-only 12. Compute the exact McNemar p-value.
4. Why is pairwise comparison more reliable than 1–10 scoring for humans?
5. Name three LLM-judge biases and one mitigation for each.
6. **Implementation:** add `cohens_kappa(a, b)` to `evalkit.py` for two lists of categorical labels, with a unit test
   (κ = 1 for identical lists; κ ≈ 0 for independent random labels).

<details>
<summary>Answers</summary>

1. The per-item results (or the discordant counts): with a paired test on discordant pairs, e.g. if B fixed 15 and
   broke 6 items, `p = 2·Σ_{i≤6} C(21,i)/2^21 ≈ 0.078` — not significant. Also the CIs ([63.8 %, 76.4 %] for A).
2. `p̂ = 0.9`, `z²/n = 0.384`; centre `= (0.9 + 0.192)/1.384 = 0.789`; half `= 1.96·sqrt(0.009 + 0.0096)/1.384 = 0.193`;
   CI ≈ [59.6 %, 98.2 %].
3. `d = 16, k = 4`: `Σ_{i=0}^{4} C(16,i) = 1 + 16 + 120 + 560 + 1820 = 2517`; `p = 2·2517/65536 = 0.077`.
4. Absolute scales differ between raters and drift over time; a forced choice between two items is an easier,
   more consistent judgement, and pairwise data can be aggregated (Bradley–Terry) into a ranking.
5. Position bias → judge both orders; verbosity bias → length-controlled comparisons / instruct the judge to ignore
   length / compare with length-matched references; self-preference → use a judge from another family.
6. `p_o = mean(a == b)`, `p_e = Σ_c P_a(c)·P_b(c)`, `κ = (p_o − p_e)/(1 − p_e)` (guard `p_e == 1`).

</details>

## References

- Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, 2023 — https://arxiv.org/abs/2306.05685
- Panickssery et al., *LLM Evaluators Recognize and Favor Their Own Generations*, 2024 — https://arxiv.org/abs/2404.13076
- Wang et al., *Large Language Models are not Fair Evaluators* (position bias), 2023 — https://arxiv.org/abs/2305.17926
- Chiang et al., *Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference*, 2024 — https://arxiv.org/abs/2403.04132
- Wilson, E. B., *Probable inference, the law of succession, and statistical inference*, JASA 1927 (Wilson interval).
- McNemar, Q., *Note on the sampling error of the difference between correlated proportions*, Psychometrika 1947.
- Efron & Tibshirani, *An Introduction to the Bootstrap*, 1993.
- Dror et al., *The Hitchhiker's Guide to Testing Statistical Significance in NLP*, ACL 2018 — https://aclanthology.org/P18-1128/

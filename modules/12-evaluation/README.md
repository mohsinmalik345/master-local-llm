# Module 12 — Evaluation

Level 4 (Expert) · Effort 10–12 h · Depends on M05 (quantization) and M09 (runtimes)

"It feels about as good" is not an evaluation. This module separates three things people conflate — **model
accuracy** on a defined task, **benchmark scores** on public datasets, and **subjective quality** judged by people
or models — and gives you the tools to measure each honestly: likelihood metrics implemented from scratch,
benchmark scoring (MMLU log-likelihood, GSM8K answer extraction, needle-in-a-haystack, IFEval-style checks), judges
and their biases, and the statistics that tell you whether a difference is real. The lab builds a reusable framework
that compares bf16, fp16, int8, NF4 and seven GGUF quantization levels (plus quantized KV caches) on identical data,
recording quality, perplexity, KL divergence, flips, VRAM, load time, TTFT and speed.

## Learning objectives

- Implement log-likelihood, cross-entropy and perplexity (including sliding-window perplexity) and explain why
  perplexity is not comparable across tokenizers (use bits per byte instead).
- Implement exact match, token F1, log-likelihood multiple-choice scoring and GSM8K answer extraction; know what
  MMLU, GSM8K, IFEval, multilingual and long-context benchmarks measure and miss.
- Explain human evaluation and LLM-as-a-judge, measure position/verbosity bias, and know about self-preference bias.
- Measure quantization degradation with KL divergence and flip rate, not only accuracy.
- Report results with confidence intervals (Wilson, bootstrap) and paired tests (McNemar), and compute the sample
  size a claim needs. Explain why one or two generated responses are not evidence.
- Run lm-evaluation-harness on a small limited task, and build your own evaluation framework.

## Lessons

| # | Lesson | Code |
|---|---|---|
| 12.1 | [Likelihood metrics](01-likelihood-metrics.md) | `likelihood_demo.py`, `evalkit.py` |
| 12.2 | [Task benchmarks](02-task-benchmarks.md) | `benchmarks_demo.py` |
| 12.3 | [Judges, humans & statistics](03-judges-humans-statistics.md) | `judge_bias.py`, `stats_demo.py` |
| 12.4 | [Lab: quantization evaluation framework](04-lab-quantization-eval-framework.md) | `eval_framework.py` |

## Prerequisites

M05 (quantization formats: bf16, int8, NF4, GGUF k-quants), M09 (llama.cpp / llama-server, Transformers), and
basic probability (mean, variance, binomial distribution). Module 11 is helpful but not required.

## Track notes

| Track | What runs |
|---|---|
| NVIDIA Windows (reference) / Linux / WSL2 | everything |
| Apple silicon | `stats_demo.py`; the GGUF half of the lab (llama.cpp Metal build); HF scripts with `--device mps` where offered (bitsandbytes int8/nf4 configs are CUDA-only) |
| CPU only | `stats_demo.py`, `likelihood_demo.py --device cpu --tokens 4096` (slow), GGUF configs with a CPU llama.cpp build (change `-ngl 99` to `-ngl 0`) |

## How to run the code

```bash
python modules/12-evaluation/code/stats_demo.py                                    # CPU, seconds
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/12-evaluation/code/likelihood_demo.py
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/12-evaluation/code/benchmarks_demo.py
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/12-evaluation/code/judge_bias.py
# lab (one configuration per locked run; see lesson 12.4 for the full list)
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/12-evaluation/code/eval_framework.py --config hf:bf16
python modules/12-evaluation/code/eval_framework.py --report
```

Results are appended to `~/llm-lab/results/` (`m12_likelihood.jsonl`, `m12_benchmarks.jsonl`, `judge_bias.jsonl`,
`eval_framework.jsonl` + per-item answers in `eval_framework_items/`). Project P8 visualises `eval_framework.jsonl`.

### Extra requirements

- In the lab venv already: torch, transformers, bitsandbytes, datasets, httpx.
- Installed for this module: `lm-eval==0.4.13` (EleutherAI lm-evaluation-harness), used in lesson 12.2.
- Datasets downloaded on first use (~1 MB each from the Hub, cached): `cais/mmlu`, `openai/gsm8k`,
  `Salesforce/wikitext` (wikitext-2-raw-v1), and `allenai/ai2_arc` for the lm-eval example.
- llama.cpp binaries (`llama-server`, `llama-perplexity`, `llama-quantize`) for the GGUF half of the lab.

## Checkpoint

Given two quantized variants of a model and 300 test items: compute both accuracies with 95% Wilson intervals, the
flip rate between them and an exact McNemar p-value; compute KL divergence against the 16-bit baseline; and write
one paragraph that states what the evidence does and does not support — including what sample size would be needed
to detect a 2-point difference.

## References

- Hendrycks et al., *Measuring Massive Multitask Language Understanding* (MMLU), 2020 — https://arxiv.org/abs/2009.03300
- Cobbe et al., *Training Verifiers to Solve Math Word Problems* (GSM8K), 2021 — https://arxiv.org/abs/2110.14168
- Zhou et al., *Instruction-Following Evaluation for Large Language Models* (IFEval), 2023 — https://arxiv.org/abs/2311.07911
- Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, 2023 — https://arxiv.org/abs/2306.05685
- Dutta et al., *Accuracy is Not All You Need*, 2024 — https://arxiv.org/abs/2407.09141
- EleutherAI lm-evaluation-harness — https://github.com/EleutherAI/lm-evaluation-harness

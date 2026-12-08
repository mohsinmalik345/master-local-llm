# Module 1 — LLM fundamentals

**Effort:** 10–14 h · **Depends on:** nothing · **Next:** [Module 2](../02-transformer-architecture/)

## Objectives

Explain, run and re-implement the complete path from a text prompt to the next token: tokenization, embeddings,
forward pass, logits, softmax, decoding strategies and the autoregressive loop — and train a tiny language model
yourself.

## Lessons

1. [What an LLM is](01-what-an-llm-is.md) — next-token probability machines, parameters, training vs inference, pretraining / SFT / preference tuning, the full prompt→token path
2. [Tokenization](02-tokenization.md) — tokens, vocabulary, IDs; BPE from scratch; WordPiece, SentencePiece; the real Qwen tokenizer and chat template
3. [Tensors, embeddings, layers, forward pass](03-tensors-embeddings-forward-pass.md) — tensors, linear layers, activations, embeddings, parameter census, shape trace of a real model
4. [Logits, softmax, autoregressive generation](04-logits-softmax-generation.md) — stable softmax, log-probs, entropy, greedy loop, EOS / stop tokens
5. [Decoding strategies](05-decoding-strategies.md) — greedy, temperature, top-k, top-p, min-p, repetition penalties, beam search; HF vs llama.cpp order
6. [Lab: a language model from scratch](06-lab-language-model-from-scratch.md) — train a tiny GPT on CPU; reproduce Qwen's `generate()` by hand

## Prerequisites and track notes

Python basics; `ENVIRONMENT_SETUP.md` done. Everything runs on CPU; scripts that load Qwen2.5-0.5B use the GPU when
available (`--device cpu|cuda|mps`).

## How to run the code

All scripts are in [`code/`](code/) and take `--help`. From the course root, wrap anything that loads a model in the
lab lock: `python tools/gpu_lock_run.py python modules/01-llm-fundamentals/code/<script>.py`.

| Script | Lesson | Loads model? |
|---|---|---|
| `hello_llm.py` | 1.1 | yes |
| `bpe_from_scratch.py`, `inspect_tokenizer.py` | 1.2 | no (tokenizer files only) |
| `embedding_neighbors.py` | 1.3 | embedding tensor only |
| `forward_pass_trace.py` | 1.3 | yes |
| `logits_walkthrough.py`, `sampling.py` | 1.4 | yes / no |
| `decoding_demo.py` | 1.5 | yes |
| `tiny_lm.py`, `qwen_manual_step.py` | 1.6 | no (CPU training) / yes |

`common.py` holds device selection and model loading. Unit tests: `python -m pytest tests/test_fundamentals.py -q`.
No extra packages beyond the course venv are needed.

## Checkpoint

Without notes: tokenize a prompt with a chat template, name every tensor shape until the logits, compute a stable
softmax by hand, and implement temperature + top-k + top-p sampling that matches Hugging Face.

## References

See each lesson. Core: Vaswani et al. 2017 (https://arxiv.org/abs/1706.03762), Sennrich et al. 2016
(https://arxiv.org/abs/1508.07909), Holtzman et al. 2019 (https://arxiv.org/abs/1904.09751).

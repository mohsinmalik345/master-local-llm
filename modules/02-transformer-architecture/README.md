# Module 2 — Transformer architecture

**Effort:** 12–16 h · **Depends on:** [Module 1](../01-llm-fundamentals/) · **Next:** Module 3

## Objectives

Understand every component of a modern decoder-only transformer (Llama/Qwen/Mistral style) — purpose, math, compute
and memory cost, inference effect, and how to find it in `config.json`, module names and `state_dict` tensors — and
re-implement a real Qwen2 block that matches Hugging Face.

## Lessons

1. [Architecture families & the block](01-architecture-families-and-the-block.md) — encoder/decoder/enc-dec, pre-norm block, residuals, LayerNorm vs RMSNorm
2. [Self-attention & causal masking](02-self-attention-and-causal-masking.md) — Q/K/V, scaled dot-product attention, causal mask, O(n²) measured
3. [MHA, MQA, GQA](03-mha-mqa-gqa.md) — KV heads, cache size, decode traffic
4. [FFN & SwiGLU](04-ffn-and-swiglu.md) — ReLU/GELU/SiLU, gated FFNs, parameter/FLOP budget
5. [Positions, RoPE & context windows](05-positions-rope-context.md) — absolute, ALiBi, RoPE math, PI/NTK/YaRN, prefill vs decode
6. [Lab: rebuild a real Qwen2 block](06-lab-rebuild-qwen2-block.md) — plain-PyTorch layer matches HF in fp32

## How to run the code

From the course root; wrap model-loading/GPU scripts in `python tools/gpu_lock_run.py python ...`.

| Script | Lesson | Needs |
|---|---|---|
| `inspect_architecture.py` | 2.1 | config + safetensors header only |
| `activations_norms.py` | 2.1, 2.4 | CPU |
| `block_anatomy.py` | 2.1, 2.4 | model (GPU for timing) |
| `attention.py` | 2.2, 2.3 | CPU |
| `attention_scaling.py` | 2.2 | GPU |
| `gqa_tradeoffs.py` | 2.3 | CPU (llmlab.vram) |
| `rope.py` | 2.5 | CPU |
| `prefill_vs_decode.py` | 2.5 | model; `--attn sdpa_repeat_kv` option **not yet run on the reference machine** |
| `qwen2_block_from_scratch.py` | 2.6 | model (fp32) |

Unit tests: `python -m pytest tests/test_fundamentals.py -q` (10 tests, ~7 s, CPU).

## Checkpoint

Given a prompt, explain every tensor shape from token IDs to the sampled next token in a GQA model, and write scaled
dot-product attention with a causal mask from memory.

## References

Vaswani et al. 2017 (https://arxiv.org/abs/1706.03762); Ainslie et al. 2023 (https://arxiv.org/abs/2305.13245);
Su et al. 2021 (https://arxiv.org/abs/2104.09864); Shazeer 2020 (https://arxiv.org/abs/2002.05202).

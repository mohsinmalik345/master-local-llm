# Module 7 — KV cache

> **Level 3 (Advanced).** **Effort:** 10–12 hours. **Depends on:** M02 (attention, GQA, RoPE), M06 (memory model).
> **Leads to:** M08 (PagedAttention, continuous batching, FlashAttention) and Project 4 (KV-cache experiment).

The KV cache is why LLM generation is fast enough to use — and why long contexts and many users run out of memory.
This module builds it from scratch, sizes it for every attention variant, walks through every optimisation that
shrinks, shares, evicts or offloads it (with what each costs in accuracy), shows how Transformers, llama.cpp and vLLM
manage it, and measures all of it on the reference machine.

## Learning objectives

1. Explain why K/V can be cached and Q cannot; distinguish prefill from decode; implement both generation loops and
   prove they agree.
2. Compute KV bytes per token for MHA, MQA, GQA and MLA, and scale to context × batch × users.
3. Choose among FP16/BF16, FP8, INT8/q8_0, INT4/q4_0 KV, static vs dynamic caches, paged caches, prefix caching,
   sliding windows, eviction (StreamingLLM, H2O, SnapKV) and CPU offload — with their measured or published costs.
4. Configure the KV cache in Transformers (cache classes), llama.cpp (`-c`, `-ctk/-ctv`, `-fa`, `-np`, `-kvu`,
   `--cache-reuse`) and vLLM (`--kv-cache-dtype`, `--gpu-memory-utilization`, prefix caching, block size).
5. Measure KV memory, decode speed vs context, accuracy vs KV precision and batch scaling, and pick a KV precision
   when accuracy matters.

## Lessons

| # | Lesson | What you run |
|---|---|---|
| 7.1 | [Why the KV cache exists](01-why-kv-cache.md) | `kv_from_scratch.py` (decoder with/without cache) |
| 7.2 | [KV memory & attention variants](02-kv-memory-and-attention-variants.md) | `kv_sizes.py` |
| 7.3 | [Cache optimizations](03-cache-optimizations.md) | `paged_kv.py` (toy block allocator), `hf_cache_demo.py` |
| 7.4 | [KV cache in real engines](04-kv-cache-in-engines.md) | `llama_server_slots.py`, engine flags |
| 7.5 | [Lab: KV experiments](05-lab-kv-experiments.md) | Project 4 scripts (Transformers + llama.cpp) |

## Code

| File | Purpose | GPU? |
|---|---|---|
| `code/kv_from_scratch.py` | GQA+RoPE+SwiGLU decoder in plain PyTorch; greedy with/without cache; speed, FLOPs, equality | optional |
| `code/kv_sizes.py` | MHA/GQA/MQA/MLA sizes, growth tables, users-per-GPU | no |
| `code/paged_kv.py` | toy PagedAttention bookkeeping: block tables, fork + copy-on-write, prefix caching, LRU eviction | no |
| `code/hf_cache_demo.py` | Transformers 5.25 cache classes side by side (dynamic/static/offloaded/quantized fp8, quanto, hqq) | yes |
| `code/llama_server_slots.py` | how `llama-server -np` splits one KV buffer; `-kvu`; quantized KV | yes |
| `../../projects/p4-kv-cache-experiment/` | the Lesson 7.5 experiments | yes |

Tests: `python -m pytest tests/test_kvcache.py -q` (CPU, < 10 s).

## How to run

```bash
python modules/07-kv-cache/code/kv_sizes.py
python modules/07-kv-cache/code/paged_kv.py
python tools/gpu_lock_run.py python modules/07-kv-cache/code/kv_from_scratch.py --device cuda --hidden 1024 --layers 16 --prompt-len 1024
python tools/gpu_lock_run.py python modules/07-kv-cache/code/hf_cache_demo.py --prompt-tokens 4096
python tools/gpu_lock_run.py python modules/07-kv-cache/code/llama_server_slots.py
```

Extra packages (only for the quantized-cache variants): `optimum-quanto` (0.2.7) and `hqq` (0.2.8.post1), both
already present in the lab venv. The `fp8` QuantizedCache backend needs nothing extra.

## Track notes

- **NVIDIA Windows (reference):** everything except `torch.compile` with the inductor backend (needs Triton, not
  installed on Windows; `🔒 Requires: Linux/WSL2 or triton-windows`). The scripts repeat K/V heads before SDPA
  because the Windows PyTorch wheels have no FlashAttention kernel (Lesson 6.3).
- **NVIDIA Linux / WSL2:** everything, including `torch.compile` + StaticCache; vLLM can be installed here
  (`🔒 Requires: Linux + NVIDIA GPU` for the vLLM commands in Lesson 7.4).
- **Apple Silicon:** scratch decoder with `--device mps`; llama.cpp parts with the Metal build (quantized V cache
  needs flash attention, supported on Metal); Transformers cache classes run on MPS except quanto/hqq kernels.
- **CPU:** scratch decoder, paged allocator, `kv_sizes.py`; llama.cpp with `-ngl 0`.

## Checkpoint

Explain to a colleague, with numbers for a model you use, why a 4-bit model can decode faster than FP16 yet a 32K
context makes it slower again; then predict and measure the KV buffer of `llama-server -c 32768 -np 4 -ctk q8_0 -ctv q8_0`.

## References

- Kwon et al., *PagedAttention / vLLM* (2023), https://arxiv.org/abs/2309.06180
- Xiao et al., *StreamingLLM: Efficient Streaming Language Models with Attention Sinks* (2023), https://arxiv.org/abs/2309.17453
- Zhang et al., *H2O: Heavy-Hitter Oracle* (2023), https://arxiv.org/abs/2306.14048
- Li et al., *SnapKV* (2024), https://arxiv.org/abs/2404.14469
- Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache* (2024), https://arxiv.org/abs/2402.02750
- DeepSeek-AI, *DeepSeek-V2* (MLA), https://arxiv.org/abs/2405.04434
- Hugging Face, *KV cache strategies*, https://huggingface.co/docs/transformers/en/kv_cache

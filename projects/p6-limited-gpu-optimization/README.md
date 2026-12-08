# Project 6 — Optimise a 1.5B model for a 1.5 GiB GPU budget

**Goal.** Make `Qwen/Qwen2.5-1.5B-Instruct` (2.9 GiB in bf16) run inside a **1.5 GiB VRAM budget** while losing as
little quality and speed as possible. Every step must be justified by a measurement: perplexity, prefill and decode
tok/s, and peak VRAM. The reference run uses the full GPU as the baseline.

**Uses:** M05 (quantization), M06 (VRAM maths), M07 (KV cache), M08 (attention backends), M13 (methodology,
diagnosis). **Effort:** 4–6 hours.

## Budget definition

- HF track: `torch.cuda.set_per_process_memory_fraction(1.5 GiB / total)`. Any allocation beyond it raises OOM, so
  the cap behaves like a smaller card. The CUDA context (~1 GiB on WDDM) is outside the cap.
- llama.cpp track: the CUDA0 model + KV + compute buffers at a 4,096-token context must be ≤ 1,536 MiB. These come
  from the `-v` log of llama-perplexity.
- Quality: wikitext-2 test perplexity, 40 windows × 512 tokens (`common.py`). Speed: 2,048-token prompt and 64 new
  tokens (HF); `llama-bench` pp512/tg128 (llama.cpp).

## Files

| File | Purpose |
|---|---|
| `common.py` | constants, eval text, perplexity windows, llama.cpp log parsers |
| `budget_plan.py` | predict the weights + KV + activations per option *before* loading anything (CPU only) |
| `hf_steps.py --step {reference,bf16,int8,nf4,nf4-eager,nf4-sdpafix,offload}` | HF/bitsandbytes track |
| `llamacpp_steps.py --configs ...` | GGUF Q4_K_M track: micro-batch, KV-cache types, `-ngl` sweep |

```bash
python projects/p6-limited-gpu-optimization/budget_plan.py
python tools/gpu_lock_run.py python projects/p6-limited-gpu-optimization/hf_steps.py --step nf4-sdpafix
python tools/gpu_lock_run.py python projects/p6-limited-gpu-optimization/llamacpp_steps.py --configs q4km q4km-kv8
```

Every step appends to `~/llm-lab/results/p6_steps.jsonl`.

## Decision path and measured results

**1. Plan.** `budget_plan.py` estimates bf16 at 2.88 GiB, int8 at 1.65 GiB, NF4 at 1.06 GiB and Q4_K_M at
0.87 GiB. The real Q4_K_M file is 1.04 GiB (~5.8 bpw), because llmlab's 4.85 bpw figure underestimates Qwen, which
keeps some tensors at Q6_K/Q8. So bf16 and int8 cannot fit, while NF4 and Q4_K_M might.

**2. HF track** (real output, trimmed to the key fields):

| step | status | PPL | prefill tok/s | decode tok/s | peak alloc GiB |
|---|---|---:|---:|---:|---:|
| reference (bf16, no cap) | ok | 9.029 | 1866 | 19.0 | 3.451 |
| bf16 | OOM: "Tried to allocate 2.88 GiB" at load | – | – | – | – |
| int8 | OOM: "Tried to allocate 1.66 GiB" at load | – | – | – | – |
| nf4 (default `sdpa`) | OOM: "Tried to allocate 192.00 MiB" | – | – | – | 1.369 |
| nf4-eager | OOM: "Tried to allocate 192.00 MiB" | – | – | – | 1.403 |
| **nf4-sdpafix** | **ok** | **9.802** | **5222** | **12.7** | **1.265** |
| offload (bf16, 1 GiB on GPU, 25 modules on CPU) | ok | 9.029 | 1278 | 2.06 | 1.446 |

Diagnosis of the NF4 failures:

- The first attempt OOMed in perplexity evaluation while allocating 148 MiB of fp32 logits for 256 positions ×
  151k vocab. Fix: `perplexity()` now runs the body once and applies `lm_head` in 64-position chunks.
- The rerun then failed at the 2,048-token speed test with exactly **192 MiB = 12 heads × 2048² × 4 B**. That is a
  materialised fp32 attention matrix. Both `eager` and Transformers' `sdpa` produce it, because `sdpa` falls back to
  the math kernel for GQA on this Windows wheel (Lesson 8.1).
- The `sdpa_repeat_kv` attention from `attn_impl_compare.py` uses the memory-efficient kernel. With it the model
  fits at 1.265 GiB, and prefill is 2.8× the uncapped bf16 reference.

**Offloading** preserves quality exactly but decodes ~9× slower (PCIe-bound, Lesson 13.4).

**3. llama.cpp track** (Q4_K_M, real output):

```text
config           PPL  GPU MiB   model     KV  compute  fits   pp512   tg128
q4km           9.567        0       0      0        0  None    6064   100.7
q4km-ub128     9.560        0       0      0        0  None    4793    97.7
q4km-kv8       9.573        0       0      0        0  None    4549   105.9
q4km-kv4    2439.299        0       0      0        0  None    4698   106.8
```

The memory columns are 0 because of a parser bug in this run: this llama.cpp build only prints buffer sizes with
`-v`, and it prints a 0.00 dry-run line first. `common.parse_llama_buffers` has since been fixed, but the fixed
run was cancelled, so **it has not yet been run on the reference machine**. A manual `-v` run of q4km at
`-c 4096 -ngl 99` logged:

- CUDA0 model 934.70 MiB, KV 112.00 MiB and compute 312.77 MiB, for a total of **1,359 MiB**, which fits.
- CPU_Mapped 125.19 MiB.

**q4_0 K+V cache is catastrophic** (PPL 2,439). Qwen2 has large K outliers and biases that 4-bit K cannot
represent. The `q4km-k8v4` config (8-bit K, 4-bit V) isolates this, but it has **not yet been run on the reference
machine**. A q8_0 KV cache costs nothing measurable in quality.

`-ngl` sweep (layers on GPU, of 28):

```text
config           PPL  GPU MiB   model     KV  compute  fits   pp512   tg128
ngl-0          9.563        0       0      0        0  None     803    26.3
ngl-7          9.562        0       0      0        0  None     958    26.7
ngl-14         9.561        0       0      0        0  None    1335    37.8
ngl-21         9.571        0       0      0        0  None    2034    64.4
ngl-28         9.565        0       0      0        0  None    4174   113.3
```

**Recommendation:** run llama.cpp Q4_K_M, all layers on the GPU, with the f16 or q8_0 KV cache. It gives:

- PPL 9.57, which is +6 % over bf16;
- tg ≈ 100–113 tok/s, which is 5–6× the bf16 HF reference;
- 1,359 MiB at a 4K context.

The best HF option is NF4 with the attention fix: PPL 9.80 and 12.7 tok/s.

## Extension ideas

- Run `q4km-k8v4` and a q8_0-K/q4_0-V sweep to confirm the K-outlier hypothesis.
- Try a 3-bit GGUF (Q3_K_M) or an imatrix quant, and IQ4_XS, to trade quality for headroom at 8K context.
- Find the largest context that fits in 1.5 GiB for each KV type.
- Add speculative decoding with Qwen2.5-0.5B as the draft (Lesson 8.4) and check that it still fits.

## Rubric

| Criterion | Points |
|---|---:|
| Budget plan predicted before loading, with errors explained | 15 |
| Each step measured (PPL, prefill, decode, peak VRAM) and logged with `save_result` | 25 |
| Failures diagnosed to a root cause (e.g. the 192 MiB attention matrix) | 20 |
| Final configuration fits the budget, with a measured margin | 20 |
| Quality/speed trade-off justified against the reference | 20 |

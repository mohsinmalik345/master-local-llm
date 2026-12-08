# Project 4 — KV-cache experiment

> **After:** Module 7. **Runs on:** CUDA GPU for Transformers parts; llama.cpp parts on CUDA/Metal/CPU.
> **Effort:** 4–6 hours.

## Goal

Measure, on your own hardware, how the KV cache behaves: memory vs context (1K–32K) and KV dtype, decode speed vs
context, accuracy vs KV precision, and throughput vs batch / parallel sequences — then write a recommendation for
KV precision and context limits.

## Background

Lessons 7.1–7.4 (formula, variants, optimisations, engine flags). Lesson 7.5 walks through the results below.

## Architecture

| File | Role |
|---|---|
| `kv_experiment_hf.py --part context|kvdtype|batch` | Transformers 5.25 experiments (K/V repeat fix for Windows SDPA on by default) |
| `kv_experiment_llamacpp.py --part memory|speed|ppl|parallel` | llama.cpp b12952: `llama-completion`, `llama-bench`, `llama-perplexity`, `llama-batched-bench`; reuses `parse_llama_log()` from M06 |
| `report.py` | Markdown tables + plots from `~/llm-lab/results/kv_cache_experiment.jsonl` |
| `tests/test_kvcache.py` | log-parser, paged allocator and scratch-cache tests (CPU) |

Every record is saved with `llmlab.measure.save_result("kv_cache_experiment", ...)`: model, precision, framework,
context, batch, KV dtype, generation settings, hardware.

## Step-by-step

1. Predict KV per token and at each context (`kv_sizes.py`, Lesson 7.2).
2. Run each part through the lock, one at a time (each < 5 min):
   ```bash
   python tools/gpu_lock_run.py python projects/p4-kv-cache-experiment/kv_experiment_hf.py --part context
   python tools/gpu_lock_run.py python projects/p4-kv-cache-experiment/kv_experiment_hf.py --part kvdtype
   python tools/gpu_lock_run.py python projects/p4-kv-cache-experiment/kv_experiment_hf.py --part batch
   python tools/gpu_lock_run.py python projects/p4-kv-cache-experiment/kv_experiment_llamacpp.py --part memory
   python tools/gpu_lock_run.py python projects/p4-kv-cache-experiment/kv_experiment_llamacpp.py --part speed
   python tools/gpu_lock_run.py python projects/p4-kv-cache-experiment/kv_experiment_llamacpp.py --part ppl
   python tools/gpu_lock_run.py python projects/p4-kv-cache-experiment/kv_experiment_llamacpp.py --part parallel
   python projects/p4-kv-cache-experiment/report.py --plots-dir projects/p4-kv-cache-experiment/plots
   ```
3. Compare measured vs predicted; explain each gap in a short write-up.

Needs `~/llm-lab/data/wikitext-2-raw-test.txt`, the Qwen2.5-0.5B GGUFs, and (for int4/int2 caches) `optimum-quanto`
and `hqq`.

## Expected output (reference machine, summary)

| Measurement | Result |
|---|---|
| KV bytes, Transformers 1K–32K | measured = predicted exactly (12.4 … 384.4 MiB) |
| KV buffer, llama.cpp f16/q8_0/q4_0 at 32K | 384 / 204 / 108 MiB (formula exact) |
| Decode tok/s at 0 → 32K depth (llama.cpp) | f16 95 → 93; q8_0 102 → 71; q4_0 113 → 70 |
| Decode tok/s, Transformers 1K → 32K | 27.4 → 21.8 |
| PPL wikitext-2 (f16 / q8_0 / K q8_0+V q4_0 / q4_0) | 12.87 / 13.03 / 13.10 / 108.2 |
| Transformers KV precision PPL (bf16 / hqq-int4 / quanto-int4 / int2 / fp8) | 11.95 / 22.3 / 23.3 / 522 / NaN |
| Aggregate decode, 1 → 16 sequences | llama.cpp 116 → 1,469 tok/s; Transformers 18.7 → 295 tok/s |

Full outputs and interpretation: Lesson 7.5. `report.py --plots-dir` (plot generation) is not yet run on the reference
machine.

## Extension ideas

KL divergence in llama.cpp (`--kl-divergence-base`); longer prefixes for `kvdtype`; a 7B model on a bigger GPU; a
clamped FP8 cache layer to fix the NaN overflow; `llama-server -np` latency under concurrent load.

## Evaluation rubric

| Criterion | Points |
|---|---|
| All seven parts run and are logged with full config | 25 |
| Predicted vs measured KV within 1% and gaps explained | 20 |
| Speed-vs-context curve explained with the roofline | 20 |
| Accuracy-vs-KV-precision analysis with a justified recommendation | 20 |
| Report with tables/plots, reproducible commands | 15 |

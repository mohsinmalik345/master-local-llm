# Lesson 7.5 — Lab: KV experiments

> **Track notes:** Transformers parts need CUDA; llama.cpp parts run on CUDA, Metal or CPU (`-ngl 0`). All scripts are
> in `projects/p4-kv-cache-experiment/` and log to `~/llm-lab/results/kv_cache_experiment.jsonl`.
> **Prerequisites:** Lessons 7.1–7.4. **Effort:** 3 hours.

## 1. Learning objectives

1. Measure KV memory at 1K–32K tokens in Transformers and llama.cpp and compare with the formula.
2. Measure decode speed vs context and explain the curve.
3. Measure the accuracy cost of lower KV precision (perplexity, KL, top-1 agreement).
4. Measure batch / parallel-sequence scaling, and choose a KV precision when accuracy matters.

## 2. Conceptual explanation

Predict → measure → explain the gap. KV size is exact arithmetic, so any mismatch is a bug in your understanding.
Speed and accuracy are empirical: the formulas give bounds and directions, the lab gives the numbers.

## 3. Internal mechanics

| Script / part | Engine tool | What it records |
|---|---|---|
| `kv_experiment_hf.py --part context` | `generate(cache=DynamicCache)` | exact K/V tensor bytes, peak, prefill and decode tok/s |
| `--part kvdtype` | `QuantizedCache` (fp8, quanto int4/int2, hqq int4) | PPL, KL vs BF16 cache, top-1 agreement |
| `--part batch` | batched `generate` | aggregate and per-sequence tok/s |
| `kv_experiment_llamacpp.py --part memory` | `llama-completion -lv 4` | KV buffer per `-ctk/-ctv` |
| `--part speed` | `llama-bench -d` | decode tok/s at KV depth |
| `--part ppl` | `llama-perplexity -ctk/-ctv` | wikitext-2 perplexity |
| `--part parallel` | `llama-batched-bench -npl` | aggregate decode tok/s vs sequences |

## 4. Mathematics

KV per token for Qwen2.5-0.5B: `2 × 24 × 2 × 64 × 2 B = 12,288 B` (FP16); q8_0 × 1.0625/2, q4_0 × 0.5625/2.
Decode roofline: `tok/s ≤ BW / (weights + KV(context))` = 134e9 / (0.99e9 + 12,288·n): 135 tok/s at n = 0,
96 tok/s at 32K.

## 5. Practical implementation (output on the reference machine)

**Memory, Transformers (BF16, 32 new tokens):**

```
   ctx | KV meas MiB KV pred MiB | peak alloc GiB | prefill tok/s | decode tok/s
  1024 |        12.4        12.4 |          0.983 |          3097 |         27.4
  2048 |        24.4        24.4 |          1.032 |         16506 |         28.8
  4096 |        48.4        48.4 |          1.122 |          8720 |         28.3
  8192 |        96.4        96.4 |          1.309 |          9368 |         27.3
 16384 |       192.4       192.4 |          1.682 |          7992 |         30.7
 32768 |       384.4       384.4 |          2.429 |          5950 |         21.8
```

(1K prefill includes first-call warm-up.) **Memory, llama.cpp (MiB):** f16 / q8_0 / q4_0 = 12.0 / 6.4 / 3.4 at 1K and
384 / 204 / 108 at 32K — exact formula matches at every context (full table: Lesson 6.3 §5.2).

**Decode speed vs KV depth, llama.cpp (`llama-bench -n 64 -fa 1`, 2 reps):**

```
  f16   d0: 95  d1024: 92  d4096: 88  d8192: 104  d16384: 106  d32000: 93
  q8_0  d0: 102  d1024: 103  d4096: 105  d8192: 99  d16384: 89  d32000: 71
  q4_0  d0: 113  d1024: 109  d4096: 102  d8192: 99  d16384: 86  d32000: 70
```

**Perplexity (wikitext-2, `-c 2048`, 20 chunks, FP16 weights):**

```
  K f16   V f16    PPL = 12.8698 +/- 0.2496
  K q8_0  V q8_0   PPL = 13.0307 +/- 0.25341
  K q8_0  V q4_0   PPL = 13.0988 +/- 0.2547
  K q4_0  V q4_0   PPL = 108.2357 +/- 2.8538
```

**Transformers KV precision** (1,024-token prefix, 256 decode steps × 4 windows): BF16 PPL 11.95; quanto-int4 23.3
(KL 0.63, top-1 62.9%); hqq-int4 22.3 (KL 0.59, 65.7%); quanto-int2 522; fp8 NaN (unclamped overflow, Lesson 7.3 §5.3).

**Parallel sequences, llama.cpp (`llama-batched-bench`, prompt 512, gen 64):**

```
  KV f16   B=1  115.7 tok/s   B=2  261.2   B=4  482.9   B=8  836.8   B=16 1469.4  (91.8 per sequence)
  KV q8_0  B=1  110.6 tok/s   B=2  253.4   B=4  460.0   B=8  783.1   B=16 1276.3  (79.8 per sequence)
```

**Batched generate, Transformers (prompt 512, 32 new):** aggregate 18.7 → 50.5 → 81.1 → 165.9 → 295.1 tok/s for batch
1 → 16; peak memory 0.96 → 1.31 GiB.

`python projects/p4-kv-cache-experiment/report.py --plots-dir ...` regenerates tables and plots from the JSONL
(report.py's plotting path is not yet run on the reference machine; its table output was).

## 6. Performance implications

- **Memory** follows the formula exactly in both engines; quantized KV saves exactly 47% (q8_0) / 72% (q4_0).
- **Decode vs context:** at short context this 0.5B model is overhead-bound (~95–110 tok/s, below the 135 roofline);
  at 32K f16 reaches its bandwidth roofline (93 vs 96). Quantized KV is *slower* at 16–32K here: dequantization in
  the attention kernel costs more than the saved bytes for so small a cache. For large models with large caches the
  balance flips. Transformers' 22–30 tok/s is Python/launch-bound, and falls at 32K as attention grows.
- **Accuracy:** keys are the sensitive half. q8_0 K/V: +1.25% PPL; 4-bit V with 8-bit K: +1.8%; 4-bit K: 8× PPL.
- **Concurrency:** 16 parallel sequences give 12.7× (llama.cpp) and 15.8× (Transformers) aggregate throughput while
  KV grows linearly; per-sequence speed drops only 20%.

### Choosing KV precision when accuracy matters

1. Default to FP16/BF16 if memory allows. 2. If memory-bound, use 8-bit (q8_0 / FP8 with proper scaling) for K and V.
3. Need more? Lower **V** first (K q8_0 + V q4_0). 4. Never lower K to 4-bit without measuring KL/PPL on your model and
task — and re-measure at your real context length. 5. Accept a setting only if PPL rises < ~1–2% and task accuracy
(M12) is unchanged.

## 7. Experiments

Repeat `--part ppl` with `--gguf q4_k_m` (weight + KV quantization compound?); `--part kvdtype --prefix 4096`; and
`--part speed --depths 0 65536` on a larger model if you have the VRAM.

## 8. Common mistakes

Comparing PPL across protocols (llama-perplexity vs teacher-forced Transformers windows); one noisy rep (laptop clocks
vary ±10%: f16 d8192 > d0 above); forgetting `--fit off` / `-fa on`; benchmarking while another job holds the GPU.

## 9. Best practices

Log every run with `save_result` (config + hardware); use ≥ 3 reps for speed; evaluate KV precision with KL *and* a task
metric; keep weights at FP16 when isolating the KV effect.

## 10. Knowledge checks

1. Why did q8_0 KV make decode slower at 32K here? 2. Which half of the cache should be quantized first, and why?
3. From the batched-bench table, what limits per-sequence speed at B = 16?

<details><summary>Answers</summary>

1. The cache (0.2–0.4 GiB) is small next to the weights; FA dequantization adds compute that outweighs the bandwidth
   saved. 2. V; keys have outlier channels that 4-bit block scales cannot represent (PPL 12.9 → 108).
3. Each sequence reads its own KV and the batch adds compute per step; weights are shared, so aggregate rises ~linearly
   until compute/KV reads dominate.
</details>

## References

- llama.cpp tools (`llama-bench`, `llama-perplexity`, `llama-batched-bench`), https://github.com/ggml-org/llama.cpp
- Liu et al., *KIVI* (2024), https://arxiv.org/abs/2402.02750 ; Hooper et al., *KVQuant* (2024), https://arxiv.org/abs/2401.18079
- Merity et al., *Pointer Sentinel Mixture Models* (WikiText), https://arxiv.org/abs/1609.07843

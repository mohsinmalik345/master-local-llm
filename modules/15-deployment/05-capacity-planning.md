# Lesson 15.5 — Capacity planning

> **Track notes:** All tracks; `code/capacity_planner.py` runs on CPU in under a second. **Prerequisites:** 6.1–6.4,
> 7.2, 13.1, 15.2. **Effort:** 1.5 h.

## 1. Learning objectives

1. Convert "N users" into concurrent sequences with Little's law.
2. Size KV memory per session with `llmlab.vram` and find the largest batch a GPU can hold.
3. Estimate per-user and aggregate decode speed under batching, and the number of replicas needed.

## 2. Conceptual explanation

Users do not generate all the time: they read and type. What occupies the GPU is the number of **concurrent
sequences**. Each concurrent sequence costs **KV memory** (its context) and a share of each decode step. Because decode
is bandwidth-bound (Module 3.4), one step reads the weights once for *all* sequences in the batch: aggregate throughput
grows with batch size, while per-user speed falls slowly as KV reads grow — until memory runs out or per-user speed
drops below the target.

## 3. Internal mechanics

`capacity_planner.py` (heuristic, calibrate with a load test):

```
step_time(b)  = (W + b · KV_seq/2) / (BW · efficiency)     # avg sequence half-full; efficiency ≈ 0.5–0.85 (Module 13)
memory(b)     = W + b · KV_seq + overhead
max batch     = largest b with memory ≤ VRAM and 1/step_time ≥ target tok/s
gen time      = out_tokens · step_time
concurrent    = users · gen / (gen + think)                  # Little's law
replicas      = ceil(concurrent / max batch)
```

It ignores prefill compute and the compute-bound regime at very large batches (where step time stops being
bandwidth-dominated), so treat results as an upper bound for memory-limited batches.

## 4. Mathematics

**Little's law:** L = λ·W (average items in system = arrival rate × time in system). A user cycle = generation time +
think time; fraction generating = gen/(gen + think).

**Worked example (planner output).** Llama-3.1-8B Q4_K_M on 24 GiB, 936 GB/s, 50 users, 4K context, 300 output tokens,
30 s think, target 15 tok/s. KV per session = 2 × 32 × 8 × 128 × 2 B × 4,096 = 0.5 GiB. Weights 4.53 GiB → (24 − 4.53 −
1.0)/0.5 ≈ 36 sessions fit. Step time at b = 36: (4.53 + 9) GiB / (936 × 0.6 GB/s) ≈ 25.9 ms → 38.6 tok/s per user,
1,391 tok/s aggregate. Generation 300 × 25.9 ms = 7.8 s; concurrent = 50 × 7.8/37.8 = 10.3 → 1 replica. For 500
users: 103 concurrent → 3 replicas.

## 5. Practical implementation

```bash
python modules/15-deployment/code/capacity_planner.py
python modules/15-deployment/code/capacity_planner.py --users 500
python modules/15-deployment/code/capacity_planner.py --model Qwen2.5-0.5B --format q4_k_m --vram 6 --bw 134 --users 20
python modules/15-deployment/code/capacity_planner.py --model Llama-3.1-70B --vram 24
```

Output on the reference machine (CPU calculation):

```
Llama-3.1-8B q4_k_m, 24 GiB @ 936 GB/s, 50 users, ctx 4096, 300 out tokens, think 30s, target 15 tok/s, KV fp16
  weights 4.53 GiB, KV per session 0.500 GiB
  per replica: max batch 36, 38.6 tok/s/user, 1391 tok/s aggregate
  generation 7.8 s/request -> 10.3 concurrent sequences (Little's law)
  => 1 replica(s)
Llama-3.1-8B q4_k_m, 24 GiB @ 936 GB/s, 500 users, ...
  generation 7.8 s/request -> 102.8 concurrent sequences (Little's law)
  => 3 replica(s)
Qwen2.5-0.5B q4_k_m, 6.0 GiB @ 134.0 GB/s, 20 users, ctx 4096, 300 out tokens, think 30s, target 15 tok/s, KV fp16
  weights 0.28 GiB, KV per session 0.047 GiB
  per replica: max batch 100, 28.6 tok/s/user, 2855 tok/s aggregate
  generation 10.5 s/request -> 5.2 concurrent sequences (Little's law)
  => 1 replica(s)
Llama-3.1-70B q4_k_m, 24.0 GiB @ 936 GB/s, 50 users, ctx 4096, ...
  weights 39.83 GiB, KV per session 1.250 GiB
  NOT FEASIBLE on one GPU at this target: smaller quant, quantized KV, shorter context or split
```

The 0.5B row's 2,855 tok/s aggregate is a bandwidth bound only; at batch 100 a 20-SM laptop GPU becomes
compute-bound well before that. Validate with the P7 concurrency test (not yet run on the reference machine).

## 6. Performance implications

Levers in order of cost: quantized KV (`--kv-dtype q8_0` halves KV → ~2× sessions), shorter context, smaller weight
format, prefix caching for shared system prompts, then more replicas (DP) or a bigger GPU. Per-user speed falls with
batch; set the target from the product requirement (reading speed ≈ 5–10 tok/s; agents may need far more).

## 7. Experiments

1. Rerun the 8B example with `--kv-dtype q8_0` and `--context 16384`; explain both changes in max batch.
2. Measure P7 aggregate tok/s at concurrency 1, 4, 8 and fit `--efficiency` so the planner matches.

## 8. Common mistakes

- Planning for registered users instead of concurrent sequences.
- Forgetting KV per session grows with context and is reserved per slot (llama-server divides `-c` by `-np`).
- Treating bandwidth bounds as achievable throughput.

## 9. Best practices

- Plan with arithmetic, verify with a load test at the target concurrency, keep 20–30% headroom.
- Record TTFT p95 and per-user tok/s at peak, not just aggregate tok/s.

## 10. Knowledge checks

1. 200 users, 6 s generation, 54 s think: concurrent sequences?
2. KV per 8K session for Qwen2.5-7B (28 layers, 4 KV heads, head_dim 128, FP16)?

<details><summary>Answers</summary>

1. 200 × 6/60 = 20.
2. 2 × 28 × 4 × 128 × 2 B × 8,192 = 448 MiB.

</details>

## References

- Little, *A Proof for the Queuing Formula: L = λW*, Operations Research 1961. https://doi.org/10.1287/opre.9.3.383
- Kwon et al., PagedAttention/vLLM, 2023. https://arxiv.org/abs/2309.06180
- Pope et al., *Efficiently Scaling Transformer Inference*, 2022. https://arxiv.org/abs/2211.05102
- vLLM engine arguments. https://docs.vllm.ai/en/latest/configuration/engine_args.html

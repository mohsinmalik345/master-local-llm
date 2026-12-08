# Lesson 8.5 — What improves what

> **Track notes:** A synthesis lesson. `evidence_table.py` is CPU-only and reads the results the previous lessons saved
> (run them first on your machine; on a different track your ratios will differ — that is the point). **Prerequisites:**
> 8.1–8.4, 7.3 (KV optimisations), 5.x (quantization). **Effort:** 2 hours.

## 1. Learning objectives

1. For every inference optimisation in Modules 5–8, state its effect on **prefill speed, decode speed, TTFT,
   inter-token latency, throughput and VRAM** — including the cases where it does nothing or makes things worse.
2. Name the hardware and workload conditions each effect depends on (batch size, prompt/output lengths, prefix reuse,
   GPU generation, runtime overhead, memory headroom).
3. Use a simple latency model to predict which optimisation matters for a given scenario, then verify with the
   module's measurements.
4. Avoid the "stack every optimisation" fallacy: build a plan from a diagnosed bottleneck (Lesson 13.4).

## 2. Conceptual explanation

### 2.1 Six metrics, two phases, one budget

Every request has a **prefill** (process the prompt, produce the first token — compute-bound when batched or long) and
a **decode** (one token per step — memory-bandwidth- or overhead-bound at small batch). The user sees:

- **TTFT** (time to first token) = queueing + prefill (+ draft prefill, + KV transfer if disaggregated).
- **ITL** (inter-token latency) = one decode step, including interference from other requests' prefills.
- **E2E** = TTFT + (output tokens − 1) × ITL.

The operator sees **throughput** (tokens/s across all users) and **VRAM** (what fits: model, KV for all active
sequences, activations, buffers). Optimisations move these in different directions. Batching raises throughput and
raises ITL; speculative decoding lowers ITL at batch 1 and lowers throughput at large batch; quantization frees VRAM
and speeds decode but can slow prefill.

### 2.2 No optimisation improves everything

That sentence is the lesson. The table in §3 has a "hurts" or "no effect" entry in almost every row. When a vendor
claims "2× faster", ask: which metric, which phase, which batch size, which prompt length, which GPU, compared with
what baseline?

## 3. Internal mechanics — the technique table

Legend: **↑↑** large improvement, **↑** some, **≈** no meaningful effect, **↓** worse, **↓↓** much worse.
"VRAM ↑" means *more VRAM available* (less used). Evidence column cites this course's measurements on the reference
machine (RTX 1000 Ada laptop) where we have them; otherwise the source.

| Technique | Prefill speed | Decode speed (b=1) | TTFT | ITL | Throughput | VRAM | Depends on / evidence |
|---|---|---|---|---|---|---|---|
| Fused attention (FlashAttention, cuDNN, mem-efficient) | ↑↑ at long prompts; ≈ at < 512 tok | ≈ (↑ with split-KV at very long ctx) | ↑↑ long prompts | ≈ | ↑ (bigger batches fit) | ↑↑ prefill activations O(N) not O(N²) | prompt length; backend actually dispatched. 8.1: cuDNN vs math 79× (2K) – 500× (8K) faster attention, 8.4 GiB → 14 MiB |
| SDPA backend choice (cuDNN vs efficient vs math) | ↑ to ↓↓ | ≈ | same as prefill | ≈ | ≈ | ↑↑ vs math | GPU arch, torch build. 8.1: default picked `efficient` (half cuDNN's speed); HF GQA path fell back to **math** on Windows |
| PagedAttention (paged KV) | ≈ | ≈ (tiny indirection cost) | ↑ under load (more admitted) | ≈ | ↑↑ when KV-bound | ↑↑ (KV waste 62 % → 1 %) | output-length variance; concurrency. 8.2 simulator: 689 → 1,273 tok/s at the same KV pool |
| Continuous batching | ≈ | ≈ (single user) | ↑↑ under load | ↓ slightly (bigger batches) | ↑↑ | needs paged KV | only with concurrent requests. 8.2: 1.41× HF static, 1.9× in the simulator |
| Static batching (b>1) vs b=1 | ↑ | ↓ per user | ↓ (waits for batch) | ≈/↓ | ↑↑ | ↓ (KV × b) | 8.2: 22 → 182 tok/s total; 53 % padded work |
| Chunked prefill | ≈ (± few %) | ≈ | ↓ slightly for the long prompt | ↑↑ p99 for others | ≈ | ↑ (smaller activation peak) | long prompts mixed with streaming users. 8.2 sim: ITL p99 55 → 36 ms |
| Prefix caching | ↑↑ for cached part | ≈ | ↑↑ when prefix repeats | ≈ | ↑ | ↓ (holds blocks) | hit rate, block size, byte-identical prefixes |
| Fused kernels (RMSNorm, SwiGLU, RoPE, QKV) | ↑ | ↑ (fewer launches/bytes) | ↑ | ↑ | ↑ | ≈ | runtime; Hub kernels need triton on Windows (8.3) |
| CUDA graphs | ≈ | ↑↑ when launch-bound (small models, b=1) | ≈ | ↑↑ | ↑ | ↓ (static buffers per captured shape) | overhead share; 8.3 measurements |
| torch.compile (Inductor) | ↑ | ↑↑ with static cache | ↓↓ first call (compile) | ↑ | ↑ | ≈/↓ | needs triton; **failed on the reference Windows machine** (8.3) |
| Static KV cache | ≈ | ↑ (no reallocation) | ≈ | ↑ | ≈ | ↓ (pre-allocates max length) | 8.3: 21.7 → 26.2 tok/s in eager HF |
| Speculative decoding (draft model) | ≈ | ↑↑ if α high and c small; ↓ otherwise | ↓ slightly (draft prefill) | ↑ or ↓ | ↓ at large batch | ↓ (draft weights + KV) | runtime overhead (c), acceptance. 8.4: 0.96× (α 0.93, c 0.89) and 0.57× in HF |
| Prompt lookup / n-gram | ≈ | ↑↑ on copy-heavy output; ≈/↓ otherwise | ≈ | ↑ | ↓ at large batch | ≈ | output overlaps input. 8.4: 2.42× on code edit, 0.92× on free text |
| MTP heads | ≈ | ↑ (1.5–1.8× reported) | ≈ | ↑ | ≈/↓ at large batch | ↓ (head weights) | model must ship MTP; DeepSeek-V3 report: 85–90 % 2nd-token acceptance, 1.8× TPS |
| Disaggregated prefill/decode | ≈ per GPU | ≈ | tunable (↑ with dedicated prefill pool) | ↑↑ tail stability | **≈ (vLLM docs: does not improve throughput)** | ↓ (two pools, KV in flight) | multi-GPU, fast interconnect |
| Weight quantization (4-bit) | ↓ to ≈ (dequant; 13.1: nf4 1.2–1.9× slower GEMM at M ≥ 16) | ↑↑ when bandwidth-bound (13.1: nf4 GEMV 3× faster at M=1) | ↓ slightly | ↑ | ↑ (more KV room) / ↓ at large batch | ↑↑ (~3.5–4× smaller weights) | kernel quality (Marlin/ExLlama/llama.cpp vs bnb), batch size; quality loss (Module 12) |
| KV-cache quantization (q8_0/fp8) | ≈ | ↑ at long ctx | ≈ | ↑ at long ctx | ↑ (more sequences) | ↑ KV ×2 (q4: ×3.5) | context length; small quality cost; needs flash-attn in llama.cpp for quantized V |
| CPU offload (partial) | ↓↓ | ↓↓ | ↓↓ | ↓↓ | ↓↓ | ↑↑ (it fits) | PCIe bandwidth; offload is a capacity fix, never a speed fix |

### 3.1 Dependencies that flip the sign

- **Batch size.** At batch 1 decode is memory/overhead-bound: quantization, CUDA graphs and speculation help; at batch
  64 it is closer to compute-bound: dequantization overhead and rejected speculative tokens cost real time.
- **Prompt vs output length.** RAG (4K-token prompts, 200-token answers) is TTFT/prefill-dominated: fused attention,
  prefix caching, chunked prefill. Chat (300-token prompts, 500-token answers) is decode-dominated.
- **Runtime overhead.** In eager Transformers on a laptop, a 0.5B model is launch-bound (Lesson 13.4: GPU busy 23 %):
  bandwidth optimisations do little until overhead is removed. In llama.cpp the same model is bandwidth-bound.
- **GPU generation.** FP8 tensor cores need Ada/Hopper+ (cc ≥ 8.9); FA3 needs Hopper; FA2 needs Ampere+; on older GPUs
  the fused-attention row shrinks to the memory-efficient kernel.
- **Memory headroom.** When VRAM is the constraint, any technique that saves memory (quantization, KV quantization,
  paged KV) is worth more than any speed trick, because it decides whether the model runs on the GPU at all.

## 4. Mathematics — a latency model to reason with

Variables: `N_p` prompt tokens, `N_o` output tokens, `R_p` prefill tokens/s, `t_d(B)` decode step time at batch `B`,
`q` queueing delay, `h` prefix-cache hit fraction, `S` speculative speed-up.

```
TTFT ≈ q + (1 − h)·N_p / R_p
ITL  ≈ t_d(B) / S                      (S = 1 without speculation)
E2E  ≈ TTFT + (N_o − 1)·ITL
Throughput ≈ B / t_d(B)                 (decode-dominated, steady state)
t_d(B) ≈ t_overhead + max(W/BW + B·k·L/BW,  B·2·params/P)     (roofline: bytes vs FLOPs)
```

**Worked example — which optimisation matters?** Qwen2.5-1.5B Q4_K_M in llama.cpp on the reference GPU: prefill
≈ 3,000 tok/s (order of magnitude from Module 9 measurements), decode ≈ 70 tok/s (ITL 14 ms).

- *RAG, single user:* N_p = 4,000, N_o = 150, h = 0. TTFT = 4,000/3,000 = 1.33 s; decode = 149 × 14 ms = 2.1 s.
  E2E 3.4 s, 39 % prefill. A 2× decode speed-up saves 1.0 s; prefix caching of a 3,000-token shared document
  (h = 0.75) saves 1.0 s of TTFT *and* improves perceived latency more (first token after 0.33 s).
- *Chat, single user:* N_p = 300, N_o = 500. TTFT = 0.1 s, decode = 7 s. Only decode matters: quantization level,
  speculation with a cheap draft or n-gram lookup (if the output copies the input), CUDA graphs.
- *20 concurrent users:* throughput matters: continuous batching + paged KV are worth 1.4–2× (8.2); speculation would
  likely hurt; KV quantization lets more sequences fit.

## 5. Practical implementation — the evidence table

[`code/evidence_table.py`](code/evidence_table.py) reads the JSONL results that Lessons 8.1–8.4 saved through
`llmlab.measure.save_result` and prints before/after numbers for each technique.

```bash
python modules/08-inference-optimization/code/evidence_table.py
```

Output on the reference machine (after running the Module 8 scripts):

```text
`evidence_table.py` has not yet been run on the reference machine after the final 8.1–8.4 runs; run it to print the table from your own `m08_*` results. The individual measurements are in Lessons 8.1–8.4.
```

`ratio > 1` means better (lower ms or higher tok/s). Read the extremes: fused attention is worth two to three orders
of magnitude at long prompts *for attention itself* (the whole model's prefill gains less, because the MLPs are
unchanged); `torch.compile backend="cudagraphs"` made this Windows setup **3× slower**; speculation ranged from 2.4×
faster to 1.75× slower depending on the task and the runtime. All three are the "same" optimisations that
blog posts report as uniformly positive.

### 5.1 Profiler-based comparison recipe

When you evaluate any row of the table on your own system, compare **profiles**, not just timings:

```python
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    run_workload()            # same inputs for A and B, after warm-up
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

Check three things: (1) the kernel you expected actually ran (8.1 found `_scaled_dot_product_attention_math` under
`attn_implementation="sdpa"`); (2) GPU busy time vs wall time (overhead, Lesson 13.3); (3) where the remaining time
went (the next bottleneck).

## 6. Performance implications — three scenario plans

| Scenario | Bottleneck (diagnose first) | Do | Skip |
|---|---|---|---|
| Laptop, one user, chat, 1.5B model | decode: bandwidth (llama.cpp) or overhead (HF eager) | llama.cpp/Ollama with Q4_K_M–Q6_K, flash attention on, full GPU offload; CUDA graphs are on by default there | continuous batching, disaggregation, draft-model speculation on HF |
| Laptop, RAG over long documents | TTFT: prefill + attention; VRAM for long KV | fused attention, KV q8_0, prefix/slot cache reuse, chunked micro-batches (`-ub`) | speculative decoding (output is short) |
| Workstation server, 20 users, 8B model | throughput + ITL p99; KV capacity | vLLM/SGLang/llama-server with paged KV + continuous batching, chunked prefill, prefix caching, FP8/INT4 weights, KV FP8 | speculation at high load, CPU offload |

## 7. Experiments

1. Re-run all Module 8 scripts on your hardware and regenerate the evidence table. Which signs differ from the
   reference machine? Explain each with the dependency list in §3.1.
2. Pick the RAG scenario and measure TTFT with and without llama-server's prompt cache (`cache_prompt: true` and a
   repeated 3,000-token prefix). Compare with the model in §4.
3. Extend `evidence_table.py` with the Module 13 quantized-kernel results (`m13_quant_kernels`) to add the
   prefill-vs-decode quantization row from your own data.
4. Write your own "what improves what" row for a technique not covered (e.g. sliding-window attention, MoE expert
   offload) with evidence.

## 8. Common mistakes

- Stacking optimisations without re-measuring after each: some cancel (speculation + large batch), some conflict
  (CUDA graphs + dynamic shapes → recapture), some silently do not apply (FlashAttention not compiled in).
- Optimising throughput when the users feel TTFT/ITL, or the reverse.
- Treating CPU offload as a performance optimisation — it is a capacity fallback.
- Quoting a speed-up without the batch size, lengths and baseline.
- Forgetting VRAM side-effects: draft models, static caches, CUDA-graph pools and prefix caches all hold memory.

## 9. Best practices

- Start from the diagnosed bottleneck (Lesson 13.4) and the scenario's metric; pick the row(s) that move *that* metric.
- Change one thing at a time; keep a results log (`save_result`) and regenerate an evidence table.
- Prefer mature runtimes that already combine the right defaults (llama.cpp for single-user local; vLLM/SGLang for
  serving) over hand-rolled stacks.
- Re-validate quality whenever an optimisation changes numerics (quantization, KV quantization, speculative sampling
  with non-exact acceptance in some engines).

## 10. Knowledge checks

1. Which two optimisations in the table can *lower* throughput while improving single-user latency?
2. Why does FlashAttention not change decode speed much at 1K context?
3. A RAG app has TTFT 2.5 s and E2E 3.0 s. Which three rows would you try first?
4. Give two conditions under which 4-bit weight quantization makes a system *slower*.
5. Disaggregated prefill does not raise throughput. Then why do large deployments use it?
6. *Implementation:* add a row to `evidence_table.py` for the static-vs-continuous ITL p99 from
   `batching_simulator.py` (save its results with `save_result` first).

<details>
<summary>Answers</summary>

1. Speculative decoding (wasted verification at large batch, draft memory) and disaggregation (more GPUs per token
   in some configurations; at best equal throughput). Also CUDA graphs can reduce max batch through memory.
2. Decode has one query row; there is no N×N matrix to avoid, and at 1K tokens the KV read is small compared with
   the weight read, which dominates the step.
3. Prefix caching (if documents/system prompts repeat), fused attention/backend check, chunked prefill or a faster
   prefill configuration (larger micro-batch, compute-efficient quantization) — TTFT is 83 % of E2E.
4. Large batch or long prefill (compute-bound GEMMs pay dequantization: 13.1 measured 1.2–1.9× slower), and runtimes
   with poor 4-bit kernels (e.g. bnb at M ≥ 16). Also when it forces a slower kernel path or prevents compilation.
5. To isolate prefill from decode so tail ITL stays low and TTFT/ITL can be scaled independently to meet latency
   SLOs; the cost is extra hardware and KV transfer.
6. In `batching_simulator.main`, call `save_result("m08_batching_sim", r, {"rate": rate, "policy": r["policy"]})` for
   each run, then read it in `evidence_table.py` and compare `itl_ms_p99` of the chunked vs unchunked policies.

</details>

## References

- Pope et al. *Efficiently Scaling Transformer Inference*, 2022 (latency/throughput trade-offs, arithmetic intensity).
  https://arxiv.org/abs/2211.05102
- Kwon et al. (PagedAttention) https://arxiv.org/abs/2309.06180 ; Agrawal et al. (Sarathi-Serve) https://arxiv.org/abs/2403.02310
- Dao et al. (FlashAttention 1/2/3) https://arxiv.org/abs/2205.14135 , https://arxiv.org/abs/2307.08691 , https://arxiv.org/abs/2407.08608
- Leviathan et al. (speculative decoding) https://arxiv.org/abs/2211.17192
- DeepSeek-V3 Technical Report (MTP) https://arxiv.org/abs/2412.19437
- vLLM docs, disaggregated prefill: https://docs.vllm.ai/en/stable/features/disagg_prefill/
- Lessons 8.1–8.4 and 13.1–13.4 of this course for the measurements cited.

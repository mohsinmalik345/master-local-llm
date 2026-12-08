# Lesson 16.2 — Optimization profiles A–F

> **Track notes:** `code/profile_table.py` runs everywhere (pure Python, < 1 s). llama.cpp commands are given
> for the build installed in this course (b12952) and run on NVIDIA Windows/Linux, WSL2, Apple (Metal build) and
> CPU (`-ngl 0`). vLLM commands are 🔒 **Requires: Linux or WSL2 + a supported GPU with vLLM installed** — vLLM
> is not installed on the reference machine, so its flags are written from the official engine-arguments page
> (latest docs as of December 2026) and are **unverified-here**. Transformers snippets were checked
> against the installed transformers 5.25.1 source. Configurations for 8/12/24 GiB, 2×24 GiB, Apple and CPU-only
> machines are *computed*, not measured; measured numbers are from the 6 GiB reference GPU and are labelled.
> **Prerequisites:** Lesson 16.1, M07, M09, M14, M15. **Effort:** 2–3 hours.

## 1. Learning objectives

After this lesson you can:

1. Name the six optimisation profiles — **A** maximum accuracy, **B** balanced, **C** minimum VRAM, **D** maximum
   throughput, **E** long context, **F** CPU/GPU hybrid — and state each one's objective, primary metric and what
   it sacrifices.
2. Translate a profile into concrete settings for llama.cpp (`llama-server`), vLLM (`vllm serve`) and
   Transformers, for six hardware classes: 8 GiB, 12 GiB, 24 GiB, 2×24 GiB, Apple 32 GB unified memory and a
   CPU-only 32 GB machine.
3. Back every configuration with numbers — weights, KV cache, total, maximum context, maximum concurrent
   sequences and a decode upper bound — computed with `llmlab.vram`, and say which numbers are exact and which
   are heuristics.
4. Adapt a profile when the hardware, model, context or user count changes, using two exchange rates: *bytes of
   weights ↔ tokens of context* and *tokens of context ↔ concurrent sequences*.

## 2. Conceptual explanation

### 2.1 What a profile is

A **profile** is a named objective plus the default answers it implies to the seven questions of lesson 16.1.
It is a starting configuration, not a final one: you still measure. Profiles exist because most real requests
fall into a few recurring shapes ("it must be as good as the cloud model", "it must run on this old laptop",
"twenty people will use it at once"), and each shape pulls the same levers in the same direction.

| Profile | Objective | Primary metric | Main levers | What you give up |
|---|---|---|---|---|
| **A** Maximum accuracy | Behave as close as possible to the reference (16-bit) model you validated | KLD vs 16-bit ≈ 0; task eval unchanged | BF16/FP16 or 8-bit weights; FP16 KV; deterministic decoding for eval | Model size per GiB; speed; context |
| **B** Balanced | Best quality per GiB at acceptable speed | Task eval per GiB; decode tok/s ≥ target | 4–6-bit weights (Q4_K_M–Q6_K, AWQ/GPTQ int4); the *largest* model that fits at ≥ 4 bits; 8-bit KV if needed | Some fidelity (KLD 0.01–0.03 range) |
| **C** Minimum VRAM | Run *at all* in the smallest memory | Fits; eval still above the bar | ≤ 3.9-bit weights (Q3_K_M, IQ3, Q2_K, IQ2 with imatrix); 8-bit KV; short context; one sequence | Quality (often a lot); context |
| **D** Maximum throughput | Most tokens/s across many concurrent users | Aggregate tok/s at a latency SLO; requests/s | vLLM/SGLang continuous batching; FP8/AWQ weights; FP8 KV; prefix caching; many sequences; moderate context | Single-stream latency; operational simplicity |
| **E** Long context | Hold very long prompts/conversations | Max context that fits; retrieval accuracy at that length | GQA/MLA/sliding-window models; 8-bit KV; FlashAttention; chunked prefill; RoPE scaling only where documented | Concurrency; decode speed (KV reads); prefill time |
| **F** CPU/GPU hybrid | Run a model larger than VRAM | Decode tok/s with the split | llama.cpp `-ngl N`, `-ot`, `--cpu-moe`/`-ncmoe`; MoE models; fast RAM | Speed (RAM bandwidth sets it) |

Profiles combine: "E + B" (long context, balanced weights) and "D + B" (throughput with int4 weights) are
common. A and C are opposite ends of the same axis.

### 2.2 The hardware classes

| Key | Example hardware | Usable memory (as modelled) | Bandwidth (datasheet) | Notes |
|---|---|---|---|---|
| `ref6g` | Reference: RTX 1000 Ada Laptop 6 GiB | 5.5 GiB | 134 GB/s (measured copy) | This course's machine |
| `8g` | RTX 4060 8 GB | 7.5 GiB | 272 GB/s | Most common consumer card |
| `12g` | RTX 3060 12 GB | 11.5 GiB | 360 GB/s | |
| `24g` | RTX 4090 | 23.5 GiB | 1,008 GB/s | Ada: FP8 tensor cores |
| `2x24g` | 2× RTX 3090 over PCIe | 47 GiB | 936 GB/s each | 3090 supports an NVLink bridge; 4090 does not |
| `apple32` | Apple M4 Pro, 32 GB unified | ~20.9 GiB | 273 GB/s | GPU gets ~65–75 % of RAM by default (`iogpu.wired_limit_mb` raises it) |
| `cpu32` | Desktop/laptop CPU, 32 GB DDR5-5600 dual channel | ~24 GiB | 89.6 GB/s peak | OS + apps keep the rest |

"Usable" subtracts 0.5 GiB per GPU for the desktop and driver; the calculator also adds 0.6 GiB of CUDA
context/library overhead per GPU (0.3 GiB for Metal/CPU) — heuristics from M06 that you should calibrate.

## 3. Internal mechanics

### 3.1 The same lever has different names in each runtime

| Lever | llama.cpp `llama-server` (b12952, verified with `--help`) | vLLM (docs, unverified-here) | Transformers 5.25 (verified in source) |
|---|---|---|---|
| Weight format | choose the GGUF file (`-m file.gguf` or `-hf user/repo:Q4_K_M`) | checkpoint format (AWQ/GPTQ/FP8 repos) or `--quantization fp8` | `dtype=torch.bfloat16`, `quantization_config=BitsAndBytesConfig(...)` |
| Context | `-c N` (default 0 = model's trained length) | `--max-model-len N` | implicit (cache grows) |
| KV precision | `-ctk q8_0 -ctv q8_0` (f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1) | `--kv-cache-dtype fp8` | `generate(..., cache_implementation="quantized", cache_config={"backend": "quanto", "nbits": 4})` |
| Flash attention | `-fa on|off|auto` (needed for quantized V cache) | automatic backend choice | `attn_implementation="sdpa"` (default) |
| GPU layers | `-ngl N|auto|all` (default auto) | — | `device_map="auto"`, `max_memory={...}` |
| MoE experts on CPU | `--cpu-moe`, `-ncmoe N`, `-ot <regex>=CPU` | — | — |
| Concurrency | `-np N` slots, continuous batching on by default, `--kv-unified-per-slot N` | `--max-num-seqs N`, `--max-num-batched-tokens N` | batch dimension of `generate` |
| Memory reservation | `--fit on` (default): adjusts unset args to fit; `-fitt` margin per device (default 1024 MiB) | `--gpu-memory-utilization 0.9`: preallocates weights + a KV pool up to that fraction | allocates on demand |
| Multi-GPU | `-sm layer|row|tensor` (tensor EXPERIMENTAL), `-ts 3,1`, `-mg 0` | `--tensor-parallel-size N`, `--pipeline-parallel-size N` | `device_map="auto"` (layer split) |
| Prefix reuse | `--cache-prompt` (default on), `--cache-reuse N` | `--enable-prefix-caching` | — |

Two behaviours matter for every profile:

1. **llama.cpp's `-c 0` default loads the model's full trained context** (128K for Llama-3.1) and the default
   `--fit on` then shrinks unset arguments to fit memory. Convenient, but the context you get then depends on
   free VRAM at start-up. For reproducible deployments set `-c` explicitly.
2. **vLLM preallocates.** At start-up it loads weights, profiles activation memory, then reserves a KV pool so
   that the total reaches `--gpu-memory-utilization` × VRAM. The number of concurrent sequences it can serve is
   `pool / (kv_per_token × actual tokens)` — paged, so it is the *actual* lengths that count, not
   `--max-model-len` (M08, lesson 8.2).

### 3.2 Why each profile pulls the levers it does

- **A** keeps every error source near zero: 8-bit or 16-bit weights (KLD ≤ 0.0014 on Llama-3-8B at q8_0, lesson
  16.1) and FP16 KV. It chooses a *smaller model* when needed rather than quantizing harder.
- **B** spends bits where quality-per-byte is highest: the knee of the curve at ~4.5–6 bits, applied to the
  largest model that still leaves room for the context.
- **C** accepts the steep part of the curve. Importance-matrix quants (IQ2/IQ3, imatrix K-quants) are the only
  reasonable way down there; 8-bit KV and short context squeeze the dynamic part.
- **D** exploits the fact that one decode step reads the weights once *for all sequences in the batch*. Aggregate
  throughput rises almost linearly with batch until either KV reads or compute dominate; memory for KV — not for
  weights — becomes the scarce resource, which is why D uses FP8 KV and moderate context.
- **E** is the opposite of D for KV: one or few sequences, each enormous. KV dominates memory and per-token bytes
  (lesson 16.1: past `ctx*` the KV cache is bigger than the weights), so KV precision and the model's KV heads
  matter more than weight bits.
- **F** places the bytes that are read *every token* on the fastest memory. With MoE models the always-read part
  (attention, router, shared tensors, KV) is small and goes to the GPU; the rarely-read experts go to RAM.

## 4. Mathematics

**Variables** as in 16.1: `W` weight bytes, `kv_t` KV bytes per token, `n` context, `B` sequences, `O` runtime
overhead, `A` activation peak, `M` usable memory, `BW` bandwidth.

### 4.1 Fit, maximum context, maximum concurrency

```
fits      :  W + kv_t·n·B + A + O ≤ M
n_max(B)  =  (M − W − A − O) / (kv_t · B)
B_max(n)  =  (M − W − A − O) / (kv_t · n)
```

The calculator solves these with the fragmentation and activation heuristics of `llmlab.vram.estimate` (so its
`n_max` is a little lower than the bare formula and rounded to 256 tokens).

### 4.2 Aggregate decode bound for a batch

```
tok/s_aggregate ≤ B · BW / (W_active + kv_t · n · B)
```

As `B → ∞` this tends to `BW / (kv_t · n)` — the KV cache, not the weights, caps a throughput server. In
practice compute caps it earlier: once `B` exceeds roughly the GPU's FLOP/byte ratio divided by 2 FLOPs per
weight byte (a few hundred for FP16 on modern GPUs, M13 lesson 13.1), decode becomes compute-bound and the bound
above is no longer the binding one.

**Worked example — profile D on 24 GiB.** Llama-3.1-8B FP8 weights (`W` = 8.46 GiB), FP8 KV (`kv_t` =
2·32·8·128·1 = 65,536 B), 4,096 tokens, 24 sequences:
KV = 65,536 × 4,096 × 24 = 6.44e9 B = 6.0 GiB. Bytes per step = 9.08e9 + 6.44e9 = 15.5e9.
Bound = 24 × 1,008e9 / 15.5e9 = **1,558 tok/s** aggregate, i.e. ~65 tok/s per user — the calculator's row.
With one sequence the same GPU's bound is 1,008e9 / (9.08e9 + 0.27e9) = 108 tok/s: batching multiplies total
throughput by ~14× while each user loses 40 % of their speed.

### 4.3 Exchange rates for adapting a profile

```
Δn (tokens)   = ΔW / kv_t                 (freeing ΔW bytes of weights buys Δn tokens of context)
ΔB (sequences) = Δn / n                   (or more concurrent sequences of length n)
```

**Worked example — move profile B from 8 GiB to 12 GiB.** On 8 GiB, Llama-3.1-8B Q4_K_M has `n_max` = 17,920
(FP16 KV). Adding 4 GiB (4.29e9 B) at `kv_t` = 131,072 B buys 32,768 more tokens → ~50K context, *or* you can
spend it on weights: Q4_K_M → Q8_0 costs 7.95 − 4.53 = 3.42 GiB, leaving 0.58 GiB ≈ 4,750 extra tokens
(the calculator's A-on-12g row gives `n_max` = 22,528 for Q8_0). Or a bigger model: Qwen2.5-14B Q4_K_M (the
B-on-12g row) at 12,800 max context. Three legitimate adaptations — which one is right depends on whether your
binding constraint is fidelity (→ Q8_0), context (→ keep Q4, raise `-c`) or general quality (→ 14B).

### 4.4 Hybrid speed (profile F)

From 16.1: `t = bytes_GPU / BW_GPU + bytes_RAM / BW_RAM`. For MoE with experts in RAM, `bytes_RAM` is only the
**active** experts: for Qwen3-30B-A3B at Q4_K_M, 48 layers × 3 × 2048 × 768 × 8 active × 4.85/8 bytes ≈ 1.1e9 B ≈ 1.0 GiB
per token, versus 16.4 GiB of expert weights stored.

## 5. Practical implementation

### 5.1 Generate the profile table

```bash
python modules/16-selection/code/profile_table.py          # profiles A-E x 7 hardware classes
python modules/16-selection/code/profile_table.py --hybrid # profile F
```

Output (pure computation from `llmlab.vram`; identical on every machine — produced on the reference machine):

```
| profile | hardware | model | weights | ctx | KV | seqs | weights GiB | KV GiB | total GiB | usable GiB | fits | max ctx @1 seq | max seqs @ctx | decode bound tok/s (aggregate) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A max accuracy | ref6g | Qwen2.5-0.5B | bf16 | 32,768 | fp16 | 1 | 0.92 | 0.38 | 1.93 | 5.5 | yes | 329,472 | 9 | 96 |
| A max accuracy | 8g | Qwen3-4B | q8_0 | 16,384 | fp16 | 1 | 3.98 | 2.25 | 6.98 | 7.5 | yes | 19,968 | 1 | 41 |
| A max accuracy | 12g | Llama-3.1-8B | q8_0 | 8,192 | fp16 | 1 | 7.95 | 1.00 | 9.66 | 11.5 | yes | 22,528 | 2 | 37 |
| A max accuracy | 24g | Qwen3-8B | bf16 | 16,384 | fp16 | 1 | 15.26 | 2.25 | 18.43 | 23.5 | yes | 51,456 | 2 | 54 |
| A max accuracy | 2x24g | Qwen2.5-32B | q8_0 | 16,384 | fp16 | 1 | 32.42 | 4.00 | 38.23 | 47.0 | yes | 50,432 | 2 | 24 layer / 48 TP-ideal |
| A max accuracy | apple32 | Qwen2.5-14B | q8_0 | 8,192 | fp16 | 1 | 14.62 | 1.50 | 16.55 | 20.9 | yes | 30,464 | 3 | 16 |
| A max accuracy | cpu32 | Qwen3-8B | q8_0 | 8,192 | fp16 | 1 | 8.10 | 1.12 | 9.64 | 24.0 | yes | 107,776 | 12 | 9 |
| B balanced | ref6g | Qwen3-4B | q4_k_m | 8,192 | fp16 | 1 | 2.27 | 1.12 | 4.09 | 5.5 | yes | 17,920 | 2 | 37 |
| B balanced | 8g | Llama-3.1-8B | q4_k_m | 16,384 | fp16 | 1 | 4.53 | 2.00 | 7.29 | 7.5 | yes | 17,920 | 1 | 39 |
| B balanced | 12g | Qwen2.5-14B | q4_k_m | 8,192 | fp16 | 1 | 8.34 | 1.50 | 10.58 | 11.5 | yes | 12,800 | 1 | 34 |
| B balanced | 24g | Qwen2.5-32B | q4_k_m | 16,384 | q8_0 | 1 | 18.50 | 2.12 | 21.43 | 23.5 | yes | 31,488 | 1 | 46 |
| B balanced | 2x24g | Llama-3.1-70B | q4_k_m | 8,192 | q8_0 | 1 | 39.83 | 1.33 | 42.55 | 47.0 | yes | 34,304 | 3 | 21 layer / 42 TP-ideal |
| B balanced | apple32 | Qwen2.5-32B | q4_k_m | 8,192 | q8_0 | 1 | 18.50 | 1.06 | 20.02 | 20.9 | yes | 14,336 | 1 | 13 |
| B balanced | cpu32 | Qwen3-30B-A3B (MoE) | q4_k_m | 8,192 | fp16 | 1 | 17.24 | 0.75 | 18.35 | 24.0 | yes | 66,816 | 7 | 32 |
| C min VRAM | ref6g | Llama-3.1-8B | q3_k_m | 4,096 | q8_0 | 1 | 3.66 | 0.27 | 4.59 | 5.5 | yes | 17,152 | 3 | 32 |
| C min VRAM | 8g | Qwen2.5-14B | q2_k | 4,096 | q8_0 | 1 | 5.09 | 0.40 | 6.17 | 7.5 | yes | 16,896 | 3 | 46 |
| C min VRAM | 12g | Qwen2.5-32B | iq2_xxs | 4,096 | q8_0 | 1 | 7.86 | 0.53 | 9.12 | 11.5 | yes | 21,504 | 4 | 40 |
| C min VRAM | 24g | Llama-3.1-70B | iq2_xxs | 4,096 | q8_0 | 1 | 16.92 | 0.66 | 18.34 | 23.5 | yes | 34,304 | 7 | 53 |
| C min VRAM | 2x24g | Llama-3.1-70B | q3_k_m | 8,192 | q8_0 | 1 | 32.11 | 1.33 | 34.83 | 47.0 | yes | 79,616 | 9 | 26 layer / 52 TP-ideal |
| C min VRAM | apple32 | Llama-3.1-70B | iq2_xxs | 4,096 | q8_0 | 1 | 16.92 | 0.66 | 18.04 | 20.9 | yes | 20,480 | 4 | 14 |
| C min VRAM | cpu32 | Qwen2.5-32B | q4_k_m | 4,096 | q8_0 | 1 | 18.50 | 0.53 | 19.46 | 24.0 | yes | 37,376 | 7 | 4 |
| D max throughput | ref6g | Qwen2.5-0.5B | q8_0 | 4,096 | fp16 | 16 | 0.49 | 0.75 | 2.03 | 5.5 | yes | 366,080 | 74 | 1,612 |
| D max throughput | 8g | Qwen3-4B | awq-int4-g128 | 4,096 | fp8 | 8 | 2.48 | 2.25 | 5.77 | 7.5 | yes | 60,672 | 13 | 428 |
| D max throughput | 12g | Llama-3.1-8B | awq-int4-g128 | 4,096 | fp8 | 8 | 5.33 | 2.00 | 8.51 | 11.5 | yes | 85,760 | 17 | 366 |
| D max throughput | 24g | Llama-3.1-8B | fp8 | 4,096 | fp8 | 24 | 8.46 | 6.00 | 16.08 | 23.5 | yes | 224,768 | 49 | 1,558 |
| D max throughput | 2x24g | Qwen2.5-32B | awq-int4-g128 | 4,096 | fp8 | 24 | 18.00 | 12.00 | 33.05 | 47.0 | yes | 216,320 | 48 | 697 layer / 1,395 TP-ideal |
| D max throughput | apple32 | Qwen3-8B | q4_k_m | 4,096 | fp16 | 8 | 4.62 | 4.50 | 10.08 | 20.9 | yes | 110,080 | 24 | 223 |
| D max throughput | cpu32 | Qwen3-4B | q4_k_m | 2,048 | fp16 | 4 | 2.27 | 1.12 | 3.91 | 24.0 | yes | 148,224 | 63 | 98 |
| E long context | ref6g | Qwen2.5-0.5B | q8_0 | 131,072 | q8_0 | 1 | 0.49 | 0.80 | 1.94 | 5.5 | yes | 687,872 | 5 | 97 |
| E long context | 8g | Llama-3.1-8B | q4_k_m | 32,768 | q8_0 | 1 | 4.53 | 2.12 | 7.43 | 7.5 | yes | 33,792 | 1 | 38 |
| E long context | 12g | Llama-3.1-8B | q4_k_m | 65,536 | q8_0 | 1 | 4.53 | 4.25 | 9.66 | 11.5 | yes | 92,416 | 1 | 38 |
| E long context | 24g | Llama-3.1-8B | q8_0 | 131,072 | q8_0 | 1 | 7.95 | 8.50 | 17.53 | 23.5 | yes | 218,624 | 1 | 57 |
| E long context | 2x24g | Qwen2.5-32B | q4_k_m | 131,072 | q8_0 | 1 | 18.50 | 17.00 | 37.65 | 47.0 | yes | 199,680 | 1 | 25 layer / 49 TP-ideal |
| E long context | apple32 | Qwen3-8B | q4_k_m | 40,960 | fp16 | 1 | 4.62 | 5.62 | 10.88 | 20.9 | yes | 110,080 | 2 | 25 |
| E long context | cpu32 | Llama-3.1-8B | q4_k_m | 65,536 | q8_0 | 1 | 4.53 | 4.25 | 9.36 | 24.0 | yes | 280,576 | 4 | 9 |
```

```
CPU/GPU hybrid (profile F). CPU RAM bandwidth assumed 89.6 GB/s (dual-channel DDR5-5600 peak).

| case | GPU | model | format | ctx | layers on GPU | GiB on GPU | GiB in RAM | decode bound tok/s |
|---|---|---|---|---|---|---|---|---|
| dense -ngl | 8g | Qwen2.5-14B | q4_k_m | 8,192 | 33/48 | 6.8 | 3.1 | 15.7 |
| dense -ngl | 8g | Qwen2.5-32B | q4_k_m | 8,192 | 21/64 | 6.7 | 13.8 | 5.2 |
| dense -ngl | 12g | Qwen2.5-32B | q4_k_m | 8,192 | 33/64 | 10.6 | 9.9 | 6.6 |
| dense -ngl | 24g | Llama-3.1-70B | q4_k_m | 8,192 | 43/80 | 22.8 | 19.6 | 3.9 |
| dense -ngl | ref6g | Llama-3.1-8B | q4_k_m | 8,192 | 28/32 | 4.8 | 0.7 | 21.2 |
| MoE --cpu-moe | ref6g | Qwen3-30B-A3B | q4_k_m | 8,192 | all (experts in RAM) | 1.6 | 16.4 | 39.6 |
| MoE --cpu-moe | 8g | Qwen3-30B-A3B | q4_k_m | 8,192 | all (experts in RAM) | 1.6 | 16.4 | 53.6 |
| MoE --cpu-moe | 12g | Qwen3-30B-A3B | q4_k_m | 8,192 | all (experts in RAM) | 1.6 | 16.4 | 58.5 |
| MoE CPU-only | cpu32 | Qwen3-30B-A3B | q4_k_m | 8,192 | 0 | 0.0 | 17.2 | 31.7 |
```

How to read the columns: **weights/KV GiB** are exact for the stated format (K-quant mixes are approximate
averages); **total** adds heuristic activations, fragmentation and overhead; **max ctx @1 seq** is what memory
allows, *not* what the model supports; **max seqs @ctx** is how many sequences of the row's context fit;
**decode bound** is a bandwidth roofline (real engines reach roughly 50–85 % of it); "TP-ideal" ignores
all-reduce time (M14). The rows were chosen so that each fits; a "NO" row in your own runs means *change the row*.

### 5.2 Profile A — maximum accuracy

**When:** you validated a model in BF16 (or a provider's API) and must not regress; evaluations; regulated or
high-stakes outputs; small models (≤ 4B), which are the most quantization-sensitive.

| Hardware | Configuration (from the table) | Why |
|---|---|---|
| 6 GiB ref | Qwen2.5-0.5B BF16, 32K | the lab model unquantized |
| 8 GiB | Qwen3-4B Q8_0, 16K, FP16 KV | 8B Q8_0 (7.95 GiB) does not fit; choose the smaller model, not lower bits |
| 12 GiB | Llama-3.1-8B Q8_0, 8K (max 22.5K) | |
| 24 GiB | Qwen3-8B BF16, 16K (max 51K) | lossless; or Qwen2.5-14B Q8_0 if the larger model is validated |
| 2×24 GiB | Qwen2.5-32B Q8_0, 16K, layer split | 24 tok/s bound single-stream |
| Apple 32 GB | Qwen2.5-14B Q8_0, 8K | 16 tok/s bound at 273 GB/s |
| CPU 32 GB | Qwen3-8B Q8_0, 8K | ~9 tok/s bound — usable for batch jobs, slow for chat |

**llama.cpp (12 GiB):**

```bash
llama-server -m Meta-Llama-3.1-8B-Instruct-Q8_0.gguf -c 8192 -ngl all -fa on \
    --host 127.0.0.1 --port 8080
```

`-c` set explicitly (the default 0 would request the model's 128K and let `--fit` decide); `-ngl all` puts every
layer on the GPU; KV stays at the default `f16`. Note this build's default port is 9931, so pass `--port`. For
evaluation, send `temperature: 0` (or a fixed `seed`) in each request.

**vLLM (24 GiB), 🔒 Linux/WSL2, unverified-here:**

```bash
vllm serve Qwen/Qwen3-8B --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.90
```

**Transformers (any CUDA GPU with room; verified API):**

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
model_id = "Qwen/Qwen3-8B"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
```

On a GPU without BF16 (Turing and older) use `dtype=torch.float16` and watch for NaNs (lesson 16.1, §2.4).
**Apple:** the same llama.cpp command with the Metal build (`-ngl all` is the default behaviour there via `auto`).
**CPU:** `llama-server -m Qwen3-8B-Q8_0.gguf -c 8192 -ngl 0 -t 8` — set `-t` to the number of *performance*
cores (*heuristic*; hyper-threads and efficiency cores rarely help a bandwidth-bound decode).

**Adapting A:** if the validated model does not fit at 8 bits, *change the model, not the bits* — or move to
profile B consciously and re-run the eval.

### 5.3 Profile B — balanced

**When:** the default for a single user or a small team; you care about overall quality per GiB and decent
speed.

| Hardware | Configuration | Notes |
|---|---|---|
| 6 GiB ref | Qwen3-4B Q4_K_M, 8K | 37 tok/s bound at 134 GB/s |
| 8 GiB | Llama-3.1-8B Q4_K_M, 16K | 0.2 GiB headroom: drop to 12K if the desktop needs VRAM |
| 12 GiB | Qwen2.5-14B Q4_K_M, 8K (max 12.8K) | or Llama-3.1-8B Q6_K with ~40K context |
| 24 GiB | Qwen2.5-32B Q4_K_M, 16K, `q8_0` KV (max 31K) | the memory-matched "bigger at 4-bit" choice |
| 2×24 GiB | Llama-3.1-70B Q4_K_M, 8K, `q8_0` KV, layer split | 21 tok/s bound; TP would double the ideal |
| Apple 32 GB | Qwen2.5-32B Q4_K_M, 8K, `q8_0` KV | 20.0 of 20.9 GiB: raise the wired limit or use 14B |
| CPU 32 GB | Qwen3-30B-A3B Q4_K_M, 8K | MoE: 32 tok/s bound on 89.6 GB/s; a dense 32B would be ~4 |

**llama.cpp (24 GiB):**

```bash
llama-server -m Qwen2.5-32B-Instruct-Q4_K_M.gguf -c 16384 -ngl all -fa on -ctk q8_0 -ctv q8_0 --port 8080
```

**llama.cpp (2×24 GiB, layer split):**

```bash
llama-server -m Llama-3.1-70B-Instruct-Q4_K_M.gguf -c 8192 -ngl all -fa on -ctk q8_0 -ctv q8_0 \
    -sm layer -ts 1,1 --port 8080
```

`-ts 1,1` splits layers evenly; use e.g. `-ts 3,2` if GPU 0 also drives a display. `-sm row` splits each weight
across GPUs (more parallel, more PCIe traffic); `-sm tensor` is marked EXPERIMENTAL in b12952.

**vLLM (12 GiB), 🔒 unverified-here:** AWQ int4 checkpoints are the vLLM analogue of Q4_K_M:

```bash
vllm serve Qwen/Qwen2.5-14B-Instruct-AWQ --max-model-len 8192 --gpu-memory-utilization 0.92
```

(vLLM detects the AWQ format from the checkpoint's config; `--quantization` is only needed to override.)

**Transformers (NF4 via bitsandbytes; verified API):**

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct",
                                             quantization_config=bnb, device_map="cuda")
```

NF4 with double quantization is 4.127 bpw on the quantized layers but keeps embeddings/`lm_head` in 16-bit
(`llmlab.vram.WEIGHT_FORMATS["nf4"]`); Transformers decode is typically slower than llama.cpp at the same bits
(M09). Use it when you need Python-level access, not for serving.

**Ollama (any track):** `ollama run qwen3:8b` pulls a Q4_K_M build by default for most library models (check the
tag's details with `ollama show`). Raise the context with `OLLAMA_CONTEXT_LENGTH=16384` or `num_ctx`, and set
`OLLAMA_KV_CACHE_TYPE=q8_0` (global, per the Ollama FAQ) when context is the bottleneck.

**Adapting B:** more memory → first raise context to what the task needs, then the model size, then bits (Q4 →
Q5/Q6). Less memory → 8-bit KV first, then shorter context, then a smaller model; go below Q4 only as profile C.

### 5.4 Profile C — minimum VRAM

**When:** the hardware is fixed and too small, the model is fixed and too large, and a degraded answer is better
than none. *Always* re-run the eval: this profile lives on the steep part of the quality curve (q2_K: +56 % PPL
and 71 % top-token agreement on Llama-3-8B; iq2_XXS: +126 % PPL).

| Hardware | Configuration | Warning |
|---|---|---|
| 6 GiB ref | Llama-3.1-8B Q3_K_M, 4K, `q8_0` KV | +8–10 % PPL class (imatrix helps) |
| 8 GiB | Qwen2.5-14B Q2_K, 4K | Q3_K_M (6.72 GiB) does **not** fit with overhead; compare against 8B Q4_K_M — the 8B usually wins |
| 12 GiB | Qwen2.5-32B IQ2_XXS (imatrix required), 4K | compare against 14B Q4_K_M |
| 24 GiB | Llama-3.1-70B IQ2_XXS, 4K | compare against 32B Q4_K_M — 2-bit 70B usually loses |
| 2×24 GiB | Llama-3.1-70B Q3_K_M, 8K | sane: ≥ 3.9 bpw |
| Apple 32 GB | Llama-3.1-70B IQ2_XXS, 4K | 14 tok/s bound |
| CPU 32 GB | Qwen2.5-32B Q4_K_M, 4K | fits RAM, but ~4 tok/s bound |

The honest reading of this table: the rows show what *can* be loaded. On every class except 2×24 GiB, profile B
on the same hardware is likely to give better answers — lesson 16.1's caveat that the "bigger at fewer bits"
rule reverses below ~4 bits. C is justified when *this specific model* is required (licence, fine-tune, language
coverage) and nothing else will do.

**llama.cpp (6 GiB reference):**

```bash
llama-server -m Meta-Llama-3.1-8B-Instruct-Q3_K_M.gguf -c 4096 -ngl all -fa on -ctk q8_0 -ctv q8_0 -np 1 --port 8080
```

Creating an imatrix quant yourself (M05, lesson 5.5): `llama-imatrix -m model-f16.gguf -f calib.txt -o
imatrix.dat`, then `llama-quantize --imatrix imatrix.dat model-f16.gguf model-IQ2_XXS.gguf IQ2_XXS`.

**Transformers:** NF4 weights (above) plus a 4-bit quantized KV cache —

```python
out = model.generate(**inputs, max_new_tokens=256, cache_implementation="quantized",
                     cache_config={"backend": "quanto", "nbits": 4})   # needs optimum-quanto
```

(`QuantizedCache` in transformers 5.25 accepts the backends `quanto`, `hqq` and `fp8`; quanto supports 2 and 4
bits and keeps the most recent `residual_length` = 128 tokens unquantized by default.)

**vLLM** is a poor fit for C: it targets throughput and preallocates. `--cpu-offload-gb` exists (🔒
unverified-here) but streams offloaded weights over PCIe every step.

**Adapting C:** the first thing to cut is context (`-c 2048`), then concurrency (`-np 1`); then consider profile
F (partial offload keeps 4-bit quality at lower speed) before going under 3 bits.

### 5.5 Profile D — maximum throughput

**When:** many users or batch jobs; you measure aggregate tok/s and requests/s at a latency SLO (e.g. p95 TTFT
< 1 s, ≥ 20 tok/s per user) — M15, lesson 15.5 does the capacity planning.

| Hardware | Configuration | Aggregate bound | Per-user bound |
|---|---|---|---|
| 6 GiB ref | Qwen2.5-0.5B Q8_0, 16 seqs × 4K (llama.cpp) | 1,612 tok/s | ~101 |
| 8 GiB | Qwen3-4B AWQ int4, FP8 KV, 8 × 4K (max 13) | 428 | ~54 |
| 12 GiB | Llama-3.1-8B AWQ int4, FP8 KV, 8 × 4K (max 17) | 366 | ~46 |
| 24 GiB | Llama-3.1-8B FP8, FP8 KV, 24 × 4K (max 49) | 1,558 | ~65 |
| 2×24 GiB | Qwen2.5-32B AWQ int4, FP8 KV, 24 × 4K, TP=2 | 1,395 TP-ideal | ~58 |
| Apple 32 GB | Qwen3-8B Q4_K_M, 8 × 4K (llama.cpp) | 223 | ~28 |
| CPU 32 GB | Qwen3-4B Q4_K_M, 4 × 2K | 98 | ~25 — prefill will be the real limit |

Bounds are memory-roofline; at these batch sizes the 24 GiB and 2×24 GiB rows are near the point where compute
starts to bind, so expect a lower fraction of the bound than for single-stream decode.

**vLLM (24 GiB), 🔒 Linux/WSL2, unverified-here:**

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct --quantization fp8 --kv-cache-dtype fp8 \
    --max-model-len 4096 --max-num-seqs 32 --max-num-batched-tokens 8192 \
    --enable-prefix-caching --gpu-memory-utilization 0.92
```

`--quantization fp8` quantizes BF16 weights to FP8 at load; FP8 *compute* needs compute capability ≥ 8.9 (Ada,
Hopper, Blackwell) — on Ampere (RTX 3090) vLLM documents a weight-only FP8 path instead. Prefix caching pays off
when requests share a system prompt.

**vLLM (2×24 GiB), 🔒:**

```bash
vllm serve Qwen/Qwen2.5-32B-Instruct-AWQ --tensor-parallel-size 2 --kv-cache-dtype fp8 \
    --max-model-len 4096 --max-num-seqs 32 --gpu-memory-utilization 0.90
```

Over PCIe, measure TP=2 against two independent single-GPU replicas of a smaller model (data parallel, M14):
for throughput, replicas often win because they need no all-reduce.

**llama.cpp (works on Windows, Apple, CPU):**

```bash
llama-server -m Qwen3-8B-Q4_K_M.gguf -ngl all -fa on -np 8 --kv-unified-per-slot 4096 --port 8080
```

`-np 8` creates 8 slots served by continuous batching (on by default); `--kv-unified-per-slot 4096` caps each
slot at 4,096 tokens and, without `-c`, sizes the shared KV pool to 8 × 4,096. **Ollama:** `OLLAMA_NUM_PARALLEL=8`
(default 1 on most backends) — but Ollama is not designed as a high-throughput server.

**Adapting D:** if p95 TTFT breaks the SLO, lower `--max-num-batched-tokens` (smaller prefill chunks interleave
better with decodes) or add a replica; if KV runs out (requests queue while GPU is under-utilised), use FP8 KV,
shorter `--max-model-len`, or a model with fewer KV heads.

### 5.6 Profile E — long context

**When:** long documents, codebases, long agent traces. Check the model's *supported* window first:
Llama-3.1 is trained for 128K; Qwen3-8B's config lists 40,960 positions (32K native, YaRN documented for more);
Qwen2.5 models are 32K native with YaRN documented to 128K. Then check *retrieval quality* at the length you
need — the advertised window is a ceiling, not a guarantee.

| Hardware | Configuration | KV GiB | Notes |
|---|---|---|---|
| 6 GiB ref | Qwen2.5-0.5B Q8_0, 128K, `q8_0` KV | 0.80 | memory allows 687K; the model's YaRN limit is 128K |
| 8 GiB | Llama-3.1-8B Q4_K_M, 32K, `q8_0` KV | 2.12 | at FP16 KV the max would be 17.9K |
| 12 GiB | Llama-3.1-8B Q4_K_M, 64K, `q8_0` KV | 4.25 | max 92K |
| 24 GiB | Llama-3.1-8B Q8_0, 128K, `q8_0` KV | 8.50 | full window with 8-bit weights |
| 2×24 GiB | Qwen2.5-32B Q4_K_M, 128K (YaRN), `q8_0` KV | 17.0 | KV ≈ weights |
| Apple 32 GB | Qwen3-8B Q4_K_M, 40K | 5.62 | KV > weights already |
| CPU 32 GB | Llama-3.1-8B Q4_K_M, 64K, `q8_0` KV | 4.25 | 9 tok/s bound — and a 64K-token prefill on CPU takes many minutes |

**llama.cpp (12 GiB):**

```bash
llama-server -m Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf -c 65536 -ngl all -fa on -ctk q8_0 -ctv q8_0 \
    -np 1 -ub 512 --port 8080
```

`-fa on` is required for the quantized V cache and removes the O(n²) attention-score memory; `-ub 512` (the
default physical micro-batch) bounds prefill activation memory — that is why the calculator uses a 512-token
prefill chunk.

**llama.cpp (2×24 GiB, Qwen2.5-32B with YaRN):**

```bash
llama-server -m Qwen2.5-32B-Instruct-Q4_K_M.gguf -c 131072 -ngl all -fa on -ctk q8_0 -ctv q8_0 \
    --rope-scaling yarn --rope-scale 4 --yarn-orig-ctx 32768 -sm layer --port 8080
```

(factor 4 × 32,768 native = 131,072, per the Qwen2.5 model cards' YaRN instructions. Static YaRN can slightly
degrade short-prompt quality, which is why it is not enabled by default.)

**vLLM, 🔒 unverified-here:** `vllm serve meta-llama/Llama-3.1-8B-Instruct --max-model-len 131072
--kv-cache-dtype fp8 --enable-chunked-prefill --max-num-seqs 2`.

**Transformers:** `cache_implementation="quantized"` (above) or `"offloaded"` (KV in CPU RAM, layers moved to
the GPU as needed — slower, but bounded VRAM; both values are in `DYNAMIC_CACHE_IMPLEMENTATIONS` in the installed
5.25.1).

**Adapting E:** every 2× of context costs 2× KV and slows decode once KV approaches weight size. Options in
order: 8-bit KV → a model with fewer KV heads (GQA 4–8) or MLA → retrieval (RAG) instead of brute-force context →
4-bit KV only with a long-context recall test.

### 5.7 Profile F — CPU/GPU hybrid

**When:** the model you need does not fit in VRAM but fits in RAM + VRAM. Best case: MoE models.

| Hardware | Configuration (from `--hybrid`) | Bound |
|---|---|---|
| 6 GiB ref | Qwen3-30B-A3B Q4_K_M `--cpu-moe` (1.6 GiB GPU + 16.4 GiB RAM) | 39.6 tok/s |
| 8 GiB | Qwen3-30B-A3B Q4_K_M `--cpu-moe` | 53.6 |
| 8 GiB | Qwen2.5-14B Q4_K_M `-ngl 33` (33/48 layers) | 15.7 |
| 12 GiB | Qwen2.5-32B Q4_K_M `-ngl 33` (33/64) | 6.6 |
| 24 GiB | Llama-3.1-70B Q4_K_M `-ngl 43` (43/80) | 3.9 |
| 2×24 GiB | large MoE: attention + KV on GPUs, experts split via `-ot` | depends on active experts |
| Apple 32 GB | not applicable: unified memory — no split; if the model exceeds the GPU limit, raise `iogpu.wired_limit_mb` or pick a smaller model | — |
| CPU 32 GB | not applicable (no GPU); pure CPU MoE: Qwen3-30B-A3B Q4_K_M | 31.7 |

The dense rows show the harmonic-mean penalty: a 70B Q4_K_M on a 24 GiB card holds 54 % of the model on the GPU
and still runs at a 3.9 tok/s bound, slower than the same model on CPU alone would be on a workstation with
more memory channels. The MoE rows show why `--cpu-moe` exists.

**llama.cpp, dense partial offload (8 GiB):**

```bash
llama-server -m Qwen2.5-14B-Instruct-Q4_K_M.gguf -c 8192 -ngl 33 -fa on -t 8 --port 8080
```

With `--fit on` (the default) you can also leave `-ngl` at `auto` and let llama.cpp choose; give the margin with
`-fitt 1024` (MiB per device). Fix `-ngl` explicitly once measured, for reproducibility.

**llama.cpp, MoE experts in RAM (8 GiB):**

```bash
llama-server -m Qwen3-30B-A3B-Q4_K_M.gguf -c 8192 -ngl all --cpu-moe -fa on -t 8 --port 8080
# use spare VRAM: keep only the first N layers' experts on the CPU
llama-server -m Qwen3-30B-A3B-Q4_K_M.gguf -c 8192 -ngl all -ncmoe 30 -fa on -t 8 --port 8080
# equivalent fine-grained control with a tensor-name regex (GGUF expert tensors are blk.N.ffn_*_exps)
llama-server -m Qwen3-30B-A3B-Q4_K_M.gguf -c 8192 -ngl all -ot "blk\.([0-9]|[12][0-9])\.ffn_.*_exps\.=CPU" --port 8080
```

`-ngl all` with `--cpu-moe` means: put every layer on the GPU *except* the expert tensors. Lowering `-ncmoe` moves
experts of more layers onto the GPU until VRAM is full; each step removes bytes from the slow side of the
harmonic mean.

**Transformers:** `device_map="auto", max_memory={0: "7GiB", "cpu": "24GiB"}` places whole modules; offloaded
modules are copied to the GPU every forward pass over PCIe, so it is far slower than llama.cpp's CPU compute of
offloaded layers. Use it for one-off experiments only. **vLLM:** `--cpu-offload-gb N` (🔒 unverified-here), same
PCIe-streaming caveat.

**Adapting F:** faster RAM (more channels: a workstation with 8 DDR5 channels has ~4× the bandwidth of a
dual-channel desktop) speeds up the RAM share proportionally; more VRAM moves layers from the slow to the fast
side; a MoE model with fewer active parameters beats any dense model of the same total size here.

### 5.8 Measured on the reference machine: offload in practice

The hybrid formula can be checked on the reference GPU with the 0.5B FP16 GGUF (24 layers) by sweeping `-ngl`:

```bash
python tools/gpu_lock_run.py ~/llm-lab/llama.cpp/llama-bench.exe \
    -m ~/llm-lab/models/gguf/qwen2.5-0.5b-instruct-fp16.gguf -p 128 -n 32 -r 2 -ngl 0,8,16,25 -o md
```

This sweep is **not yet run on the reference machine**. A measured `-ngl` sweep of the same kind is in lesson 3.5
([Offloading & multi-GPU](../03-gpu-architecture/05-offloading-and-multi-gpu.md)): Qwen2.5-1.5B Q4_K_M went from
37.9 tok/s (`-ngl 0`) to 65.9 (`-ngl 14`, half the layers; the harmonic-mean formula predicted 57) to 113.7
(`-ngl 99`).

## 6. Performance implications

Same hardware (8 GiB, 272 GB/s), five profiles, from the table:

| Profile | Model / format | Memory GiB | Max ctx (1 seq) | Bound tok/s | Quality expectation |
|---|---|---|---|---|---|
| A | Qwen3-4B Q8_0 | 6.98 @16K | 19,968 | 41 @16K | ≈ BF16 Qwen3-4B |
| B | Llama-3.1-8B Q4_K_M | 7.29 @16K | 17,920 | 39 @16K | 8B with ~+2.8 % PPL (Llama-3-8B data) |
| C | Qwen2.5-14B Q2_K | 6.17 @4K | 16,896 | 46 @4K | 14B badly damaged; often worse than B |
| D | Qwen3-4B AWQ, 8 × 4K | 5.77 | 60,672 | 428 aggregate | ≈ B-class per token, 8 users |
| E | Llama-3.1-8B Q4_K_M, `q8_0` KV | 7.43 @32K | 33,792 | 38 @32K | B quality, 2× context |
| F | Qwen3-30B-A3B `--cpu-moe` | 1.6 GPU + 16.4 RAM | (RAM-limited) | 53.6 | 30B-class MoE quality at 4-bit |

Observations: (1) A, B and E have nearly identical speed bounds — on one GPU the per-step bytes are dominated by
whatever fills the memory, so filling it with bigger weights or with more KV costs about the same per token.
(2) D's aggregate is 8–11× any single-stream row; that is the entire case for batching servers. (3) F's MoE row is
the fastest single-stream configuration on the card *and* the largest model — if your RAM bandwidth is decent.
(4) C buys nothing that B does not, on this card — a reminder that C is for fixed-model requirements.

Theoretical vs measured: lesson 16.1 measured 85–102 % of the copy-bandwidth bound for a tiny model on the
reference GPU; M13 shows lower fractions (50–85 % of datasheet bandwidth) for real 7–8B models, and partial
offload adds PCIe and CPU-thread effects the formula ignores.

## 7. Experiments

1. **Profiles on the reference machine.** Run the 6 GiB rows of A, B, C and E with `llama-server` (or
   `llama-bench`), using small models within the download budget (Qwen2.5-0.5B at BF16/Q8_0, a 1.5B–3B model at
   Q4_K_M). Record peak VRAM (`nvidia-smi`), TTFT and decode tok/s; compare with the table's totals and bounds.
   *Expect* VRAM within ~10 % and decode at 50–100 % of the bound.
2. **The `-ngl` curve.** Extend §5.8 to `-ngl 0,4,8,12,16,20,25` and plot decode tok/s vs layers on GPU. Fit the
   harmonic-mean model `1/t = 1 / (f/BW_gpu + (1−f)/BW_cpu)` with BW_cpu as the free parameter. *Expect* a convex
   curve: the last few layers moved to the GPU give the biggest gain.
3. **Profile D at small scale.** Start `llama-server -np 4` with Qwen2.5-0.5B and send 1, 2, 4 concurrent
   streaming requests (the P7 client from M15 works). Record aggregate and per-request tok/s. *Expect* aggregate
   to rise sub-linearly and per-request speed to fall.
4. **Profile E: KV precision.** For Qwen2.5-0.5B at 32K context, compare `-ctk/-ctv f16` vs `q8_0` vs `q4_0` on
   memory (llama.cpp prints the KV buffer size at start-up) and on a simple needle-in-a-haystack prompt. *Expect*
   q8_0 to match f16 and q4_0 to start missing needles on this small model.
5. **Adaptation drill.** Take profile B on 8 GiB and adapt it to (a) 12 GiB, (b) 3 concurrent users, (c) 64K
   context, using the exchange rates of §4.3; verify each with `profile_table.py --sweep`.

## 8. Common mistakes

1. **Treating a profile as a final answer.** It is a starting configuration; the eval and benchmark decide.
2. **Leaving llama.cpp's context at the default** and getting whatever `--fit` chose for today's free VRAM.
3. **Forgetting the desktop's VRAM** on a GPU that drives a display (Windows WDDM especially). Keep a margin
   (`-fitt`, `--gpu-memory-utilization`).
4. **Using profile C when profile B on the same card would answer better.**
5. **Benchmarking profile D with one request** — or profile A with many. Measure the workload the profile serves.
6. **Enabling a quantized V cache without Flash Attention** in llama.cpp.
7. **Setting 128K context on a 32K-native model without RoPE scaling** (or with scaling the model card does not
   document) and getting nonsense past 32K.
8. **Dense partial offload with slow RAM** and expecting more than a few tok/s for 32B+ models.
9. **Assuming tensor parallel over PCIe beats replicas for throughput** without measuring.
10. **Copying vLLM flags from an old blog post.** Flags change between releases; check `vllm serve --help` for the
    version you run.

## 9. Best practices

1. Start from the profile that matches the request's *primary metric*; write down what it sacrifices.
2. Compute the row first (`profile_table.py` or the final project), then download only what fits.
3. Pin everything in the command line: `-c`, `-ngl`, KV types, `-np`, model file hash — reproducibility beats
   auto-tuning in production.
4. Keep a margin of ≥ 0.5–1 GiB per GPU.
5. Combine profiles explicitly ("E+B on 12 GiB") rather than inventing one-off settings.
6. Re-run the eval whenever a profile change touches weights, KV precision, RoPE scaling or the model.
7. For servers, size D with capacity planning (M15, lesson 15.5) and set the queue/limit settings to match.
8. Prefer MoE models for CPU and hybrid deployments; prefer GQA models (few KV heads) for long-context and
   throughput deployments.

## 10. Knowledge checks

1. Which profile would you choose for (a) a medical-summary pilot validated against a BF16 model, (b) a 20-person
   team chat server, (c) a 300-page contract Q&A on a 12 GiB GPU? Name the main setting for each.
2. On 8 GiB, why does profile A use Qwen3-4B Q8_0 instead of Llama-3.1-8B Q6_K?
3. Using §4.3, how much context does switching Llama-3.1-8B's KV cache from FP16 to `q8_0` buy on 8 GiB at Q4_K_M?
   Check against lesson 16.1's sweep.
4. Profile D on 24 GiB has an aggregate bound of 1,558 tok/s with 24 sequences. What happens to the bound, and to
   per-user speed, at 48 sequences? (Use the formula; ignore compute limits.)
5. Why is Qwen3-30B-A3B with `--cpu-moe` faster than Qwen2.5-14B with `-ngl 33` on the same 8 GiB GPU, even though
   it is twice the total size?
6. What three things must be true before you set `-c 131072` for Qwen2.5-32B?
7. *Implementation:* add a profile row "E+B on 12g: Qwen2.5-14B Q4_K_M, 32K, q8_0 KV" to `PROFILES` in
   `profile_table.py`. Does it fit? If not, what is the largest context that does?
8. *Implementation:* write a function that, given a hardware key and a target per-user tok/s, returns the largest
   number of sequences whose aggregate bound / B stays above the target for a given model row.

<details>
<summary>Answers</summary>

1. (a) **A**: the validated model at BF16 or Q8_0, FP16 KV, temperature 0 for evaluation. (b) **D**: vLLM with
   continuous batching, int4/FP8 weights, FP8 KV, `--max-num-seqs` sized by capacity planning. (c) **E** (+B): a
   long-context GQA model such as Llama-3.1-8B Q4_K_M with `q8_0` KV and 64K+ context (300 pages ≈ 150K+ tokens
   may exceed 12 GiB → consider RAG).
2. Llama-3.1-8B Q6_K fits only to ~5K context on 8 GiB (lesson 16.1 sweep: max ctx 5,376) and is not lossless
   (KLD 0.0055); Q8_0 does not fit. Profile A prefers a smaller model at near-lossless precision with usable
   context (Qwen3-4B Q8_0: ~20K).
3. FP16 KV: `kv_t` = 131,072 B; q8_0: 69,632 B. With the same free memory F after weights, context scales by
   131,072 / 69,632 = 1.88×: 17,920 → ~33,700 tokens. The sweep printed 33,792.
4. B = 48: KV = 65,536 × 4,096 × 48 = 12.9e9 B; bytes/step = 9.08e9 + 12.9e9 = 21.96e9; bound = 48 × 1,008e9 /
   21.96e9 ≈ 2,200 tok/s aggregate (+41 %), per user ≈ 46 tok/s (−29 %). KV reads are now larger than the weights
   — the server is approaching its KV-bound limit `BW / (kv_t · n)` = 3,755 tok/s. (In reality compute limits
   would also start to bind at this batch size.)
5. The 14B offload reads 3.1 GiB from RAM *every token* (15 of 48 layers in full). The MoE reads only the 8 active
   experts of 128 per layer from RAM (~1 GiB/token) and everything else (1.6 GiB) from VRAM. Fewer bytes on the
   slow side → 53.6 vs 15.7 tok/s bound.
6. (1) Memory: weights + 128K KV fits (2×24 GiB with `q8_0` KV: 37.65 GiB, yes). (2) The model supports it: YaRN
   rope scaling configured as the model card documents (factor 4 over 32,768). (3) Quality at that length is
   verified on a long-context test (needle/retrieval task) — and prefill time for 128K tokens is acceptable.
7. Add `("E+B", "12g", "Qwen2.5-14B", "q4_k_m", 32768, "q8_0", 1, 512)`. Weights 8.34 GiB; `kv_t` (q8_0) =
   2·48·8·128·1.0625 = 104,448 B → 32,768 × 104,448 B = 3.19 GiB; with overhead and activations the calculator
   gives 12.35 GiB > 11.5 → **does not fit**. `profile_table.py --sweep --hardware 12g --models Qwen2.5-14B
   --formats q4_k_m --kv-dtype q8_0 --context 32768` prints max ctx **24,320** tokens.
8. ```python
   def max_users(hw_key, model, fmt, ctx, kv, target_tok_s):
       hw, spec = HARDWARE[hw_key], MODELS[model]
       bud, ovh = budget(hw, 0.5), overhead(hw)
       best = 0
       for b in range(1, 1025):
           if not vram.estimate(spec, fmt, ctx, b, kv, max(1, 8192 // b), ovh, budget_gib=bud).fits:
               break
           if vram.decode_tok_s_upper_bound(spec, fmt, ctx, hw["bw"], kv, b) / b < target_tok_s:
               break
           best = b
       return best
   ```
   Per-user bound falls monotonically with `b`, so the first failure ends the search.

</details>

## References

- llama.cpp server documentation: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
  (flags in this lesson were checked against `llama-server --help` of build b12952).
- llama.cpp perplexity README (KLD scoreboards): https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md
- llama.cpp quantize README: https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md
- vLLM engine arguments (latest docs, December 2026): https://docs.vllm.ai/en/latest/configuration/engine_args.html
- Ollama FAQ: https://docs.ollama.com/faq
- Hugging Face Transformers docs — KV cache strategies: https://huggingface.co/docs/transformers/kv_cache
- Hugging Face Transformers docs — bitsandbytes: https://huggingface.co/docs/transformers/quantization/bitsandbytes
- Peng, B. et al. (2023). *YaRN: Efficient Context Window Extension of Large Language Models.*
  https://arxiv.org/abs/2309.00071
- Dettmers, T. & Zettlemoyer, L. (2022). *The case for 4-bit precision.* https://arxiv.org/abs/2212.09720
- Kwon, W. et al. (2023). *PagedAttention.* https://arxiv.org/abs/2309.06180
- Course: lesson 16.1, M07 (KV), M08 (batching), M09 (runtimes), M14 (multi-GPU), M15 (capacity planning),
  `llmlab/vram.py`.

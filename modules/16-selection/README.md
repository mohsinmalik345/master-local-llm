# Module 16 — Hardware & model selection

> **Track notes:** All calculations run on every track (pure Python). The one measurement script needs the
> llama.cpp binaries (CUDA, Metal or CPU build). vLLM commands are documented, not run (🔒 Linux/WSL2 + GPU;
> vLLM is not installed on the reference machine). **Prerequisites:** all previous modules — in particular M05,
> M06, M07, M09, M12, M13; M14 and M15 for the multi-GPU and serving rows. **Effort:** 4–6 hours.

Every earlier module answered a "how": how quantization stores a weight, how big the KV cache gets, how a runtime
batches requests. This module answers "which": given a GPU (or a Mac, or a CPU), a quality bar, a context length
and a number of users, *which* model size, weight format, KV precision, context, runtime and multi-GPU strategy
should you deploy — and what benchmark and evaluation would prove the choice? There is no universally best
quantization or runtime; the lessons teach a repeatable way to find the best one *for a workload*, backed by
numbers.

## Learning objectives

1. Turn a request into explicit constraints (quality, memory, context, concurrency, latency, platform).
2. Compare 4/5/6/8-bit weights, FP16 vs BF16, weight vs KV quantization, CPU vs GPU vs hybrid, single vs
   multi-GPU, and llama.cpp vs vLLM vs Ollama vs Transformers, with published evidence and computed numbers.
3. Decide, with caveats, between a small model at high precision and a larger model at ~4 bits in the same memory.
4. Apply six optimisation profiles (A maximum accuracy, B balanced, C minimum VRAM, D maximum throughput, E long
   context, F CPU/GPU hybrid) to 8 GiB, 12 GiB, 24 GiB, 2×24 GiB, Apple 32 GB and CPU-only 32 GB machines, and
   adapt them when constraints change.

## Lessons

| # | Lesson | What you produce |
|---|---|---|
| 16.1 | [Decision framework](01-decision-framework.md) | Memory-matched model/format sweeps; measured FP16 vs Q8_0 vs Q4_K_M speed on the reference GPU |
| 16.2 | [Optimization profiles A–F](02-optimization-profiles.md) | A profile × hardware table with fit, KV, max context, max sequences and decode bounds; runnable commands per profile |

## Code

| File | What it does | Needs |
|---|---|---|
| [`code/profile_table.py`](code/profile_table.py) | Profile table (default), model × format sweep (`--sweep`), CPU/GPU split table (`--hybrid`), all from `llmlab.vram`; includes an assert-based self-check | CPU only, < 1 s |
| [`code/bench_quants.py`](code/bench_quants.py) | `llama-bench` on the same GGUF model at FP16 / Q8_0 / Q4_K_M; prints measured vs bandwidth-bound decode speed; logs to `~/llm-lab/results/selection_quant_bench.jsonl` | llama.cpp binaries, GGUF files in `~/llm-lab/models/gguf` |

## How to run

From the course root, with the course venv (`~/llm-lab/venv/Scripts/python` on Windows):

```bash
# calculators (no GPU, no download)
python modules/16-selection/code/profile_table.py
python modules/16-selection/code/profile_table.py --sweep --hardware 24g
python modules/16-selection/code/profile_table.py --sweep --hardware 8g --models Llama-3.1-8B --formats q8_0 q6_k q5_k_m q4_k_m --kv-dtype q8_0
python modules/16-selection/code/profile_table.py --hybrid

# measurement (GPU; always through the lab lock)
python tools/gpu_lock_run.py python modules/16-selection/code/bench_quants.py
python tools/gpu_lock_run.py python modules/16-selection/code/bench_quants.py --ngl 0   # CPU-only comparison
```

Hardware keys: `ref6g` (reference machine), `8g`, `12g`, `24g`, `2x24g`, `apple32`, `cpu32`. Edit the
`HARDWARE` dict to describe your own machine (usable memory, bandwidth, number of GPUs), or `PROFILES` to add
configurations. No extra packages are needed beyond the course venv.

## Key numbers to remember (derivations in the lessons)

- llama.cpp KLD vs FP16 on Llama-3-8B: q8_0 0.0014 · q6_K 0.0055 · q5_K_M 0.011 · q4_K_M 0.031 · q2_K 0.445
  (top-token agreement 97.7 % → 71.1 %). The knee is around 4–5 bits.
- Llama-3.1-8B KV cache: 128 KiB/token in FP16; the KV cache equals the Q4_K_M weights at ~37K tokens.
- Decode bound = bandwidth / bytes per token. Layer split over 2 GPUs doubles capacity, not single-stream speed.
- Hybrid offload speed is a byte-weighted harmonic mean of GPU and RAM bandwidth — the RAM share dominates, except
  for MoE expert offload (`--cpu-moe`), where only active experts are read from RAM.
- Measured on the reference GPU (Qwen2.5-0.5B, llama.cpp b12952): decode 107 tok/s (FP16) → 203 (Q8_0) → 236
  (Q4_K_M); prefill ~8,000 tok/s for all three.

## Checkpoint 4

Without notes, given a GPU, a user count and a quality bar: choose the model size, weight format, KV precision,
context length and runtime; compute fit, KV memory, maximum context and a decode bound; write the exact launch
command; and design the benchmark (llama-bench / P5 harness, TTFT and tok/s at the target concurrency) and the
evaluation (task eval + KLD vs 16-bit) that would prove the choice. The final project
([`projects/final-optimization-platform`](../../projects/final-optimization-platform/)) automates this.

## References

- Dettmers & Zettlemoyer (2022), *The case for 4-bit precision: k-bit Inference Scaling Laws*,
  https://arxiv.org/abs/2212.09720
- Kurtic et al. (2024), *"Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-Offs in LLM Quantization*,
  https://arxiv.org/abs/2411.02355
- Ouyang et al. (2024), *Low-Bit Quantization Favors Undertrained LLMs*, https://arxiv.org/abs/2411.17691
- llama.cpp perplexity README (KLD scoreboards): https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md
- vLLM engine arguments: https://docs.vllm.ai/en/latest/configuration/engine_args.html
- Ollama FAQ: https://docs.ollama.com/faq

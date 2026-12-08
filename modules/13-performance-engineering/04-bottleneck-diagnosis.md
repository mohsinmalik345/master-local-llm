# Lesson 13.4 — Bottleneck diagnosis

> **Track notes:** `diagnose.py` needs an NVIDIA GPU and a Hugging Face model (default Qwen2.5-0.5B-Instruct). The
> decision tree and the `diagnose()` verdict function are hardware-independent; for llama.cpp/Ollama use the manual
> probes in §5.3 (they work on CUDA, Metal and CPU builds). Apple: replace the profiler busy-time probe with
> Instruments' GPU timeline; the rest of the tree applies. **Prerequisites:** 13.1–13.3, 7.2, 8.1–8.3, 10.3
> (offloading). **Effort:** 2–3 hours.

## 1. Learning objectives

1. Name the eight usual bottlenecks of local LLM inference — GPU compute, VRAM capacity, memory bandwidth, CPU,
   PCIe transfers, attention, KV-cache growth, runtime overhead — and the *measurement* that identifies each.
2. Walk a decision tree from a symptom ("slow", "OOM", "slow on long prompts") to a verified cause.
3. Run `diagnose.py`, read its probes, and extend its verdict rules.
4. Choose the optimisation that addresses the diagnosed bottleneck — and know which popular optimisations will do
   nothing for it.

## 2. Conceptual explanation

### 2.1 One question per bottleneck

| Bottleneck | Question that identifies it | Probe (measurement) | Typical fix |
|---|---|---|---|
| **GPU compute** | Does the phase run near peak TFLOP/s? | prefill FLOPs / time vs measured peak | it is healthy; lower precision (FP8/INT8 tensor cores), smaller model, faster GPU |
| **VRAM capacity** | Is peak memory near the limit, or are there OOMs / allocator retries / sysmem fallback? | `torch.cuda.memory_stats()`, `nvidia-smi`, llama.cpp buffer log | quantize weights/KV, shorter context, smaller batch, offload |
| **Memory bandwidth** | Does decode move weights at ≥ 50 % of measured bandwidth? | decode ms/token vs `weight bytes / bandwidth` | fewer bytes (quantization), more tokens per read (batching, speculative) |
| **CPU** | Is the model (or part) running on the CPU, or is the CPU at 100 % while the GPU idles? | device placement, CPU utilisation, `-ngl` | put layers on GPU; on CPU-only, threads = physical cores, memory bandwidth |
| **PCIe transfers** | Are weights or KV crossing PCIe every step? | offloaded fraction × bytes / PCIe GB/s | fewer offloaded layers, quantize to fit, keep KV on GPU |
| **Attention** | Does prefill time grow ~N² or is the profiler full of `bmm`/`softmax` on N×N? | prefill at 2 lengths; profiler kernel names | fused attention (SDPA/cuDNN/FlashAttention), check the backend actually used |
| **KV growth** | Does decode slow down as the context grows? | decode ms/token at short vs long context | KV quantization, GQA/MLA models, sliding window, shorter context |
| **Runtime overhead** | Is the GPU idle between kernels during decode? | profiler kernel time / wall time per token | CUDA graphs, compiled/fused runtimes (llama.cpp, vLLM), batching |

### 2.2 Symptoms are ambiguous; measurements are not

"Decode is slow" can be bandwidth (normal), overhead (fixable by changing runtime), PCIe (offload), or KV growth
(long context). The same symptom calls for opposite fixes: quantizing weights helps the first and third, does
nothing for the second, and can even hurt prefill (Lesson 13.1). Diagnosis = measuring until one explanation fits all
numbers.

## 3. Internal mechanics — the decision tree

```mermaid
flowchart TD
    A[Symptom] --> B{OOM, sysmem fallback, or\npeak memory > 90% of VRAM?}
    B -- yes --> V[VRAM capacity:\nquantize weights/KV, cut context/batch, offload]
    B -- no --> C{"Any weights on CPU/disk?\n(device_map, -ngl < layers)"}
    C -- yes --> P[PCIe transfers:\nfit more layers on GPU, smaller quant]
    C -- no --> D{Which phase is slow?}
    D -- decode --> E{GPU busy < 60%\nof each decode step?}
    E -- yes --> O[Runtime overhead:\nCUDA graphs / compiled runtime / batching]
    E -- no --> F{decode ms/token >= 1.3x\nat long vs short context?}
    F -- yes --> K[KV growth / decode attention:\nKV quant, GQA model, shorter context]
    F -- no --> G{decode >= 50% of\nbandwidth roofline?}
    G -- yes --> M["Memory bandwidth (at roofline):\nfewer bytes or more tokens per read"]
    G -- no --> X["Inefficient kernels:\nprofile (dequant? fp32? non-fused ops?)"]
    D -- prefill / TTFT --> H{prefill >= 40% of peak TFLOP/s?}
    H -- yes --> Cc["GPU compute (healthy):\nlower precision, smaller model, chunking for latency"]
    H -- no --> I{time ~ N^2 or N×N kernels\nin profile?}
    I -- yes --> At[Attention backend:\nSDPA/cuDNN/FlashAttention]
    I -- no --> Y[Small model / launch-bound / dequant:\nbatch more tokens, check kernels]
    D -- whole system --> Z{CPU at 100%, GPU idle?\nmodel on CPU?}
    Z -- yes --> Cpu[CPU-bound: tokenization, sampling,\nPython, or CPU inference]
```

The order matters: capacity and placement problems mask everything else (a spilled or offloaded model makes every
other measurement meaningless), so they are checked first.

## 4. Mathematics — the probe formulas

Variables: `W` weight bytes read per token (active weights), `B` measured bandwidth, `P` measured peak TFLOP/s,
`N_p` prompt tokens, `params` parameter count, `t_dec` measured decode time per token, `t_pre` prefill time,
`k` KV bytes per token, `L` context length, `f_off` fraction of weight bytes offloaded, `B_pcie` PCIe bandwidth.

- **Bandwidth roofline (decode):** `t_roof = (W + k·L) / B`. Efficiency `η_bw = t_roof / t_dec`.
- **Compute efficiency (prefill):** `η_c = 2·params·N_p / t_pre / P` (ignores attention FLOPs; fine for short prompts).
- **GPU busy fraction:** `β = Σ kernel time / wall time` per decode step (profiler).
- **KV slowdown:** `σ = t_dec(L_long) / t_dec(L_short)`; the model predicts `σ ≈ (W + k·L_long)/(W + k·L_short)` when
  bandwidth-bound.
- **PCIe cost of offload:** `t_pcie ≈ f_off · W / B_pcie` per token (accelerate-style offload streams offloaded
  weights every forward pass).

**Worked example (the reference run below, Qwen2.5-0.5B bf16):** `W = 0.92 GiB = 0.99 GB`, `B = 127 GB/s` →
`t_roof = 7.8 ms`. Measured `t_dec = 38.0 ms` → `η_bw = 20 %`. Profiler: kernels 8.7 ms of 38.0 ms → `β = 23 %`. The
GPU is idle 77 % of each step: overhead, not bandwidth. KV: `k = 12 KiB`, L = 4,096 → `k·L = 48 MiB`, so a pure
bandwidth model predicts `σ = (0.99 + 0.05)/0.99 = 1.05`; measured `σ = 1.25` — decode attention in eager/SDPA-math
mode costs more than its bytes (see the SDPA finding in Lesson 8.1), but the 1.25 stays below the 1.3 threshold.

**Worked example (offload):** Qwen2.5-1.5B bf16 (3.1 GB) with 1 GiB allowed on the GPU → ~2 GB streamed from pinned
host memory per token at the measured 8.8 GB/s → ≥ 230 ms per token (≤ 4.4 tok/s) before any compute. Project 6
measures this case.

## 5. Practical implementation

### 5.1 The probes and the verdict

[`code/diagnose.py`](code/diagnose.py) measures ceilings first (copy bandwidth, bf16 matmul peak, pinned
host→device bandwidth), loads the model, then runs the seven probes and passes the measurements to a pure function
`diagnose(m)` whose thresholds are in `THRESHOLDS` (all *heuristic* — tune them for your stack). Tests in
`tests/test_perf.py` exercise the verdict logic without a GPU.

```bash
python tools/gpu_lock_run.py python modules/13-performance-engineering/code/diagnose.py
```

Output on the reference machine (Qwen2.5-0.5B-Instruct, bf16, Transformers 5.25.1, defaults):

```text
model=Qwen/Qwen2.5-0.5B-Instruct params=494M weights=0.92 GiB  offloaded=0%
P2 ceilings: copy bandwidth 127 GB/s | bf16 matmul 44.1 TFLOP/s | pinned H2D 8.8 GB/s
P3 decode @128: 38.01 ms/token (26 tok/s); bandwidth roofline 7.75 ms/token -> 20% of roofline
P4 GPU busy per decode token: 8.72 ms of 38.01 ms (23%)
P5 decode @4096: 47.69 ms/token -> 1.25x the short-context time
P6 prefill 2048 tokens: 725.3 ms = 2824 tok/s, ~2.8 TFLOP/s (6% of peak)
P7 memory: peak allocated 3.10 GiB of 6.00 GiB (52%), alloc retries=0, OOMs=0
VERDICT (highest priority first):
  1. Runtime overhead (CPU / kernel launch): GPU busy only 23% of each decode step; the rest is Python/launch gaps
  2. Prefill inefficiency (attention backend / dtype / tiny model): prefill reaches only 6% of peak TFLOP/s
```

Interpreting it:

1. **Overhead dominates decode.** 8.7 ms of GPU work per token, 38 ms of wall time. Quantizing this model would cut
   the 8.7 ms, not the 29 ms of gaps — almost no gain. The fix is a runtime with less per-token overhead: the same
   model in llama.cpp decodes at 226 tok/s (Lesson 8.2), CUDA graphs (Lesson 8.3) remove launches.
2. **Prefill at 6 % of peak.** Three contributions, each checkable: (a) the model is tiny (896-wide matrices are small
   GEMMs), (b) Lesson 8.1 found that Transformers' `sdpa` path runs PyTorch's *math* attention on this Windows build
   for GQA models (the N×N softmax shows up in the profile), and (c) the 44 TFLOP/s "peak" was a short burst at high
   clocks — sustained it is ~24 (Lesson 13.2), so the honest efficiency is ~12 %. The peak-allocated 3.1 GiB for a
   1 GiB model is also a clue: the 4,096-token probe materialised N×N attention tensors.
3. **Not bottlenecks:** VRAM (52 %), PCIe (no offload), KV growth (1.25× < 1.3×).

### 5.2 Forcing other verdicts

```bash
# PCIe: keep only 1 GiB of a 3 GiB model on the GPU
python tools/gpu_lock_run.py python modules/13-performance-engineering/code/diagnose.py \
    --model Qwen/Qwen2.5-1.5B-Instruct --device-map auto --max-gpu-mem 1GiB --long-context 1024
# KV growth: a long context
python tools/gpu_lock_run.py python modules/13-performance-engineering/code/diagnose.py --long-context 16384
```

The first should produce "PCIe transfers (weight offload)" at the top (Project 6 measures this configuration's
speed: see its report). Run the second yourself and check whether `σ` crosses 1.3 and whether VRAM pressure appears
(math attention at 16K tokens needs ~14 GiB — it will not fit; that is the point of Lesson 8.1).

### 5.3 Manual probes for llama.cpp and Ollama

| Probe | llama.cpp | Ollama |
|---|---|---|
| placement | log line `offloaded 29/29 layers to GPU`; `-ngl` | `ollama ps` → "100% GPU" or "48%/52% CPU/GPU" |
| VRAM | `CUDA0 model/KV/compute buffer size` in the log | `ollama ps` size; `nvidia-smi` |
| bandwidth efficiency | `llama-bench -p 0 -n 128` tok/s × model file size vs measured bandwidth | `ollama run --verbose` eval rate × size |
| KV growth | `llama-bench -n 128 -d 0,4096,16384` (depth) | longer prompts, compare eval rate |
| prefill compute | `llama-bench -p 512,2048` | prompt eval rate |
| overhead | compare with `GGML_CUDA_DISABLE_GRAPHS=1` (Lesson 8.3) | — |
| CPU | Task Manager / `htop` while generating; `-t` threads | Task Manager; the `num_thread` option (API/Modelfile) |

Example from this course's measurements: llama.cpp decodes Qwen2.5-0.5B Q4_K_M at 226 tok/s = 4.4 ms/token; the file
is 0.49 GB → 0.49 GB / 4.4 ms = 111 GB/s ≈ 65–85 % of the 127–170 GB/s bandwidth measured in different sessions.
That is a bandwidth-bound, healthy runtime: only fewer bytes or batching will make it faster.

## 6. Performance implications — what each fix does to each bottleneck

| Fix ↓ / Bottleneck → | compute | VRAM cap. | bandwidth | CPU | PCIe | attention | KV growth | overhead |
|---|---|---|---|---|---|---|---|---|
| 4-bit weights | − (dequant cost) | ++ | ++ | 0 | ++ (fewer bytes to move/fit) | 0 | 0 | 0 |
| KV quantization | 0/− | + | + at long ctx | 0 | 0 | 0 | ++ | 0 |
| Fused attention | + | ++ (prefill) | 0 | 0 | 0 | ++ | + | + |
| CUDA graphs / compiled runtime | 0 | − (static buffers) | 0 | + | 0 | 0 | 0 | ++ |
| Batching | ++ (fills GPU) | − (more KV) | ++ (amortised reads) | 0 | + | 0 | − | + |
| Speculative decoding | − (extra FLOPs) | − (draft) | + at batch 1 | 0 | 0 | 0 | 0 | 0/− |
| More layers on GPU (`-ngl`) | 0 | − | 0 | ++ | ++ | 0 | 0 | 0 |

(`++` large help, `+` some help, `0` none, `−` hurts.) No row is all pluses: every optimisation is a bet on a
particular bottleneck.

## 7. Experiments

1. Run `diagnose.py` on Qwen2.5-1.5B-Instruct. Which verdict changes and why (hint: larger GEMMs, more weight bytes
   per launch)?
2. Run it with `--device-map auto --max-gpu-mem 1GiB` and verify the PCIe formula of §4 against the measured decode
   time.
3. Add a probe for **tokenizer/CPU cost**: time `tokenizer(prompt)` and `tokenizer.decode` for a 4,000-token prompt;
   add a CPU rule to `diagnose()` when it exceeds 10 % of TTFT.
4. Add a probe that measures decode at batch 1 and batch 8 (pad-free random inputs) and report the batching gain;
   a large gain confirms a bandwidth- or overhead-bound decode.
5. For llama.cpp, write `diagnose_llamacpp.py` that runs `llama-bench` with `-p 512 -n 128 -d 0,8192` and applies the
   same verdict function.

## 8. Common mistakes

- Optimising before measuring (quantizing an overhead-bound model; adding FlashAttention to fix slow decode).
- Comparing decode speed to the datasheet bandwidth instead of the *measured* bandwidth.
- Missing the Windows sysmem fallback: no OOM, just a 30× slowdown (Lesson 8.1). Check `nvidia-smi` "shared memory"
  usage in Task Manager.
- Profiling with the profiler's own overhead included in "wall time" (Lesson 13.3).
- Using a single long-context run to judge KV growth without a short-context baseline.
- Diagnosing with a cold model (first call includes loading and graph capture).

## 9. Best practices

- Check capacity and placement first, then split prefill vs decode, then measure efficiency against measured
  ceilings.
- Keep a per-machine "ceilings" file (bandwidth, peak TFLOP/s, PCIe) measured with the same conditions you benchmark
  under (Lesson 13.1).
- Every verdict must cite a number; rerun the probe after the fix to confirm the bottleneck moved.
- Expect the bottleneck to move: fixing overhead exposes bandwidth; fixing capacity with offload exposes PCIe.

## 10. Knowledge checks

1. Decode takes 20 ms/token; the weights are 2 GB; bandwidth 160 GB/s. What fraction of the roofline is that? What
   would you check next?
2. A model is 70 % offloaded with accelerate. Weights 6 GB, PCIe 12 GB/s. Lower bound on ms/token?
3. Profiler: decode GPU kernel time 9 ms of 10 ms wall. Is CUDA graphing likely to help much?
4. Prefill of 4,096 tokens takes 4× longer than of 2,048 tokens. Which bottleneck does that suggest?
5. Why must VRAM capacity and placement be checked before bandwidth efficiency?
6. *Implementation:* extend `diagnose()` with a rule "CPU sampling bottleneck" that fires when `m["sampling_ms"]` is
   more than 20 % of decode time, and add a unit test.

<details>
<summary>Answers</summary>

1. `t_roof = 2 / 160 = 12.5 ms` → 62.5 %: reasonably bandwidth-bound. Next: KV growth (is context long?) and whether
   batching or quantization is acceptable; check busy fraction to confirm.
2. `0.7 × 6 GB / 12 GB/s = 350 ms` per token (≤ 2.9 tok/s) — before compute.
3. No: the GPU is busy 90 % of the step; at most ~10 % gain. Look at bandwidth/kernels instead.
4. Quadratic growth → attention not fused (or a math backend): check the profiler for N×N `bmm`/`softmax` kernels.
5. Spilled (sysmem fallback) or offloaded weights change every timing; efficiency numbers are meaningless until the
   model fits where you think it is.
6. `if m.get("sampling_ms", 0) > 0.2 * m.get("decode_ms", inf): out.append(("CPU sampling", ...))`; test with a dict
   that triggers it and one that does not.

</details>

## References

- Williams, Waterman, Patterson. *Roofline: An Insightful Visual Performance Model for Multicore Architectures*
  (CACM 2009). https://doi.org/10.1145/1498765.1498785
- PyTorch profiler recipe: https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html
- PyTorch CUDA memory stats (`torch.cuda.memory_stats`): https://pytorch.org/docs/stable/generated/torch.cuda.memory_stats.html
- Hugging Face Accelerate, big model inference / offloading: https://huggingface.co/docs/accelerate/usage_guides/big_modeling
- llama.cpp `llama-bench` README: https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench
- Ollama FAQ (GPU/CPU split in `ollama ps`): https://github.com/ollama/ollama/blob/main/docs/faq.md

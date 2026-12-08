# Lesson 6.3 — Activations, overhead & calibration

> **Track notes:** `calibrate_transformers.py` needs a CUDA GPU. `calibrate_llamacpp.py` runs with any llama.cpp
> build (CUDA, Metal — buffers named `MTL0` — or CPU with `-ngl 0`; adjust the device name it reads). Both are short
> (< 2 min) and must run through `tools/gpu_lock_run.py` on the shared lab machine.
> **Prerequisites:** Lessons 6.1–6.2, M03 Lesson 3.2. **Effort:** 2.5 hours.

## 1. Learning objectives

1. Explain where activation memory comes from during prefill and decode, why eager attention is quadratic and
   SDPA/FlashAttention linear, and why chunked prefill bounds the peak.
2. Name the fixed costs — CUDA context, kernel images, library workspaces, engine buffers — and measure them.
3. Measure a real model's memory in Transformers and llama.cpp at several context lengths, attribute every MiB to a
   term of the memory model, and compute the estimator's error.
4. Calibrate `llmlab.vram`'s heuristic terms (`runtime_overhead_gib`, activations, compute buffers) for your machine
   and engine.

## 2. Conceptual explanation

### 2.1 Activations: the transient term

During a forward pass each layer creates intermediate tensors: the normalised input, Q/K/V, the attention output,
the MLP's gate and up projections and their product. They live only until the next layer has consumed them, so the
**peak** activation memory is roughly *one layer's worth* for all tokens in flight, plus a few tensors that survive
across layers (the residual stream) and the final logits:

```
per token, one layer (BF16):  residual + norm + q + k + v + attn_out  ≈ 4·h   values   (GQA k,v are smaller)
                              gate + up + gate⊙up                     ≈ 3·i   values
logits:                       vocab values (FP32) — for the LAST position only in Transformers' generate
```

`llmlab.vram.activation_bytes()` encodes exactly this: `tokens × (4h + 3i) × 2 B + vocab × 4 B`. For Qwen2.5-0.5B
(h = 896, i = 4864): 36.4 KB per token → 0.139 GiB at 4,096 tokens.

### 2.2 Attention: where it becomes quadratic

Plain ("eager") attention materialises the score matrix `softmax(QKᵀ/√d)` of shape `[heads, n, n]`, in FP32 for
stability: `14 × n² × 4 B` for Qwen2.5-0.5B → 0.94 GB at 4K tokens, **15 GB at 16K**, per layer. Fused kernels —
PyTorch SDPA's FlashAttention and memory-efficient backends, FlashAttention-2/3, llama.cpp `-fa on`, vLLM — compute
attention tile by tile and never store the full matrix: memory O(n).

### 2.3 Chunked prefill

Activations scale with tokens processed *per forward pass*, not with context. llama.cpp processes prompts in
micro-batches of `-ub` tokens (default 512); vLLM chunks prefill (`max_num_batched_tokens`). Plain
`model.generate()` in Transformers processes the whole prompt in one pass, so its activation peak grows with prompt
length. (Transformers 5.25 has a `prefill_chunk_size` generation option used when preparing static caches.) llmlab models
the difference with `estimate(..., prefill_chunk=512)`.

### 2.4 The fixed costs

| Term | What | Typical |
|---|---|---|
| CUDA context | driver state + every loaded kernel image (PyTorch, cuBLAS, cuDNN, …) | 0.3–1 GiB; measured ≈0.9 GiB for torch 2.8 on the Windows reference laptop |
| cuBLAS/cuBLASLt workspace | GEMM scratch, per handle/stream; allocated through PyTorch's caching allocator | 4–32 MiB (`CUBLAS_WORKSPACE_CONFIG`) |
| llama.cpp compute buffer | the worst-case graph for one micro-batch, **including logits for every token of the micro-batch** | ≈ `ub × vocab × 4 B` + MLP intermediates: ≈300 MiB for Qwen2.5 at `-ub 512` |
| llama.cpp output/host buffers | logits copy, CPU-side graph parts | < 20 MiB here |
| allocator caching | PyTorch keeps freed blocks; `reserved − allocated` | 0–30% of dynamic memory |

### 2.5 Calibration, in one sentence

Run the real engine at a few contexts, read **its own accounting** (PyTorch allocator counters, llama.cpp buffer
lines, `nvidia-smi`), subtract the exact terms (weights, KV), and fit what is left to the heuristic terms.

## 3. Internal mechanics

### 3.1 What each counter means

| Counter | Source | Contains |
|---|---|---|
| `torch.cuda.memory_allocated()` | PyTorch | live tensors |
| `torch.cuda.max_memory_allocated()` | PyTorch | peak of the above since `reset_peak_memory_stats()` |
| `torch.cuda.memory_reserved()` | PyTorch | allocated + cached free blocks |
| `torch.cuda.mem_get_info()` | CUDA driver | (free, total) for the whole device, all processes |
| `nvidia-smi memory.used` | driver | same as `total − free` |
| llama.cpp `model/KV/compute buffer size` | ggml-backend | each pre-allocated buffer, per device |
| llama.cpp `memory breakdown` | ggml + driver | `total = free + (self = model + context + compute) + unaccounted` |

On a shared machine, other processes' memory appears in `nvidia-smi` and in llama.cpp's "unaccounted". The scripts
read `nvidia-smi` **before** creating a CUDA context and subtract it.

### 3.2 A Windows surprise: no FlashAttention in PyTorch, and an O(n²) fallback

The first calibration run on the reference laptop showed activation peaks of **2.1 GiB at 4K tokens and 8.3 GiB at
8K** for a 0.5B model — 15–30× the heuristic, and the 8K run "succeeded" with 10.25 GiB *reserved on a 6 GiB GPU*.
Two causes, both verified:

1. **PyTorch's Windows wheels contain no FlashAttention kernel.** Forcing each SDPA backend on the reference machine:
   `FLASH_ATTENTION` → "No available kernel"; `EFFICIENT_ATTENTION` and `CUDNN_ATTENTION` → OK. Transformers 5.25
   calls SDPA with `enable_gqa=True` for GQA models on CUDA (`transformers/integrations/sdpa_attention.py`,
   `use_gqa_in_sdpa()` assumes the flash kernel exists), and the memory-efficient kernel does not support
   `enable_gqa`. PyTorch therefore falls back to the **math** backend, which materialises `[1, 14, n, n]` scores —
   eager-attention memory under the name "sdpa". (On Linux, the flash kernel handles it and none of this happens.)
2. **WDDM sysmem fallback** (Lesson 6.1 §3.3): instead of OOM, the driver backed the excess with shared system memory
   over PCIe.

The fix used by all scripts in this module and in M07/P4 (`repeat_kv_for_sdpa()`): make Transformers repeat the K/V
heads itself before calling SDPA, so the memory-efficient kernel is eligible:

```python
import transformers.integrations.sdpa_attention as sdpa
sdpa.use_gqa_in_sdpa = lambda *args, **kwargs: False   # repeat K/V heads -> mem-efficient SDPA kernel
```

Measured peak above the weights (prefill, logits for the last token only):

| Context | Transformers default (math fallback) | with K/V repeat (mem-efficient kernel) |
|---|---|---|
| 4,096 | 2.173 GiB | 0.195 GiB |
| 16,384 | (spills into shared memory) | 0.754 GiB |

Pass `--native-gqa` to the scripts to see the default behaviour. Repeating K/V heads costs a temporary
`[1, 14, n, 64]` copy per layer — linear, and small.

## 4. Mathematics

### 4.1 Activation heuristic vs measurement

```
A_pred(n) = n · (4·896 + 3·4864) · 2 B + 151,936 · 4 B = 36,352·n + 607,744 B
n = 4,096:   0.139 GiB          measured (peak − weights − KV) = 0.195 − 0.047 = 0.148 GiB   (−6%)
n = 16,384:  0.556 GiB          measured                         0.754 − 0.188 = 0.566 GiB   (−2%)
```

The heuristic is within ~6% of Transformers + memory-efficient SDPA for this model. It is **not** a model of eager
attention or of the math fallback: add `heads × n² × 4 B` for those (`activation_bytes(..., attention="eager")`).

### 4.2 llama.cpp's compute buffer

llama.cpp reserves the graph for the worst case of one micro-batch, in which **every** token of the micro-batch
produces logits (perplexity and embedding modes need that):

```
logits      = ub × vocab × 4 B = 512 × 151,936 × 4 B = 296.8 MiB
measured compute buffer (-c 1024 … 32768) = 304.8 … 335.8 MiB
```

So for llama.cpp, model the compute buffer as `ub·vocab·4 + small(context)`; the remainder (8 → 39 MiB) grows slowly
with context (attention tiles and masks). `llmlab.vram.activation_bytes(spec, 512)` predicts 18.3 MiB because it
counts logits for one position only — a 17× underestimate for llama.cpp, and a calibration you must apply when
planning llama.cpp memory for small models (for Llama-3.1-8B: 512 × 128,256 × 4 B = 250 MiB).

### 4.3 Error of the total

```
error % = (predicted_total − measured_total) / measured_total × 100
```

measured on the device as `nvidia-smi used − other processes` (Transformers) or llama.cpp's `self + unaccounted −
other processes`.

## 5. Practical implementation

### 5.1 Transformers

```bash
python tools/gpu_lock_run.py python modules/06-vram-calculation/code/calibrate_transformers.py
```

The script reads `nvidia-smi` before touching CUDA (other processes), creates the context (bare context cost), loads
Qwen2.5-0.5B in BF16 (weights), then for each context runs one prefill with `logits_to_keep=1` plus one decode step
and records the KV tensors' exact bytes, the peak, the reserved pool and the device total. Output on the reference
machine:

```
nvidia-smi after context creation: 0.084 GiB above the other processes
GPU: NVIDIA RTX 1000 Ada Generation Laptop GPU  total 6.00 GiB, other processes 0.09 GiB
bare CUDA context: 0.954 GiB   weights allocated: 0.928 GiB (predicted 0.920)

   ctx |  KV meas  KV pred | act meas act pred | reserved | non-torch |  device   pred   err%
---------------------------------------------------------------------------------------------
  1024 |    0.012    0.012 |    0.044    0.035 |    1.023 |     0.969 |   1.993   1.57  -21.2
  4096 |    0.047    0.047 |    0.148    0.139 |    1.197 |     0.969 |   2.167   1.72  -20.8
  8192 |    0.094    0.094 |    0.287    0.278 |    1.396 |     0.969 |   2.366   1.91  -19.2
 16384 |    0.188    0.188 |    0.567    0.555 |    1.822 |     0.969 |   2.792   2.30  -17.6
 32768 |    0.375    0.375 |    1.126    1.110 |    2.654 |     0.969 |   3.624   3.08  -15.0
```

Column by column:

- **Weights**: 0.928 GiB allocated vs 0.920 predicted (the extra 8 MiB are buffers such as RoPE tables; +0.9%).
- **KV**: identical to three decimals at every context — exact arithmetic.
- **Activations** (`peak − weights − KV`): 3–9% above the heuristic, the gap shrinking with context (the fixed
  part — embedding output, logits — is relatively larger at 1K).
- **reserved**: the caching allocator keeps the peak's blocks; `reserved − (weights + KV + act)` ≈ 0.04–0.13 GiB is
  caching/fragmentation (≈ 5–10% of the dynamic memory, close to the 5% default).
- **non-torch ≈ 0.97 GiB, constant**: the CUDA context and lazily loaded kernels/libraries. Note the two views of the
  same moment: `cudaMemGetInfo` (what PyTorch and llama.cpp use, and what decides whether an allocation succeeds)
  shows 0.95 GiB gone at context creation, while `nvidia-smi` under the Windows WDDM driver attributes only 0.08 GiB.
  Trust the allocator's view for planning: that memory is not available to you, whatever the tool shows.
- **err%**: the default 0.6 GiB overhead underestimates the total by 15–21%. With the measured 0.97 GiB the same
  estimator gives 1.94 / 2.09 / 2.28 / 2.67 / 3.45 GiB → **−2.7%, −3.8%, −3.6%, −4.4%, −4.8%**: the remaining gap is
  allocator caching above the 5% fragmentation default.

### 5.2 llama.cpp

```bash
python tools/gpu_lock_run.py python modules/06-vram-calculation/code/calibrate_llamacpp.py --gguf fp16
python tools/gpu_lock_run.py python modules/06-vram-calculation/code/calibrate_llamacpp.py --gguf q4_k_m --contexts 4096 32768
```

`run_llama()` runs `llama-completion -c N -n 1 -ngl 99 -fa on --fit off -no-cnv -lv 4` and `parse_llama_log()`
extracts every buffer line. Output on the reference machine (b12952, MiB):

```
model qwen2.5-0.5b-instruct-fp16.gguf: file 1207.8 MiB, llmlab predicts weights 942.3 MiB (fp16)

   ctx | GPU model CPU model |      KV KV pred | compute act pred |  self unacc. | pred tot
-------------------------------------------------------------------------------------------
  1024 |     942.4     259.7 |    12.0    12.0 |   304.8     18.3 |  1259   1072 |     1589
  4096 |     942.4     259.7 |    48.0    48.0 |   307.8     18.3 |  1298   1071 |     1626
  8192 |     942.4     259.7 |    96.0    96.0 |   311.8     18.3 |  1350   1071 |     1677
 16384 |     942.4     259.7 |   192.0   192.0 |   319.8     18.3 |  1454   1071 |     1778
 32768 |     942.4     259.7 |   384.0   384.0 |   335.8     18.3 |  1662   1071 |     1979

model qwen2.5-0.5b-instruct-q4_k_m.gguf: file 468.6 MiB, llmlab predicts weights 285.6 MiB (q4_k_m)

   ctx | GPU model CPU model |      KV KV pred | compute act pred |  self unacc. | pred tot
-------------------------------------------------------------------------------------------
  4096 |     373.7      89.3 |    48.0    48.0 |   307.8     18.3 |     0      0 |      970
 32768 |     373.7      89.3 |   384.0   384.0 |   335.8     18.3 |  1093   1070 |     1322
```

(For the q4_k_m 4096 row the final memory-breakdown line was not captured, hence the zeros; the buffer lines were.)

And the KV type sweep from Project 4 (`kv_experiment_llamacpp.py --part memory`):

```
   ctx |    f16 KV  pred |   q8_0 KV  pred |   q4_0 KV  pred | compute MiB (f16)
  1024 |    12.0    12.0 |     6.4     6.4 |     3.4     3.4 | 304.77
  2048 |    24.0    24.0 |    12.8    12.8 |     6.8     6.8 | 305.77
  4096 |    48.0    48.0 |    25.5    25.5 |    13.5    13.5 | 307.77
  8192 |    96.0    96.0 |    51.0    51.0 |    27.0    27.0 | 311.77
 16384 |   192.0   192.0 |   102.0   102.0 |    54.0    54.0 | 319.77
 32768 |   384.0   384.0 |   204.0   204.0 |   108.0   108.0 | 335.77
```

### 5.3 Attribution and error

llama.cpp, FP16 GGUF, 32K context — every MiB accounted:

| Term | Measured (MiB) | llmlab predicted (MiB) | Error | Verdict |
|---|---|---|---|---|
| Weights on GPU | 942.4 | 942.3 | 0.0% | exact (coincidence for tied models: GGUF's duplicated output is on GPU, token_embd on CPU) |
| KV cache | 384.0 | 384.0 | 0.0% | exact, all KV types |
| Compute buffer | 335.8 | 18.3 + 5% frag ≈ 37 | −89% | heuristic does not model llama.cpp's micro-batch logits |
| Context + cuBLAS + other processes ("unaccounted") | 1071 (≈ 970 without the ~100 MiB of other processes) | 614 (0.6 GiB) | −37% | overhead must be calibrated |
| **Total on device** | 1662 + ≈970 ≈ **2630** | **1979** | **−25%** | |

For q4_k_m the weights are the error source instead: GPU 373.7 MiB vs predicted 285.6 MiB (−24%), because this
small model's "Q4_K_M" is 6.16 bpw (Lesson 6.2).

Transformers, BF16 (from §5.1): weights exact; KV exact; activations within ~6% with the memory-efficient kernel;
CUDA context ≈ 0.9 GiB vs the default 0.6 GiB assumption.

### 5.4 Calibrated settings for this machine

| Engine | `runtime_overhead_gib` | Activations | Weights |
|---|---|---|---|
| Transformers (torch 2.8, Windows) | ≈ 0.95 (measured context; add ~0.1 for libraries loaded on first use) | `activation_bytes(spec, n)` (whole prompt), K/V-repeat fix on | exact |
| llama.cpp b12952 CUDA | ≈ 0.95 (unaccounted minus other processes) | `ub × vocab × 4 B` + 10% | real file bytes minus `token_embd` |

With these, the llama.cpp comparison becomes 2,254 vs 2,238 MiB at 1K (+0.7%) and 2,626 vs 2,641 MiB at 32K (−0.6%),
and the Transformers comparison −2.7% to −4.8% (section 5.1). In Project 3, pass
`--overhead 0.95` and, for llama.cpp with small models, add the compute buffer by hand (an extension task).

## 6. Performance implications

- **Activation peaks are a prefill problem.** Decode activations are one token's worth (KB). Long prompts with
  whole-prompt prefill (plain Transformers) are where OOMs happen; chunked prefill (llama.cpp `-ub`, vLLM) trades a
  little prefill speed for a bounded peak.
- **`-ub` is a speed/memory dial in llama.cpp:** larger micro-batches = faster prompt processing (better GEMM
  efficiency) and a larger compute buffer (≈ linearly, mostly logits).
- **Fixed overhead dominates small models:** on this laptop a 0.5B model uses ~2.6 GiB of device memory, of which
  only 0.9 GiB are weights. For a 7B Q4 model the same ~1 GiB overhead is ~20%.
- **Silent spills are the worst outcome:** the Windows math-fallback run did not crash; it became slow. Always
  compare measured peak with physical VRAM.

## 7. Experiments

1. Run `calibrate_transformers.py --native-gqa --contexts 1024 2048 4096` and compare the activation column with the
   default run. Predict the 2048 value from `14 × n² × 4 B` first.
2. Run `calibrate_llamacpp.py` with `-ub` changed (edit `extra=["-ub", "128"]` in `run_llama`) and fit
   `compute ≈ a·ub + b`. Check `a ≈ vocab × 4 B`.
3. Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and re-run the Transformers calibration. What happens to
   `reserved − peak`?
4. Compute your machine's calibrated overhead and re-run Lesson 6.4's tables with `--overhead`. Which rows changed
   GPU class?

## 8. Common mistakes

- Calibrating while another process uses the GPU (always subtract a baseline; use the lab lock).
- Measuring a full forward pass's logits by accident (`model(ids)` without `logits_to_keep=1` computes `n × vocab`
  FP32 logits: 9.3 GiB at 16K tokens for a 152K vocabulary).
- Trusting `memory_allocated()` as "the memory used" — the device also holds the context and the allocator cache.
- Assuming "sdpa" means FlashAttention. Check which backend ran (`torch.nn.attention.sdpa_kernel` to force one).
- Reading llama.cpp's compute buffer as "activations of my prompt" — it is a worst-case reservation, sized by `-ub`.
- Leaving `--fit on` while calibrating llama.cpp.

## 9. Best practices

- Calibrate once per (machine, engine, version) and write the numbers down; re-calibrate after driver or PyTorch
  upgrades.
- Calibrate at ≥ 3 context lengths: the slope gives KV + activations, the intercept gives fixed costs.
- Prefer engines' own accounting (llama.cpp buffer lines, vLLM start-up log) over `nvidia-smi` deltas.
- Keep a 10% margin even after calibration: kernels, drivers and other processes change.

## 10. Knowledge checks

1. Why is decode-time activation memory negligible?
2. Qwen2.5-0.5B, eager attention, 8K-token prompt: size of one layer's FP32 score matrix?
3. Why is llama.cpp's compute buffer ≈300 MiB for a 0.5B model, and what flag changes it?
4. On the reference machine, what made "sdpa" behave like eager attention, and what was the fix?
5. *Exercise:* add a `--prefill-chunk` option to `calibrate_transformers.py` that feeds the prompt in chunks into a
   `DynamicCache`, and show the activation peak becomes independent of context.
6. *Exercise:* write `fit_overhead(records)` that takes the saved `vram_calibration` records and returns the
   least-squares intercept of `device_gib − weights − kv − act` across contexts.

<details><summary>Answers</summary>

1. Only one token per sequence is in flight: per layer a few vectors of width h or i, plus one row of logits.
2. 14 × 8192² × 4 B = 3.76 GB (3.5 GiB) per layer (freed after the layer, but the softmax often needs a second
   buffer).
3. It reserves logits for all 512 tokens of a micro-batch: 512 × 151,936 × 4 B ≈ 297 MiB. `-ub` (micro-batch size).
4. Windows PyTorch wheels lack the FlashAttention kernel; Transformers requested native GQA (`enable_gqa=True`), which
   the memory-efficient kernel cannot do, so SDPA fell back to the math kernel. Repeating K/V heads before SDPA
   (`use_gqa_in_sdpa → False`) re-enabled the memory-efficient kernel.
5. Loop `for s in range(0, n, chunk): out = model(ids[:, s:s+chunk], cache=cache, logits_to_keep=1)`.
6. `numpy.polyfit(contexts, residuals, 0)` or simply the mean of the residuals if there is no trend.
</details>

## References

- Dao et al., *FlashAttention* (2022), https://arxiv.org/abs/2205.14135 ; *FlashAttention-2* (2023), https://arxiv.org/abs/2307.08691
- PyTorch, *scaled_dot_product_attention* and backend selection, https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
- PyTorch, *CUDA semantics — memory management*, https://pytorch.org/docs/stable/notes/cuda.html#memory-management
- NVIDIA cuBLAS documentation (workspace), https://docs.nvidia.com/cuda/cublas/
- llama.cpp, https://github.com/ggml-org/llama.cpp
- Agrawal et al., *SARATHI: chunked prefills* (2023), https://arxiv.org/abs/2308.16369

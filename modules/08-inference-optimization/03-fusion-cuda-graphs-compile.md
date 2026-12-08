# Lesson 8.3 — Kernel fusion, CUDA graphs, torch.compile and static caches

> **Track notes:** `cuda_graph_demo.py` and `compile_static_cache.py` need an NVIDIA GPU. `torch.compile` with the
> Inductor backend needs `triton`, which the reference Windows venv does not have. The lesson shows that error and
> the working alternatives. On Linux/WSL2, `pip install triton` (bundled with Linux torch wheels) enables Inductor:
> 🔒 Requires: Linux or WSL2 + NVIDIA GPU. The llama.cpp commands run on every GPU track.
> **Prerequisites:** 3.4 (launch overhead, bandwidth), 8.1. **Effort:** 2 hours.

## 1. Learning objectives

1. Explain why a decode step of a small model is dominated by **kernel-launch overhead**, not by maths or bandwidth.
2. Explain kernel fusion (fewer kernels, fewer round-trips to VRAM) and where engines use it.
3. Capture and replay a CUDA graph by hand and measure the speed-up.
4. Use static KV caches and `torch.compile` in Transformers `generate()`, and recognise when they do not help.
5. Measure CUDA graphs and fused FlashAttention in llama.cpp.

## 2. Conceptual explanation

A decode step of Qwen2.5-0.5B runs about 1,400 kernels (Lesson 13.3 counts them). Each launch costs the CPU
roughly 5–20 µs: Python dispatch, then the PyTorch dispatcher, then the CUDA driver. Most of those kernels are tiny,
because at M = 1 an RMSNorm or a residual add touches a few KB. So the GPU sits idle while it waits for the next
launch. Lesson 13.4 measured the GPU at only 23 % busy during HF decode.

There are three cures, and they stack:

- **Fusion** merges several element-wise ops (or a matmul plus its epilogue) into one kernel. That gives fewer
  launches and keeps intermediates in registers or SRAM instead of writing them to VRAM. FlashAttention (8.1) is the
  extreme case: it fuses QKᵀ, softmax and ·V into one kernel. Fused RMSNorm, SwiGLU and RoPE kernels are standard in
  vLLM, SGLang, TensorRT-LLM and llama.cpp. Transformers can pull them from the Hub through the `kernels` package
  (`use_kernels`).
- **CUDA graphs** record a fixed sequence of kernels once and replay it with a single launch. The kernels are
  unchanged, but the CPU cost disappears. The catch is that shapes and memory addresses must be static. That is why
  graphs need a **static KV cache** (pre-allocated to `max_cache_len`) instead of a cache that grows with
  `torch.cat`.
- **Compilers** (`torch.compile` with Inductor) trace the model and generate fused Triton kernels. With
  `mode="reduce-overhead"` they also wrap the result in CUDA graphs.

## 3. Internal mechanics

- Capture: run warm-up iterations on a side stream (so lazy allocations and cuBLAS workspaces exist), then use
  `with torch.cuda.graph(g): y = model(x)`. Every kernel and pointer is frozen into the graph.
- Replay: copy new inputs *into* the captured input tensor, call `g.replay()`, and read the captured output tensor.
- In HF `generate`, `cache_implementation="static"` creates a `StaticCache`. When it is present, generate
  auto-compiles the decode step using a `CompileConfig` (default: Inductor, `reduce-overhead`).
  `disable_compile=True` turns that off.
- llama.cpp builds its own CUDA graph per decode step and reuses it while the graph topology is unchanged.
  `GGML_CUDA_DISABLE_GRAPHS=1` disables this.

## 4. Mathematics

Step time ≈ max(GPU work, CPU launch time). With K kernels at a launch cost of t_l each:

```text
T_eager ≈ max(W / BW, K · t_l) + ε        T_graph ≈ W / BW + t_replay
```

For the demo below: K = 360, W = 599 MiB, BW ≈ 165 GB/s, which gives a W/BW floor of 3.8 ms. The eager run takes
16.4 ms, which implies t_l ≈ 45 µs per kernel *including Python*. A graph removes almost all of that. Once the
GPU work is large (M = 512 tokens), the K · t_l term is hidden behind compute and the gain shrinks.

## 5. Practical implementation

### 5.1 CUDA graphs by hand (`cuda_graph_demo.py`)

The script builds 24 decoder-style MLP blocks with the Qwen2.5-0.5B shapes and random bf16 weights. It times eager
execution against graph replay and asserts that the replay reproduces the eager output.

```bash
python tools/gpu_lock_run.py python modules/08-inference-optimization/code/cuda_graph_demo.py
```

```text
24 MLP blocks, hidden 896, intermediate 4864: 599 MiB bf16 weights
kernels per forward: 360 (15 per block)
 tokens  eager ms  graph ms speed-up  weights-read floor ms
      1    16.425     4.737     3.47                  3.804
     16    16.830     4.569     3.68                  3.804
    512    24.344    20.360     1.20                  3.804
```

Decode-sized inputs (1 or 16 tokens) run **3.5–3.7× faster** and land within 25 % of the bandwidth floor. Prefill
(512 tokens) gains only 1.2×, because it is compute-bound.

### 5.2 Static cache + compile in Transformers (`compile_static_cache.py`)

```bash
python tools/gpu_lock_run.py python modules/08-inference-optimization/code/compile_static_cache.py
```

```text
torch 2.8.0+cu128; triton installed: False
W1204 00:49:58.802000 18560 site-packages\torch\_inductor\utils.py:1436] [0/0] Not enough SMs to use max_autotune_gemm mode
prompt tokens=42 new tokens=64 (greedy)
variant              1st call s  TTFT ms decode tok/s  same tokens as dynamic?
dynamic                    4.48     58.6         21.7  -
static                     2.69     67.8         26.2  True
static+inductor      FAILED: TritonMissing: Cannot find a working triton installation. Either the package is not installed or it is too old. Mor
static+cudagraphs          9.49     47.6          7.4  True
```

How to read it:

- **Static cache alone** gives +21 % decode, because it removes the per-step `torch.cat` and reallocation.
- **Inductor** cannot run without Triton on Windows.
- **`backend="cudagraphs"`** (graphs without Triton) is *3× slower* here. It produced the same tokens, but in HF
  generate the compiled function re-records graphs or falls back as the cache position changes. In this setup the
  per-step overhead got worse, not better.

Compare that with the 3.5× gain from hand capture in 5.1. Graph speed-ups depend on whether the shapes really are
static. Verify the gain rather than assume it.

The **Hub kernels trap** was found in Lesson 8.4. If the `kernels` package is installed, Transformers 5.x defaults
to `use_kernels=True` and pulls in Liger kernels. Those need Triton and crashed on this machine. Pass
`use_kernels=False` (or set `USE_HUB_KERNELS=0`).

### 5.3 llama.cpp: fused attention and graphs

```bash
llama-bench -m qwen2.5-0.5b-instruct-q4_k_m.gguf -ngl 99 -fa off,on -p 512,4096 -n 128
GGML_CUDA_DISABLE_GRAPHS=1 llama-bench -m qwen2.5-0.5b-instruct-q4_k_m.gguf -ngl 99 -p 0 -n 128
```

| test | fa off t/s | fa on t/s |
|---|---:|---:|
| pp512 | 10926.95 ± 255.97 | 14295.29 ± 706.01 |
| pp4096 | 5050.42 ± 53.40 | 12962.96 ± 439.42 |
| tg128 | 232.12 ± 1.86 | 252.15 ± 3.93 |

CUDA graphs on gave tg128 = **222.04 ± 6.41** t/s. With `GGML_CUDA_DISABLE_GRAPHS=1` it was **177.31 ± 1.68**
(+25 % with graphs). The gain from fused attention grows with context: 2.6× at 4,096 tokens of prefill. C++ engines
already pay little launch overhead, so graphs help them less than they help Python eager (Lesson 13.4: 227 tok/s
for llama.cpp vs ~26 for HF).

## 6. Performance implications

| Technique | Prefill | Decode | TTFT | VRAM |
|---|---|---|---|---|
| Fused attention | large gain at long context | small | better | less (no N×N matrix) |
| CUDA graphs | ~none | large gain for small models / batch | slightly better | small extra pool |
| Static cache | none | modest | none | pre-allocated `max_cache_len` |
| torch.compile (Inductor) | moderate | large (with graphs) | worse on first call (compilation) | small |

## 7. Experiments

1. Run `cuda_graph_demo.py --tokens 1 64 128 256` and find where the speed-up drops below 1.5×.
2. Change `--layers 4` and explain why the speed-up ratio barely changes.
3. On Linux with Triton, rerun `compile_static_cache.py` and compare `static+inductor` to the hand-graph floor.
4. Run llama-bench with `-fa on,off -p 8192` and plot the gain against context.

## 8. Common mistakes

- Timing the first call of a compiled model (it includes 3–10 s of compilation).
- Capturing a graph without side-stream warm-up, which gives capture errors or wrong cuBLAS workspaces.
- Feeding new data by rebinding the Python variable instead of using `static_x.copy_(new)`.
- Assuming `torch.compile` works on Windows without Triton.
- Leaving `use_kernels` at its default when the `kernels` package is present.

## 9. Best practices

- Count the kernels per step (profiler) before you optimise. If K · t_l exceeds W/BW, attack overhead first.
- Prefer engines that already fuse and graph (llama.cpp, vLLM, SGLang) over hand-tuning HF eager.
- Always check token equality after compile or graph changes, as the script does.

## 10. Knowledge checks

1. Why does a CUDA graph help decode at M = 1 but not prefill at M = 512? *(Launch-bound vs compute-bound.)*
2. Why does graph capture require a static KV cache? *(Fixed addresses and shapes.)*
3. From the demo numbers, estimate the per-kernel overhead. *((16.4 − 3.8) ms / 360 ≈ 35–45 µs.)*
4. Why can `backend="cudagraphs"` be slower than eager? *(Re-recording and fallbacks when the shapes or positions
   change.)*

## References

- PyTorch docs, "CUDA Graphs" (`torch.cuda.graph`), and `torch.compile` tutorial (PyTorch 2.8).
- Transformers docs, "Optimizing inference: static cache and torch.compile" (v5.x).
- llama.cpp `ggml-cuda` source (CUDA graph support; `GGML_CUDA_DISABLE_GRAPHS`).
- Dao et al., FlashAttention-2 (2023).

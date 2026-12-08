# Lesson 3.5 — Offloading & multi-GPU overview

> **Track notes:** `offload_demo.py` (Transformers + Accelerate) needs a CUDA GPU; `offload_llamacpp.py` needs the
> llama.cpp binaries (`llama-bench`) and a GGUF file — both run on Windows, Linux and WSL2. **Apple:** unified
> memory makes CPU↔GPU offloading unnecessary; llama.cpp's `-ngl` still applies (Metal). Multi-GPU parts are
> 🔒 Requires: two or more GPUs — commands are given and marked unverified-here; Module 14 goes deep.
> **Prerequisites:** Lessons 3.2 and 3.4. **Effort:** 2 hours.

## 1. Learning objectives

1. Explain the three meanings of "offloading" (weights streamed to the GPU, layers computed on the CPU, KV cache or
   experts placed in RAM) and predict the speed of each from bandwidths.
2. Use llama.cpp's `-ngl`, `-ot`/`--n-cpu-moe` and `-nkvo`, and Transformers/Accelerate's `device_map` +
   `max_memory`, and know which one to choose.
3. Measure the cost of partial offloading on the reference machine and compare it with the formula.
4. Describe pipeline, tensor and expert parallelism across GPUs, what interconnect each needs, and what each
   does to capacity, decode speed and throughput.

## 2. Conceptual explanation

When a model does not fit in VRAM you have four options: a smaller model, more aggressive quantization
(Module 5), more VRAM (another GPU, a bigger GPU, unified memory), or **offloading** — keeping part of the model
in system RAM (or on disk). Lesson 3.2 gave the numbers that decide whether offloading is tolerable on the
reference machine: VRAM ~180 GB/s, PCIe ~6 GB/s (gen 3 ×8 as negotiated), CPU RAM roughly 60–90 GB/s theoretical
for dual-channel DDR5 (less in practice for a single process).

### "Offloading" means different things in different tools

| Mode | Where weights live | Where the math runs | Per-token data movement | Tools |
|---|---|---|---|---|
| **A. Streamed (weight) offload** | RAM (or disk) | GPU | the offloaded weights cross PCIe *every forward pass* | Accelerate `device_map="auto"` + `max_memory`, DeepSpeed ZeRO-Inference, FlexGen |
| **B. Split compute (layer offload)** | first N layers VRAM, rest RAM | GPU for its layers, **CPU for the rest** | only the hidden state (KBs) crosses PCIe | llama.cpp / Ollama `-ngl N` ("offload N layers *to the GPU*") |
| **C. Partial tensor placement** | big-but-sparse tensors (MoE experts) or the KV cache in RAM | CPU for those tensors | small | llama.cpp `-ot "exps=CPU"`, `--n-cpu-moe N`, `-nkvo`; HF `OffloadedCache` |
| **D. Disk offload / mmap** | SSD, paged in on demand | GPU or CPU | SSD reads (GB/s at best) | Accelerate `offload_folder`, llama.cpp mmap (default) |

Note the inverted vocabulary: in llama.cpp, "GPU offloading" means moving layers *onto* the GPU (`--n-gpu-layers`,
default `auto` in this build); in Accelerate, "CPU offloading" means moving weights *off* the GPU.

### Which mode is faster?

* **Mode A** reads offloaded weights over PCIe each token. At 6 GB/s, every GB offloaded costs ≥ 167 ms per
  token. It is the right tool for *batch/throughput* jobs (one transfer serves a big batch) and for running
  something that otherwise would not run at all — not for interactive chat.
* **Mode B** reads CPU-resident weights from RAM *by the CPU* (~40–80 GB/s effective with many threads) and
  never ships them over PCIe. Usually 5–10× better than mode A for decode. The CPU's compute is weak, so prefill
  of CPU layers is slow.
* **Mode C for MoE** is the sweet spot of modern local inference: attention and shared layers (used by every token)
  stay on the GPU; the huge expert tensors (each token uses only a few experts) stay in RAM and are computed by the
  CPU. A 30B-A3B or larger MoE runs on a 6–12 GB GPU at usable speed because only the *active* expert bytes are read
  per token.

### Multi-GPU in one paragraph each (Module 14 has the details)

* **Pipeline / layer split** — GPU 0 holds layers 0–15, GPU 1 layers 16–31; the hidden state hops between them.
  Capacity adds up; batch-1 decode is *not* faster (the GPUs work one after the other), only throughput with many
  requests in flight improves. Works fine over PCIe. (llama.cpp `--split-mode layer` with `--tensor-split`,
  Accelerate `device_map="auto"` over several GPUs, vLLM `--pipeline-parallel-size`.)
* **Tensor parallelism** — every weight matrix is sliced across GPUs; each GPU reads only its slice, so the
  bandwidths add and batch-1 decode gets faster (ideally ×N). Costs two all-reduce communications per layer per
  token, so it wants NVLink or at least fast PCIe with peer-to-peer. (vLLM `--tensor-parallel-size N`,
  llama.cpp `--split-mode row`/`tensor`, TensorRT-LLM.)
* **Expert parallelism** — for MoE models, different experts on different GPUs; tokens are routed with all-to-all
  communication.
* **Data parallelism / replicas** — a full copy per GPU, each serving different requests. Simplest; needs the model
  to fit on one GPU.

## 3. Internal mechanics

### Accelerate's big-model inference (mode A)

`from_pretrained(..., device_map="auto", max_memory={0: "500MiB", "cpu": "6GiB"})` computes a placement: fill GPU 0
up to its budget, put the remaining modules on "cpu" (or "disk"). Modules placed on the CPU get **hooks** that, at
each forward call, copy that module's weights to the GPU, run it there, and drop the copy. The model's
`hf_device_map` attribute shows the placement. Because the copy happens in the forward pass, each generated token
pays the transfer again.

### llama.cpp's split (mode B)

llama.cpp loads the GGUF (memory-mapped), allocates `-ngl` layers' tensors in CUDA buffers and the rest in CPU
buffers. The compute graph is split at the boundaries: GPU layers run as CUDA kernels, CPU layers with its
SIMD/AVX kernels on `-t` threads, and only activations cross PCIe. With `--op-offload` (default true), large
*prompt-processing* matmuls of CPU-resident weights may be shipped to the GPU anyway, because during prefill
transferring the weights once per batch beats computing them on the CPU. The KV cache of a layer lives with that
layer unless `-nkvo` keeps all KV in RAM.

### Windows spill-over is an accidental, worst-case mode A

Lesson 3.2: with "Sysmem Fallback" enabled, the driver itself places overflow allocations in system RAM and the
GPU reads them over PCIe at every access — mode A without any of the scheduling intelligence. Prefer explicit
offloading (B or C) and turn the fallback off.

## 4. Mathematics

Let W_g, W_c, W_p be weight bytes on the GPU, computed on the CPU, and streamed over PCIe; B_g, B_c, B_p the
corresponding effective bandwidths; t_o fixed per-token overhead.

**Decode time per token:** `t ≈ W_g/B_g + W_c/B_c + W_p/B_p + t_o`

**Worked example 1 — Mode A on the reference machine (Qwen2.5-0.5B, BF16, 0.99 GB).** GPU budget 500 MiB →
roughly half the decoder layers plus the embeddings... (Accelerate decides; section 5 shows the actual map.) If
0.5 GB is streamed per token: 0.5 / 6.0 = 83 ms → ≤ 12 tok/s, versus 17.7 tok/s fully on GPU in the same
(launch-bound) framework.

**Worked example 2 — Mode B for Qwen2.5-1.5B Q4_K_M (1.12 GB, 28 layers) with half the layers on the CPU.**
GPU: 0.56 GB / 165 GB/s = 3.4 ms; CPU: 0.56 GB / (assume 40 GB/s effective) = 14 ms → ~17.4 ms → ≤ 57 tok/s,
against ≤ 147 tok/s (165/1.12) with everything on the GPU. In mode A the CPU half would cost 0.56/6 = 93 ms →
≤ 10 tok/s.

**Worked example 3 — 8B model at Q4_K_M (4.9 GB) on the 6 GB laptop.** Budget ~4.6 GB for weights after the
desktop, CUDA context and a 4K KV cache (0.5 GiB): GPU 4.0 GB, CPU 0.9 GB (mode B):
4.0/165 + 0.9/40 = 24 + 22 = 46 ms → ≤ 22 tok/s — the last 18% of the model costs as much time as the first 82%.

**Worked example 4 — tensor parallelism, 2 × RTX 4090.** Llama-3.1-8B BF16 (16 GB): single GPU bound
1,008/16.06 ≈ 63 tok/s; TP=2: each GPU reads 8 GB → ≤ 126 tok/s minus all-reduce cost: 2 all-reduces × 32 layers ×
(hidden 4,096 × 2 bytes) per token = 0.5 MB/token — tiny in bytes but 64 latency-bound collectives per token; over
PCIe (no NVLink on 4090s) each costs tens of µs → several ms per token. Realistic gain is well below 2× at batch 1
(heuristic; Module 14 measures such effects).

## 5. Practical implementation

### 5.1 Transformers + Accelerate, three placements: [`code/offload_demo.py`](code/offload_demo.py)

```bash
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/offload_demo.py
```

The script passes `use_kernels=False` to `from_pretrained`: in Transformers 5.25 Hub kernels are enabled by default
and, when a `device_map` is given, Transformers tried to load the `kernels-community/liger-kernels` package, which
imports Triton — not available on Windows — and failed with `ModuleNotFoundError: No module named 'triton'`
(observed on the reference machine). `use_kernels=False` (or the environment variable `USE_HUB_KERNELS=0`) avoids it.

**Output on the reference machine:**

```
gpu    modules on CPU:   0/  1  weights in VRAM  0.92 GiB  TTFT    75.3 ms  decode   12.3 tok/s
Some parameters are on the meta device because they were offloaded to the cpu.
split  modules on CPU:  19/ 28  weights in VRAM  0.46 GiB  TTFT   383.7 ms  decode    3.0 tok/s
cpu    modules on CPU:   1/  1  weights in VRAM  0.46 GiB  TTFT   283.5 ms  decode    7.3 tok/s
```

(Qwen2.5-0.5B-Instruct, BF16, 32 greedy tokens. The `cpu` row's VRAM column is memory still allocated from the
previous `split` model when the measurement ended — Accelerate's hooks kept those tensors alive until the process
exited; the CPU model itself uses no VRAM. The `gpu` row is slower than lesson 3.4's 17.7 tok/s because this run
uses an attention mask, a short chat prompt, and a different moment of GPU clock/contention; within one run the
three rows are comparable.)

Reading it:

* **Streamed offload (`split`) is the slowest of all: 3.0 tok/s**, with 19 of 28 placement units (decoder layers,
  embeddings, norm) on the CPU and ~0.46 GiB of weights streamed per token. The PCIe bound for that is
  0.49 GB / 6 GB/s ≈ 82 ms → ≤ 12 tok/s; the hooks add per-module synchronous, pageable copies on top.
* **Running the whole model on the CPU (7.3 tok/s) beats streaming half of it to the GPU (3.0 tok/s).** Moving
  weights over a 6 GB/s link every token is worse than computing them where they already are.
* Prefill (TTFT) shows the same order: GPU 75 ms, CPU 284 ms, streamed 384 ms.

### 5.2 llama.cpp: decode and prefill vs layers on the GPU: [`code/offload_llamacpp.py`](code/offload_llamacpp.py)

```bash
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/offload_llamacpp.py
```

It runs `llama-bench -m qwen2.5-1.5b-instruct-q4_k_m.gguf -ngl 0,7,14,21,28,99 -p 256 -n 32 -r 2 -t 8 -o json`.

**Output on the reference machine:**

```
running: llama-bench.exe -m ~/llm-lab/models/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf -ngl 0,7,14,21,28,99 -p 256 -n 32 -r 2 -t 8 -o json

model: qwen2 1.5B Q4_K - Medium, 1.11 GB, 1.78 B params, backend CUDA, build 445d5f041
 -ngl     test      tok/s
    0    pp256     1688.0
    0     tg32       37.9
    7    pp256     1895.1
    7     tg32       49.6
   14    pp256     2070.0
   14     tg32       65.9
   21    pp256     2990.7
   21     tg32       85.2
   28    pp256     5003.4
   28     tg32      105.1
   99    pp256     5686.4
   99     tg32      113.7
```

(The `running:` line is shortened here; the script prints full Windows paths. `pp256` = processing a 256-token
prompt, `tg32` = generating 32 tokens. Qwen2.5-1.5B has 28 decoder layers; `-ngl 99` also puts the output layer on
the GPU. The 1.78 B "params" counts the embedding matrix and the tied output layer separately.)

Reading it with the formula of section 4:

* **All on GPU: 113.7 tok/s** → 1.11 GB × 113.7 = 126 GB/s effective, 76% of the measured 165 GB/s VRAM bandwidth.
* **All on CPU (`-ngl 0`): 37.9 tok/s** → 1.11 × 37.9 = **42 GB/s effective CPU bandwidth** with 8 threads (the
  40 GB/s assumed in section 4 was close).
* **Half the layers (`-ngl 14`)**: predicted t = 0.5/113.7 + 0.5/37.9 = 17.6 ms → 57 tok/s; measured **65.9 tok/s**.
  The first-order formula is in the right place; the split of *bytes* is not exactly half (embedding/output
  tensors are not decoder layers), and per-token overheads are not purely proportional.
* **Even `-ngl 0` used the GPU for prefill** (1,688 tok/s, far above what 8 CPU threads do on a 1.5B model):
  `--op-offload` (default on) ships large prompt matmuls to the GPU. Prefill climbs to 5,686 tok/s with everything
  on the GPU.
* **Compare with Accelerate:** llama.cpp with *all* layers on the CPU (37.9 tok/s, 1.5B, 4-bit) is 12.6× faster
  than Accelerate streaming half of a 0.5B BF16 model (3.0 tok/s). Choose the offloading *mode* first.

### 5.3 Other llama.cpp placement flags (verified in `llama-cli --help`, build b12952)

```bash
# keep all MoE expert tensors in RAM (computed on CPU), everything else on GPU
llama-server -m model.gguf -ngl 99 --cpu-moe
# only the experts of the first N layers in RAM
llama-server -m model.gguf -ngl 99 --n-cpu-moe 20
# arbitrary tensor placement by regex: here, all expert FFN tensors to CPU
llama-server -m model.gguf -ngl 99 -ot "exps=CPU"
# keep the KV cache in system RAM (saves VRAM, costs speed at long context)
llama-server -m model.gguf -ngl 99 -nkvo
# multi-GPU: layer split 60/40 across two GPUs   (🔒 Requires: 2 GPUs; unverified here)
llama-server -m model.gguf -ngl 99 --split-mode layer --tensor-split 0.6,0.4
```

vLLM tensor parallelism (🔒 Requires: Linux/WSL2 + 2 GPUs + vLLM; written from vLLM docs, unverified here):
`vllm serve Qwen/Qwen2.5-7B-Instruct --tensor-parallel-size 2`.

## 6. Performance implications

* **Every byte read from RAM per token costs ~4× (CPU compute, mode B) to ~30× (PCIe streaming, mode A) a byte read
  from VRAM** on the reference machine. Offload as little as possible; offload the tensors used least per token
  (MoE experts) first.
* **Quantize before you offload**: Q4_K_M instead of Q8_0 often makes the model fit entirely and is both faster
  and simpler than splitting a Q8 model.
* **Prefill suffers differently from decode**: CPU layers are compute-poor, so prompt processing slows more than
  generation in mode B (llama.cpp mitigates with `--op-offload`).
* **KV cache in RAM** (`-nkvo`) frees VRAM for weights but makes attention CPU-bound at long context.
* **Multi-GPU**: layer split adds capacity, not batch-1 speed; tensor parallelism adds speed but needs fast links.
  Two consumer GPUs over PCIe are often best used as two replicas (data parallel) or a layer split for capacity.
* **Apple unified memory** avoids the whole problem for capacity (e.g. 128 GB Macs), at 273–819 GB/s bandwidth
  depending on the chip.

## 7. Experiments

1. **Fill in the formula.** From 5.2, take decode tok/s at `-ngl 0` (all CPU) and `-ngl 99` (all GPU); derive B_c and
   B_g effective (model bytes × tok/s), then predict tok/s for `-ngl 14` with the formula and compare with the
   measurement.
2. **Mode A budget sweep.** Run `offload_demo.py --placements split --gpu-mib 300` and `--gpu-mib 800`; plot decode
   tok/s against the GB streamed per token (from `hf_device_map`).
3. **KV in RAM.** Run `llama-bench -m qwen2.5-1.5b-instruct-q4_k_m.gguf -ngl 99 -nkvo 0,1 -p 2048 -n 32` and explain
   the difference in pp and tg (check `llama-bench --help` for the `-nkvo` option first).
4. **Threads.** For `-ngl 0`, sweep `-t 4,8,16`. Where does decode stop improving? (Memory bandwidth, not cores,
   is the limit.)
5. **Plan a 2-GPU setup on paper**: 2 × RTX 4060 Ti 16 GB vs 1 × RTX 4090 24 GB for Qwen2.5-32B Q4_K_M (≈ 19.9 GB).
   Compute capacity fit and decode bound for layer split vs TP=2.

## 8. Common mistakes

* **Using Accelerate offloading for interactive chat** and concluding the model is unusable; llama.cpp's split
  would be several times faster.
* **Leaving Windows Sysmem Fallback on** and getting accidental, invisible offloading.
* **Expecting two GPUs with a layer split to double decode speed.**
* **Pinning or offloading on a machine without free RAM**: the lab machine has ~4–5 GiB free; offloading 8 GB
  would push the OS into paging (and to disk speeds).
* **Forgetting that the KV cache also needs a home**: with `-ngl` partial, each layer's KV goes with its layer.
* **Mixing up `-ngl` semantics**: in recent llama.cpp builds the default is `auto` (fits as many layers as VRAM
  allows); older docs say the default is 0.

## 9. Best practices

* Order of preference when a model does not fit: smaller quant → MoE expert offload (`--n-cpu-moe`/`-ot`) →
  partial layer offload (`-ngl`) → KV in RAM → streamed weight offload → disk.
* Leave ~0.5–1 GiB VRAM headroom; use `llama-fit-params` / the "auto" ngl or Module 6's estimator to choose N.
* Measure decode and prefill separately for each placement and record placement, threads and bandwidths.
* For multi-GPU, decide by goal: capacity → layer split; latency → tensor parallel with NVLink/P2P; throughput
  with a model that fits → replicas.

## 10. Knowledge checks

1. Why is llama.cpp's partial `-ngl` usually much faster than Accelerate's CPU offload for the same split?
2. Compute the decode bound for a model with 3 GB on the GPU (165 GB/s) and 1 GB streamed over a 6 GB/s link.
3. Why do MoE models offload so well with `--cpu-moe`?
4. Two GPUs with a layer split serve one user. Why is decode not faster than one GPU (assuming the model fits on
   one)? What does improve?
5. What does `-nkvo` trade?
6. Why did the Transformers run need `use_kernels=False` on Windows?
7. *Implementation:* write `split_decode_bound(w_gpu_gb, w_cpu_gb, w_pcie_gb, bw_gpu=165, bw_cpu=40, bw_pcie=6)` and
   reproduce worked examples 2 and 3.

<details>
<summary>Answers</summary>

1. llama.cpp computes CPU-resident layers on the CPU from RAM (RAM bandwidth, tens of GB/s), shipping only
   activations; Accelerate copies those layers' weights over PCIe (~6 GB/s here) every forward pass.
2. t = 3/165 + 1/6 = 0.018 + 0.167 = 0.185 s → ≤ 5.4 tok/s. The 1 GB over PCIe is 90% of the time.
3. Each token activates only a few experts, so the bytes read per token from RAM are a small fraction of the
   expert weights, while the always-used attention/shared weights and KV cache stay in fast VRAM.
4. Layers run sequentially: GPU 1 waits for GPU 0's output for each token, so per-token time is the sum of both
   halves ≈ the time of one GPU reading all weights. Capacity improves (bigger model/context), and throughput with
   many concurrent requests (pipelining).
5. VRAM (the KV cache moves to RAM) for speed: attention over the cache runs on the CPU / reads over PCIe,
   increasingly costly at long contexts.
6. Transformers 5.25 enables Hub kernels by default; with a `device_map` it tried to load liger-kernels, which
   import Triton, unavailable on Windows → ModuleNotFoundError. Disabling kernels uses the built-in PyTorch path.
7. ```python
   def split_decode_bound(w_gpu_gb, w_cpu_gb, w_pcie_gb, bw_gpu=165, bw_cpu=40, bw_pcie=6):
       return 1 / (w_gpu_gb / bw_gpu + w_cpu_gb / bw_cpu + w_pcie_gb / bw_pcie)
   split_decode_bound(0.56, 0.56, 0)   # ~57 tok/s (example 2)
   split_decode_bound(4.0, 0.9, 0)     # ~22 tok/s (example 3)
   ```
</details>

## References

* Hugging Face Accelerate, *Big model inference* (device_map, max_memory, offload): https://huggingface.co/docs/accelerate/usage_guides/big_modeling
* Hugging Face Transformers, *Kernels / `use_kernels`* (Hub kernels integration): https://huggingface.co/docs/transformers/main/en/kernel_doc/overview
* llama.cpp repository and `llama-cli --help` (flags `-ngl`, `-sm`, `-ts`, `-ot`, `--cpu-moe`, `--n-cpu-moe`, `-nkvo`):
  https://github.com/ggml-org/llama.cpp
* vLLM docs, *Distributed inference and serving*: https://docs.vllm.ai/en/latest/serving/distributed_serving.html
* Y. Sheng et al., *FlexGen: High-Throughput Generative Inference of LLMs with a Single GPU*, 2023:
  https://arxiv.org/abs/2303.06865
* M. Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*
  (tensor parallelism), 2019: https://arxiv.org/abs/1909.08053

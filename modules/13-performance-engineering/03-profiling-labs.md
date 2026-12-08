# Lesson 13.3 — Profiling labs: torch.profiler, Nsight Systems, Nsight Compute, allocator

> **Track notes:** `profile_lab.py` and `fragmentation_demo.py` need an NVIDIA GPU. `torch.profiler` with CPU
> activities also runs on CPU. Nsight Systems (`nsys`) and Nsight Compute (`ncu`) are NVIDIA tools for Windows and
> Linux. Nsight Compute's hardware counters need admin rights, or the "allow GPU performance counters to all users"
> setting: 🔒 Requires: admin / `NVreg_RestrictProfilingToAdminUsers=0`. Apple: use Instruments (Metal System Trace)
> instead. **Prerequisites:** 13.1, 13.2. **Effort:** 2–3 hours.

## 1. Learning objectives

1. Get the kernel list, kernel times and GPU idle time of prefill and decode with `torch.profiler`.
2. Use NVTX ranges and `nsys` to see a whole run's timeline with low overhead.
3. Know what `ncu` measures (per-kernel achieved bandwidth and occupancy) and what it needs to run.
4. Read the CUDA caching allocator's statistics and recognise fragmentation.

## 2. Conceptual explanation

The profilers answer different questions, at different costs:

| Tool | Question | Overhead |
|---|---|---|
| CUDA events (13.2) | how long did this region take on the GPU? | ~0 |
| `torch.profiler` | which ops and kernels ran, and for how long? | high (45 % here) |
| `nsys` | what did the CPU, the GPU and the memcpys do over time? | low |
| `ncu` | why is *this one* kernel slow? | very high (it replays each kernel many times) |

Work top-down. Start with the timeline (is the GPU even busy?), then find the top kernels, and only then look at a
single kernel's counters.

## 3. Internal mechanics

- `torch.profiler` hooks the PyTorch dispatcher (CPU ops) and CUPTI (GPU kernels). `record_function("decode")`
  adds named ranges. Those ranges also appear as pseudo-events, so `profile_lab.py` filters them out before it
  counts kernels.
- `nsys` intercepts CUDA API calls and NVTX ranges (`torch.cuda.nvtx.range_push/pop`) system-wide, and writes a
  `.nsys-rep` file.
- `ncu` serialises kernels and replays each one to collect hardware counters.
- The caching allocator keeps freed blocks *reserved* for reuse. `memory_stats()` exposes allocated, reserved,
  inactive-split and segment counts.

## 4. Mathematics

GPU busy fraction = Σ kernel time / wall time. Profiler overhead = (profiled − unprofiled) / unprofiled.

Fragmentation: a request for S bytes fails to reuse the cache when the largest free cached block is smaller than S,
even if the total cached-free memory is at least S.

## 5. Practical implementation

### 5.1 torch.profiler (`profile_lab.py`)

```bash
python tools/gpu_lock_run.py python modules/13-performance-engineering/code/profile_lab.py
```

```text
model=Qwen/Qwen2.5-0.5B-Instruct bf16, prompt=1024, decode steps=16, wall=1641.2 ms

[prefill] kernels=939 per pass; GPU kernel time 90.00 ms; CPU-side region wall 261.08 ms per pass
    12.8%   11.559 ms  ampere_sgemm_128x128_nn
    11.7%   10.522 ms  _ZN43_GLOBAL__N__c5dc35cd_10_SoftMax_cu_0af7be2120softmax_warp_forwardIfffLi10ELb0ELb0EEEv
    11.4%   10.256 ms  ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn
...
[decode] kernels=1380 per token; GPU kernel time 14.20 ms; CPU-side region wall 188.05 ms per token
    19.3%    2.746 ms  _ZN7cutlass7Kernel2I68cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8
    11.3%    1.603 ms  _ZN8internal5gemvx6kernelIii13__nv_bfloat16S2_S2_fLb0ELb1ELb1ELb0ELi6ELb0E18cublasGemvPara
...
unprofiled run: 1129.6 ms total (profiled: 1641.2 ms) -> profiler overhead 45%; per-token numbers below come from the profiled run
decode: 188.05 ms/token wall, GPU busy 14.20 ms (8%), => 173.86 ms/token is launch/CPU/Python overhead (GPU idle)
trace written to C:\Users\<you>\llm-lab\results\m13_profile_lab_trace.json (open in https://ui.perfetto.dev or chrome://tracing)
```

What the output shows:

- Prefill contains `ampere_sgemm` (fp32 GEMM) and `softmax_warp_forward<float>`. That is the eager attention path
  materialising fp32 scores (compare Lesson 8.1).
- Decode runs 1,380 kernels per token and keeps the GPU busy only 8 % of the time. The 45 % profiler overhead
  inflates that idle time, so confirm it with `nsys`.

Open the JSON trace in Perfetto to see the gaps between kernels.

### 5.2 Nsight Systems

The script wraps its regions in NVTX ranges. The commands are exactly as run here (Nsight Systems 2024.6.2):

```bash
nsys profile -t cuda,nvtx -o profile_lab python modules/13-performance-engineering/code/profile_lab.py
nsys stats --report cuda_gpu_kern_sum,nvtx_sum --format csv profile_lab.nsys-rep
```

Without admin rights, nsys printed `WARNING: CPU sampling requires administrative privileges, disabling.` CUDA and
NVTX tracing still worked. The output, trimmed:

```text
Time (%),Total Time (ns),Instances,Avg (ns),...,Name
9.8,30488834,48,635184.0,...,ampere_sgemm_128x128_nn
9.2,28513457,72,396020.2,...,ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_tn
9.1,28203771,480,58757.9,...,void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8>(T1::Params)
5.3,16517756,24,688239.8,...,"void <unnamed>::softmax_warp_forward<float, float, float, (int)10, ...
Time (%),Total Time (ns),Instances,Avg (ns),...,Style,Range
62.3,669168444,10,66916844.4,...,PushPop,:decode
37.7,404407283,2,202203641.5,...,PushPop,:prefill
```

Under nsys a decode step averaged **66.9 ms**, against 188 ms under `torch.profiler`. This is the overhead lesson in
numbers. The kernel ranking matches across both tools.

### 5.3 Nsight Compute

Nsight Compute 2025.1 is installed at `C:/Program Files/NVIDIA Corporation/Nsight Compute 2025.1.0/ncu.bat`. The
intended command was:

```bash
ncu --kernel-name regex:gemv --launch-count 5 --section MemoryWorkloadAnalysis \
    C:/Users/<you>/llm-lab/venv/Scripts/python.exe modules/13-performance-engineering/code/profile_lab.py
```

The first attempt failed because ncu needs the absolute path *with* `.exe`:

```text
==ERROR== 'C:/Users/<you>/llm-lab/venv/Scripts/python' does not exist or is not an executable. Please make sure to specify the absolute path to 'C:/Users/<you>/llm-lab/venv/Scripts/python' if the executable is not in the local directory.
```

The corrected rerun was cancelled, so **ncu output has not yet been collected on the reference machine** 🔒. Without
admin counter access, expect `ERR_NVGPUCTRPERM`. For the GEMV kernels, read "Memory Throughput" as a percentage of
peak DRAM bandwidth. It should be close to the 95 % measured in Lesson 13.1.

### 5.4 Allocator and fragmentation (`fragmentation_demo.py`)

```text
start                                        allocated       0 MiB | reserved       0 MiB | inactive-split      0 MiB | segments 0
after 24 growing allocations                 allocated    2400 MiB | reserved    2412 MiB | inactive-split     12 MiB | segments 24
after freeing every other tensor             allocated    1248 MiB | reserved    2412 MiB | inactive-split      0 MiB | segments 24
driver says 2671 MiB free of 6141; cached-but-free blocks total 1164 MiB, largest 184 MiB
after one 192 MiB allocation (no hole fits)  allocated    1440 MiB | reserved    2604 MiB | inactive-split      0 MiB | segments 25
after empty_cache()                          allocated    1248 MiB | reserved    1248 MiB | inactive-split      0 MiB | segments 12
allocator retries=0 OOMs=0
```

The cache held 1,164 MiB free, yet a 192 MiB request still needed a *new* segment, because the largest hole was
184 MiB. On a full GPU that request would OOM. Mitigations:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (Linux; not yet run on the reference machine);
- pre-allocating fixed-size buffers (static KV cache, paged blocks);
- calling `torch.cuda.empty_cache()` between phases.

## 6. Performance implications

The profilers prove the diagnosis from Lesson 13.4. HF eager decode on this GPU is overhead-bound: few GPU
milliseconds, many idle ones. Prefill is kernel-bound and contains avoidable fp32 attention. Fragmentation causes
OOMs below the nominal capacity, which matters for P6's 1.5 GiB budget.

## 7. Experiments

1. Rerun `profile_lab.py --steps 64` and check whether the GPU-busy % changes.
2. Profile the `sdpa_repeat_kv` attention from 8.1. The fp32 softmax kernel should disappear from prefill.
3. With admin rights, run the ncu command and compare GEMV DRAM throughput to the 13.1 roofline.
4. Rerun the fragmentation demo with `expandable_segments:True` on Linux.

## 8. Common mistakes

- Trusting absolute times from `torch.profiler`. Use it for *rankings* and use events or nsys for times.
- Counting `record_function` ranges as kernels.
- Profiling the first, cold iteration.
- Reading `nvidia-smi` memory as "what my tensors use". It includes the reserved cache and the CUDA context.
- Calling ncu on a whole run without `--kernel-name`/`--launch-count`, which can take hours.

## 9. Best practices

- Go timeline → top kernels → single kernel. Annotate phases with NVTX.
- Report profiler overhead next to the profile.
- Log `memory_stats()` (allocated, reserved, segments) with every OOM investigation.

## 10. Knowledge checks

1. Why did the decode step take 188 ms under torch.profiler but 67 ms under nsys? *(Per-op instrumentation
   overhead.)*
2. What in the prefill kernel list reveals the eager or math attention path? *(fp32 sgemm plus
   `softmax_warp_forward<float>`.)*
3. The cache has 1,164 MiB free, but a 192 MiB allocation grows the reservation. Why? *(The largest free block is
   184 MiB.)*
4. What does ncu need on Windows to read counters? *(Admin rights, or the counters enabled for all users.)*

## References

- PyTorch docs, `torch.profiler` and "CUDA semantics — memory management" (2.8).
- NVIDIA Nsight Systems 2024.6 User Guide (`nsys stats` reports); Nsight Compute 2025.1 CLI docs.
- NVIDIA, "ERR_NVGPUCTRPERM" developer page.

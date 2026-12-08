# Lesson 3.2 — Memory hierarchy, VRAM, bandwidth, PCIe

> **Track notes:** All scripts need an NVIDIA GPU (Linux, Windows, WSL2). Windows-specific behaviour (WDDM,
> shared GPU memory, TCC) is covered in section 3 and is the main difference you will see. **Apple:** there is no
> VRAM/PCIe split; read the unified-memory part, and use `torch.mps.current_allocated_memory()` /
> `torch.mps.driver_allocated_memory()` instead of the CUDA allocator calls. **CPU-only:** read; exercise 4 measures
> RAM bandwidth with NumPy. **Prerequisites:** Lesson 3.1. **Effort:** 2.5–3 hours.

## 1. Learning objectives

1. Describe every level of the GPU memory hierarchy (registers, shared memory/L1, L2, VRAM) with its size, rough
   latency and bandwidth, and say which LLM data lives where.
2. Explain the difference between VRAM and system RAM, and between discrete GPUs and unified memory (Apple
   Silicon; CUDA managed memory).
3. Measure device memory bandwidth (copy and read-only) and host↔device PCIe bandwidth (pinned vs pageable), and
   explain the gap to the datasheet.
4. Explain the PyTorch caching allocator: allocated vs reserved memory, `empty_cache()`, fragmentation,
   `PYTORCH_CUDA_ALLOC_CONF`, and why nvidia-smi disagrees with `torch.cuda.memory_allocated()`.
5. Recognize the Windows WDDM "shared GPU memory" spill-over that makes a model silently 10× slower, and turn it off.

## 2. Conceptual explanation

A GPU is fast only when its arithmetic units are fed. Feeding them is the job of the **memory hierarchy**: a
small amount of very fast storage close to the arithmetic, backed by larger, slower levels further away.

```
             size (reference GPU)       approx. latency     approx. bandwidth (whole chip)
registers    256 KiB per SM, 5 MiB total     ~1 cycle         >10 TB/s (operands every cycle)
shared/L1    128 KiB per SM, 2.5 MiB total   ~20–40 cycles    ~2.5 TB/s (128 B/clk/SM × 20 SMs × ~1 GHz)
L2 cache     24 MiB, shared by all SMs       ~200 cycles      several × VRAM (measured 220–335 GB/s for small buffers below)
VRAM (GDDR6) 6 GiB                           ~400–800 cycles  192 GB/s datasheet, ~165–183 GB/s measured
------------------------------------------------------------ PCIe 4.0 x8 capable (gen 3 x8 in our test)
system RAM   32 GB DDR5 (CPU side)           µs via PCIe      ~6 GB/s measured over PCIe (see below)
SSD          NVMe                            ~100 µs          ~2–7 GB/s
```

Latency and on-chip bandwidth figures are **order-of-magnitude estimates** (NVIDIA does not publish one number
for them, and they vary by access pattern); the VRAM and PCIe figures are measured in section 5.

What lives where during LLM inference:

| Data | Where it lives | Why |
|---|---|---|
| Model weights | VRAM (or RAM if offloaded) | Far too big for any cache: 0.99 GB for Qwen2.5-0.5B in BF16, 16 GB for an 8B model |
| KV cache | VRAM | Grows with context; read every decode step (Module 7) |
| Activations of the current layer | VRAM, briefly L2 | MBs per layer; transient |
| Tiles of weights/activations being multiplied | Shared memory and registers | A matmul kernel loads a tile once from VRAM and reuses it many times on-chip |
| Accumulators | Registers | FP32 partial sums inside the tensor-core loop |

### VRAM vs system RAM

**VRAM** is DRAM soldered next to the GPU on a very wide bus: 96-bit GDDR6 on the reference laptop (192 GB/s),
384-bit GDDR6X on an RTX 4090 (1,008 GB/s), 5,120-bit HBM3 on an H100 SXM (3,350 GB/s). **System RAM** is the
CPU's memory: a 128-bit dual-channel DDR5-5600 laptop has a theoretical 89.6 GB/s, shared by all CPU cores. The
GPU can only reach system RAM through **PCIe**, a serial link: PCIe 4.0 ×16 is ~32 GB/s per direction in theory,
×8 (what the reference laptop supports) is ~16 GB/s, and gen 3 ×8 (what it actually negotiated in section 5) ~7.9 GB/s. So for the GPU, a byte in system RAM is **10–30× further away** than a byte
in VRAM. Everything in lesson 3.5 (offloading) follows from that ratio.

### Unified memory

* **Apple Silicon** has no VRAM. CPU and GPU share one pool of LPDDR5/5X on a wide bus: 546 GB/s on an M4 Max
  (Apple newsroom). A 128 GB Mac can hold a 70B Q4 model that would need two or three 24 GB discrete GPUs. Two
  limits remain: bandwidth (546 GB/s is half an RTX 4090's) and how much of the RAM macOS lets the GPU *wire*
  (pin for GPU use) — by default a fraction commonly reported around 65–75% of RAM, adjustable with the
  `iogpu.wired_limit_mb` sysctl on recent macOS (community-documented; unverified here, there is no Mac in the lab).
* **CUDA managed memory** (`cudaMallocManaged`) gives one pointer valid on CPU and GPU; the driver migrates pages
  on demand. On Linux with a modern GPU, pages fault and migrate individually and you can even oversubscribe VRAM
  (slowly). On Windows the device reports `concurrentManagedAccess = 0` — verified on the reference machine:

  ```
  managedMemory 1, concurrentManagedAccess 0, pageableMemoryAccess 0     (cudaDeviceGetAttribute, RTX 1000 Ada, WDDM)
  ```

  which means no fine-grained page faulting: managed allocations are migrated wholesale around kernel launches.
  PyTorch does not use managed memory by default. Unified memory removes the *copy*, never the *bandwidth* cost.

### Windows (WDDM) specifics you must know

On Windows, consumer and laptop NVIDIA GPUs run under **WDDM** (Windows Display Driver Model): the OS's video
memory manager owns VRAM, schedules GPU work alongside the desktop compositor, and can *page* GPU allocations.
Consequences:

1. **Shared GPU memory spill-over.** Task Manager shows "Dedicated GPU memory" (VRAM) and "Shared GPU memory" (up
   to half of system RAM). Since driver 536.40, when a CUDA application exceeds VRAM the NVIDIA driver can place
   allocations in *system RAM* instead of failing with out-of-memory. The program keeps running — at PCIe speed.
   An LLM whose weights or KV cache partly spill decodes **5–20× slower with no error message**. The control is
   **NVIDIA Control Panel → Manage 3D settings → CUDA – Sysmem Fallback Policy → "Prefer No Sysmem Fallback"**
   (globally or per python.exe). With it set, you get a clean `torch.OutOfMemoryError` instead, which is what you
   want when benchmarking.
2. **TCC is not available.** NVIDIA's compute-only Windows driver mode (TCC, Tesla Compute Cluster) avoids WDDM
   overheads, but `nvidia-smi -dm 1` returns "Not Supported" on GeForce and laptop GPUs; it exists only for
   datacenter and some workstation boards. Expect slightly higher launch overhead and memory reservation on
   Windows than on Linux with the same GPU (lesson 3.3 measures launch overhead).
3. **nvidia-smi per-process memory shows "N/A"**, and the desktop (browser, IDE) consumes VRAM too — on the
   reference machine ~1 GiB is gone before you load anything (lesson 3.1's output). Budget 5 GiB, not 6.
4. **WSL2** uses the same Windows driver (GPU paravirtualization); the same VRAM budget and spill-over policy apply.

## 3. Internal mechanics

### How a kernel moves data

A tiled matmul kernel (lesson 3.1) does, for each output tile:

```
for k_tile in range(K // TK):
    load A[tile_m, k_tile] and B[k_tile, tile_n] from VRAM ──(via L2)──► shared memory   (coalesced 16-byte loads)
    __syncthreads()
    each warp: load fragments from shared memory ──► registers ──► tensor core mma ──► FP32 accumulators (registers)
write accumulators ──► VRAM
```

Each byte loaded from VRAM is reused `tile` times from shared memory and registers. That reuse is what makes
large matmuls compute-bound. In batch-1 decode the activation is a single row, so each weight byte is used
exactly once: no reuse, so the kernel can go no faster than VRAM can deliver the weights (lesson 3.4).

### Where "bandwidth" is lost

A datasheet bandwidth = bus width × data rate. 96 bits × 16 Gbps / 8 = 192 GB/s. Real kernels see less because of
DRAM refresh, read/write turnaround, row-buffer misses, and imperfect access patterns. A copy kernel
(read + write) typically achieves 80–90% of peak, a read-only reduction a bit more.

### PCIe, pinned and pageable memory

Host↔device copies are done by the GPU's **copy (DMA) engines**, which read/write physical system RAM directly.
Ordinary ("pageable") memory can be moved or swapped by the OS, so the driver first copies it into an internal
pinned staging buffer and DMAs from there; the CPU is busy during that staging. **Pinned** (page-locked) memory,
`torch.empty(..., pin_memory=True)` or `tensor.pin_memory()`, is DMA-able directly, and `copy_(..., non_blocking=True)`
from it returns immediately, letting the CPU and GPU keep working while the transfer runs. Theoretical PCIe rates
per direction: gen3 ×16 ≈ 15.8 GB/s, gen4 ×8 ≈ 15.8 GB/s, gen4 ×16 ≈ 31.5 GB/s, gen5 ×16 ≈ 63 GB/s.

### The PyTorch caching allocator

`cudaMalloc`/`cudaFree` are slow (they can synchronize the device and, under WDDM, involve the OS). PyTorch
therefore keeps a **caching allocator**:

* It requests large **segments** from the driver and carves **blocks** out of them for tensors.
* Small requests (≤ 1 MiB) are rounded up to multiples of 512 bytes and packed into 2 MiB segments (the *small
  pool*); larger requests are rounded to multiples of 2 MiB (the *large pool*).
* When a tensor is freed, its block goes back to PyTorch's cache, **not** to the driver.
* `torch.cuda.memory_allocated()` = bytes in live tensors. `torch.cuda.memory_reserved()` = bytes in segments
  PyTorch holds (allocated + cached-free). The driver (and nvidia-smi) sees reserved + the CUDA context
  (~300–500 MiB of kernels and runtime state) + cuBLAS/cuDNN workspaces.
* `torch.cuda.empty_cache()` releases cached *unused* segments back to the driver. It does **not** free memory
  held by live tensors and it does not make your program use less memory; it lets *other processes* use it.
* **Fragmentation**: free space can be split across segments in pieces none of which fits a new, larger request,
  so the allocator must `cudaMalloc` a new segment even though "enough" memory is free in total. When `cudaMalloc`
  fails, PyTorch frees all cached blocks and retries (`num_alloc_retries` in `memory_stats()`), then raises OOM.
* `PYTORCH_CUDA_ALLOC_CONF` tunes this: `expandable_segments:True` (segments that grow in place via virtual
  memory mapping, greatly reducing fragmentation with varying sizes — e.g. growing KV caches),
  `max_split_size_mb:N` (do not split blocks larger than N MiB), `garbage_collection_threshold:0.x`. **On Windows,
  `expandable_segments` is not supported**: torch 2.8 prints `UserWarning: expandable_segments not supported on
  this platform` and ignores it (verified on the reference machine).

## 4. Mathematics

**Datasheet bandwidth:** `B = bus_width_bits × data_rate_Gbps / 8` GB/s.

| GPU | Bus | Data rate | B |
|---|---|---|---|
| RTX 1000 Ada Laptop | 96-bit GDDR6 | 16 Gbps | 96 × 16 / 8 = **192 GB/s** |
| RTX 4060 Ti 16GB | 128-bit GDDR6 | 18 Gbps | **288 GB/s** |
| RTX 4090 | 384-bit GDDR6X | 21 Gbps | **1,008 GB/s** |
| RTX 5090 | 512-bit GDDR7 | 28 Gbps | **1,792 GB/s** |

**Copy-kernel accounting:** copying N bytes reads N and writes N, so `B_measured = 2N / t`. A read-only
reduction counts `N / t`.

**Transfer time:** `t = bytes / B`. Loading Qwen2.5-0.5B's 0.99 GB of BF16 weights over the measured 6 GB/s PCIe
link takes ≥ 0.165 s; reading them once from VRAM at 180 GB/s takes 5.5 ms — 30× faster. Loading an 8B BF16
model (16 GB) over PCIe gen4 ×16 (~25 GB/s achieved) takes ≥ 0.64 s, and from a 3 GB/s SSD at least 5.3 s.

**Arithmetic intensity preview (lesson 3.4):** a kernel that performs F FLOPs while moving M bytes has
intensity `I = F / M`. It is memory-bound when `I < peak_FLOPS / B`. For the reference GPU, 18 TFLOPS / 180 GB/s
= 100 FLOPs per byte.

## 5. Practical implementation

### 5.1 Device bandwidth: [`code/bandwidth_bench.py`](code/bandwidth_bench.py)

```bash
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/bandwidth_bench.py
```

**Output on the reference machine:**

```
GPU: NVIDIA RTX 1000 Ada Generation Laptop GPU, L2 = 24 MiB, datasheet 192.0 GB/s

 size MiB  copy GB/s  %sheet  read GB/s  %sheet
        1      127.2     66%       35.4     18%
        4      335.9    175%       78.1     41%
       16      173.6     90%      220.7    115%
       64      164.8     86%      177.0     92%
      256      165.6     86%      179.5     94%
     1024      165.5     86%      182.7     95%
```

Reading it:

* **Large buffers (≥ 64 MiB) are the truth:** ~165 GB/s copy (86% of datasheet) and ~180 GB/s read-only (94%).
  The read-only number is what decode sees, because decode only *reads* weights. (The lab's `llmlab.hardware.measure_bandwidth_gbs()`
  helper measured ~134 GB/s on an earlier run at a different clock state; bandwidth also varies with
  power state on a laptop, so always measure next to your experiment.)
* **4 and 16 MiB "beat" the datasheet** (336 GB/s copy, 221 GB/s read): those buffers fit in the 24 MiB L2, so
  repeated iterations hit on-chip cache, not VRAM. Benchmarks with small working sets measure caches.
* **1 MiB is slow** because each kernel moves so little data that the fixed launch cost (~17 µs on this machine, lesson 3.3)
  dominates: 1 MiB / 35 GB/s = 30 µs per read kernel, most of it overhead.

### 5.2 PCIe: [`code/pcie_bench.py`](code/pcie_bench.py)

```bash
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/pcie_bench.py
```

**Output on the reference machine (256 MiB transfers):**

```
Transfer of 256 MiB, GB/s (1e9 bytes/s):
  h2d_pageable      5.9 GB/s
  h2d_pinned        6.0 GB/s
  d2h_pageable      6.4 GB/s
  d2h_pinned        6.6 GB/s

non_blocking pinned copy: call returned after 0.25 ms, transfer finished after 44.71 ms

Streaming 1.0 GB of offloaded weights per token at the pinned H2D rate: 166 ms/token -> at most 6.0 tok/s
```

A second run (512 MiB, same numbers) also queried the link right after the transfers:

```
PCIe link right after the test (gen, width, max gen, max width): 3, 8, 4, 8
```

The GPU supports PCIe 4.0 ×8 (≈ 15.8 GB/s per direction) but the link was running at **gen 3 ×8 (≈ 7.9 GB/s)**
during the test — laptop power management (or the platform's slot wiring) kept it at gen 3. 6.0 GB/s is 76% of
the gen 3 ×8 theoretical rate, a normal efficiency for PCIe after protocol overhead. Check your own link with
`nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv` *while* a transfer runs.

Reading it:

* **6 GB/s, against 192 GB/s for VRAM: a 30× gap.** This one ratio explains why offloaded layers are so slow (lesson 3.5).
* **Pinned ≈ pageable here.** On many Linux desktops pinned is 1.5–2× faster than pageable. On this machine the
  link itself is the bottleneck, so the extra staging copy (which runs at CPU memory speed, 10× faster than the
  link) is hidden. Pinned memory still matters for the *second* reason: the non-blocking copy returned in
  0.25 ms while the 268 MB transfer took 44.7 ms — the CPU was free for 44 ms to do other work (prepare the next
  batch, run the tokenizer). With pageable memory `non_blocking=True` silently behaves synchronously.

### 5.3 The caching allocator: [`code/allocator_demo.py`](code/allocator_demo.py)

```bash
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/allocator_demo.py
```

**Output on the reference machine:**

```
PYTORCH_CUDA_ALLOC_CONF = None
columns: MiB; 'driver+' = growth of used memory seen by the driver since start; smi = nvidia-smi used

start (context exists)                               alloc      0.0  reserved      0.0  segments    0  driver+      0.0  smi 243
1 float32 (4 B requested -> 512 B block, 2 MiB segment) alloc      0.0  reserved      2.0  segments    1  driver+      2.0  smi 245
+10 x 400 KB tensors (small pool, packed in 2 MiB)   alloc      3.8  reserved      4.0  segments    2  driver+      4.0  smi 247
+1 GiB tensor                                        alloc   1024.0  reserved   1028.0  segments    3  driver+   1028.0  smi 1271
del 1 GiB tensor (cached, not returned)              alloc      0.0  reserved   1028.0  segments    3  driver+   1028.0  smi 1271
empty_cache()                                        alloc      0.0  reserved      0.0  segments    0  driver+      0.0  smi 243
+16 x 64 MiB blocks                                  alloc   1024.0  reserved   1024.0  segments   16  driver+   1024.0  smi 1267
freed every other block (holes of block size)        alloc    512.0  reserved   1024.0  segments   16  driver+   1024.0  smi 1267
+1 x 128 MiB: no hole fits -> new segment            alloc    640.0  reserved   1152.0  segments   17  driver+   1152.0  smi 1395

inactive_split_bytes (free bytes trapped inside segments): 0.0 MiB
reserved - allocated (cache, includes fragmentation): 512.0 MiB
cleanup + empty_cache()                              alloc      0.0  reserved      0.0  segments    0  driver+      0.0  smi 243
```

What happened:

* A 4-byte tensor reserved a whole 2 MiB segment; ten 400 KB tensors fit into two 2 MiB small-pool segments.
* After `del` of the 1 GiB tensor, `memory_allocated` dropped to 0 but `reserved`, the driver and nvidia-smi still
  show 1,028 MiB. **This is the #1 source of "PyTorch leaks memory" reports: it does not leak, it caches.**
* **Fragmentation:** with eight free 64 MiB holes (512 MiB free in total), a 128 MiB request did not fit in any
  hole, so a new segment was created: reserved grew to 1,152 MiB while only 640 MiB was in use. On a 6 GiB GPU,
  this pattern — common when KV caches or batch shapes vary — is how you OOM with "1.2 GiB reserved but
  unallocated". Mitigations: allocate fixed maximum shapes once (static KV cache, Module 7), `empty_cache()`
  between phases, and on Linux `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Run with the variable on Windows to see it ignored:

```
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True      (cmd)   /   $env:PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"  (PowerShell)
...UserWarning: expandable_segments not supported on this platform
```

## 6. Performance implications

* **Decode speed is set by the bottom of the hierarchy that holds the weights.** VRAM at ~180 GB/s →
  Qwen2.5-0.5B (0.99 GB BF16) ≤ 182 tok/s. If the weights were behind the 6 GB/s PCIe link, ≤ 6 tok/s. If the
  Windows driver spills 20% of an 8B model to shared memory, every token reads that 20% at PCIe speed:
  t = 0.8 × 16 GB / 180 GB/s + 0.2 × 16 GB / 6 GB/s = 0.071 + 0.53 = 0.60 s/token instead of 0.089 s — **6.8×
  slower**, with no error.
* **Caches help small models and short contexts.** Anything under 24 MiB (a layer's activations at short
  context, small KV caches) can stay in L2 between kernels; weights of real LLMs never do.
* **Allocator overhead is real VRAM.** Budget the CUDA context (~0.3–0.5 GiB), the cuBLAS workspace, and 5–15%
  fragmentation on top of tensor bytes (Module 6 calibrates this).
* **Pinned memory costs RAM.** Pinned pages cannot be swapped; pinning many GB on a 32 GB machine with 4–5 GiB
  free (the lab machine's situation) can make the whole system page heavily.

## 7. Experiments

1. **Find the L2 cliff.** Run `bandwidth_bench.py --sizes-mib 2,8,12,16,20,24,32,48` and plot read GB/s vs size.
   Predict: above ~24 MiB (L2 size) the number falls to VRAM bandwidth.
2. **Pinned vs pageable at small sizes.** Run `pcie_bench.py --size-mib 4` and `--size-mib 1024`. Small transfers
   are dominated by per-transfer latency (~10 µs); record where pinned starts to beat pageable on your machine.
3. **Trigger and observe the WDDM spill-over (Windows only, harmless).** With the Sysmem Fallback Policy at
   "Driver default", allocate tensors in a loop until past VRAM (`x.append(torch.empty(256*2**20, dtype=torch.uint8, device="cuda"))`)
   while watching Task Manager → Performance → GPU → "Shared GPU memory". Then time a `.sum()` over the tensors
   in VRAM vs the spilled ones. Repeat with "Prefer No Sysmem Fallback": you should get an OOM instead.
   (Close other GPU programs first; do not do this while someone else's benchmark is running.)
4. **CPU RAM bandwidth.** `python -c "import numpy as np, time; a=np.ones(2**28, np.float32); a.sum(); t=time.perf_counter(); [a.sum() for _ in range(5)]; print(5*a.nbytes/(time.perf_counter()-t)/1e9,'GB/s')"` —
   single-threaded NumPy will reach only part of the RAM bandwidth; compare with the GPU's 180 GB/s.
5. **Allocator and fragmentation.** Change `--block-mib` in `allocator_demo.py` to 8 (below the 10 MiB threshold
   where blocks may be split from shared segments) and observe `inactive_split_bytes`.

## 8. Common mistakes

* **Believing nvidia-smi is "your" memory.** It includes the CUDA context, the allocator cache, other processes,
  and on Windows the desktop. Use `memory_allocated` for tensors, `memory_reserved` for PyTorch's footprint,
  `mem_get_info` for what is left.
* **Calling `torch.cuda.empty_cache()` to "fix" an OOM inside a loop.** It does not reduce live tensors and makes
  the next allocation slower. Fix the peak (smaller batch/context, free references, `del` + `gc.collect()` for
  cycles) instead.
* **Benchmarking bandwidth with small buffers** and reporting L2 speed as VRAM speed.
* **Using `non_blocking=True` with pageable memory** and expecting overlap. It is synchronous then.
* **Leaving Windows' Sysmem Fallback on while benchmarking** and reporting a mysterious 5× slowdown at long context.
* **Setting `expandable_segments` on Windows** and assuming it is active.

## 9. Best practices

* Keep **all** weights and KV cache in VRAM whenever possible; it is the single biggest speed factor locally.
* On Windows set **Prefer No Sysmem Fallback** for python.exe and llama.cpp/Ollama binaries you benchmark, and
  keep ~0.5–1 GiB of VRAM headroom for the desktop.
* Pin memory for data you transfer repeatedly (offloaded weights, DataLoader batches: `pin_memory=True`), not for
  everything.
* Log `torch.cuda.max_memory_allocated()` *and* `max_memory_reserved()` for every experiment (`llmlab.measure.cuda_memory()` does).
* Use `torch.cuda.memory_summary()` or `torch.cuda.memory._record_memory_history()` + the
  [memory visualizer](https://pytorch.org/memory_viz) when you OOM unexpectedly.

## 10. Knowledge checks

1. Order registers, L2, shared memory and VRAM by size and by bandwidth on the reference GPU.
2. Why does a 4 MiB copy benchmark report 336 GB/s on a 192 GB/s GPU?
3. `memory_allocated` = 3.1 GiB, `memory_reserved` = 4.4 GiB, nvidia-smi shows 5.2 GiB. Account for each gap.
4. A model decodes at 40 tok/s with a 2K context and at 6 tok/s with an 8K context on Windows, and the larger
   context still "fits". What is the likely cause and how do you confirm it?
5. Compute the datasheet bandwidth of a 256-bit GDDR6X card at 22.4 Gbps (the RTX 4080).
6. Why does pinned memory make `non_blocking=True` meaningful?
7. *Implementation:* write a function `vram_report()` that returns allocated, reserved, cached-free and
   "other" (driver used − reserved) in GiB using only `torch.cuda` calls.

<details>
<summary>Answers</summary>

1. Size: shared/L1 (20 × 128 KiB = 2.5 MiB) < registers (20 × 256 KiB = 5 MiB) < L2 (24 MiB) < VRAM (6 GiB).
   Bandwidth: registers > shared memory > L2 > VRAM. The register file is the largest *on-SM* store, which
   surprises most people.
2. The 4 MiB buffers fit in the 24 MiB L2; repeated copies are served from cache, not GDDR6.
3. 1.3 GiB = cached-free blocks + fragmentation inside PyTorch's segments; 0.8 GiB = CUDA context, cuBLAS
   workspace, other processes / desktop (on Windows), outside PyTorch.
4. WDDM sysmem fallback spilled part of the KV cache or weights to shared GPU memory; Task Manager's "Shared GPU
   memory" rises, and setting "Prefer No Sysmem Fallback" turns the slowdown into an OOM.
5. 256 × 22.4 / 8 = 716.8 GB/s (matches the Ada whitepaper).
6. The DMA engine can read page-locked memory directly, so the copy is queued and the call returns; for pageable
   memory the driver must stage through a pinned buffer synchronously.
7. ```python
   def vram_report(d=0):
       G = 2**30
       free, total = torch.cuda.mem_get_info(d)
       a, r = torch.cuda.memory_allocated(d), torch.cuda.memory_reserved(d)
       return {"allocated": a / G, "reserved": r / G, "cached_free": (r - a) / G,
               "other": (total - free - r) / G, "free": free / G}
   ```
</details>

## References

* PyTorch docs, *CUDA semantics — memory management, `PYTORCH_CUDA_ALLOC_CONF`, pinned memory*:
  https://pytorch.org/docs/stable/notes/cuda.html
* PyTorch docs, *Understanding CUDA memory usage* (memory snapshots/visualizer): https://pytorch.org/docs/stable/torch_cuda_memory.html
* NVIDIA, *CUDA C++ Programming Guide — Unified Memory Programming*: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
* NVIDIA, *CUDA C++ Best Practices Guide — pinned memory, coalesced access*: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
* NVIDIA, *Ada GPU Architecture whitepaper* (RTX 4090/4080 memory specifications):
  https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf
* Apple Newsroom, *Apple introduces M4 Pro and M4 Max* (546 GB/s): https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/
* Sysmem Fallback Policy (driver 536.40+), PyTorch forum write-up citing NVIDIA's support article:
  https://discuss.pytorch.org/t/documented-fix-slow-execution-pytorch-using-gpu-shared-memory/218909
* NVIDIA Developer Forums, TCC not supported on laptop GPUs: https://forums.developer.nvidia.com/t/enable-tcc-mode-in-laptop-rtx-a5000/289208

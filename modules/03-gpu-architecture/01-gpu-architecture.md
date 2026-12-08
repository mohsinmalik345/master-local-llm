# Lesson 3.1 — GPU architecture

> **Track notes:** The script runs on any NVIDIA GPU (Linux, Windows, WSL2). Apple Silicon has no SMs or warps in
> CUDA's sense; its GPU cores and "SIMD groups" (32 threads) play the same role, and section 3 notes the mapping.
> CPU-only learners can read everything and run nothing; the ideas still apply to section 6 of every later lesson.
> **Prerequisites:** M02 (you should know that a transformer layer is mostly matrix multiplications).
> **Effort:** 2–2.5 hours.

## 1. Learning objectives

After this lesson you can:

1. Explain why a GPU, not a CPU, is the natural machine for LLM inference, in terms of parallelism and memory bandwidth.
2. Name the parts of an NVIDIA GPU (GPC, TPC, SM, sub-partition, CUDA core, tensor core, warp scheduler, register
   file, shared memory/L1, L2) and say what each one does when a matrix multiplication runs.
3. Explain threads, warps, thread blocks and grids, SIMT execution, warp divergence, occupancy and latency hiding.
4. Compute a GPU's theoretical peak FLOPS from SM count, per-SM throughput and clock, and explain why the
   number on the box is rarely reached.
5. Read a compute capability (e.g. 8.9) and know which data types its tensor cores support.
6. Inspect your own GPU's properties from Python and interpret every field.

## 2. Conceptual explanation

### Two ways to build a processor

A **CPU** core is built to finish *one* instruction stream as fast as possible. Most of its silicon goes into
things that reduce *latency* (the time one operation takes): big caches, branch predictors, out-of-order
execution. A laptop CPU like the reference machine's Core Ultra 7 165H has 16 cores.

A **GPU** is built to finish *a huge number of independent operations* per second — it optimizes *throughput*.
Its silicon goes into thousands of simple arithmetic units and a very wide memory bus. Each unit is slow and
dumb by CPU standards, but there are thousands of them, and the GPU hides the long wait for memory by keeping
tens of thousands of threads in flight and switching between them for free.

LLM inference is overwhelmingly **matrix multiplication** (Module 2: Q/K/V/O projections, the gate/up/down MLP
projections, the LM head). A matrix multiplication of a 1×4096 activation by a 4096×4096 weight is 16.7 million
multiply-adds that are completely independent of one another until the final sums. That is exactly the
workload a throughput machine wants.

There is a second reason that matters even more for local inference: **memory bandwidth**, the number of bytes
per second the processor can read from its main memory. Generating one token requires reading every weight of
the model once (lesson 3.4 proves this). The reference GPU reads its 6 GiB of GDDR6 at a datasheet 192 GB/s; the
CPU reads its DDR5 system RAM at roughly 60–90 GB/s on a laptop. A datacenter H100 reads its HBM3 at 3,350 GB/s.
Bandwidth, more than arithmetic, decides how fast a model talks.

### Vocabulary you need first

| Term | Meaning |
|---|---|
| **FLOP** | One floating-point operation (an add or a multiply). A fused multiply-add (FMA, `a*b+c`) counts as 2 FLOPs. |
| **FLOPS / TFLOPS** | FLOPs per second; 1 TFLOPS = 10¹² FLOPs per second. "TOPS" is the same for integer ops. |
| **Kernel** | A function that runs on the GPU, launched by the CPU. `a @ b` in PyTorch launches one (or a few) kernels. |
| **Thread** | One instance of a kernel's code, with its own registers and its own index (which element it works on). |
| **Warp** | 32 threads that execute the same instruction at the same time on NVIDIA GPUs (the scheduling unit). |
| **Thread block (CTA)** | A group of up to 1,024 threads that run on one SM and can share fast on-chip memory. |
| **Grid** | All the blocks of one kernel launch. |
| **SM (streaming multiprocessor)** | The GPU's "core": it runs blocks, holds their registers and shared memory, and contains the arithmetic units. |
| **CUDA core** | NVIDIA's name for one FP32 arithmetic lane inside an SM. It is not a core in the CPU sense. |
| **Tensor core** | A unit inside an SM that computes a small matrix multiply-accumulate (e.g. a 16×8×16 tile) per instruction. |
| **VRAM** | The GPU's own DRAM (GDDR6/GDDR6X/GDDR7 on consumer cards, HBM on datacenter cards). |
| **Compute capability (cc)** | NVIDIA's version number for an SM design (8.9 = Ada Lovelace). It determines which instructions and data types exist. |

## 3. Internal mechanics

### The hierarchy of an NVIDIA GPU

```
GPU chip (e.g. AD107 in the RTX 1000 Ada Laptop, AD102 in the RTX 4090)
├── GPCs  (Graphics Processing Clusters)  ── each holds several TPCs
│   └── TPCs (Texture Processing Clusters) ── 2 SMs each
│       └── SM  (Streaming Multiprocessor)  ── 20 on the reference GPU, 128 on an RTX 4090
│           ├── 4 sub-partitions (SMSPs), each with:
│           │     ├── 1 warp scheduler + dispatch unit (issues 1 warp-instruction per clock)
│           │     ├── 16,384 × 32-bit registers  (64 KiB)
│           │     ├── 32 FP32 lanes ("CUDA cores")  (Ada: 16 FP32-only + 16 FP32/INT32)
│           │     ├── 1 tensor core (4th generation on Ada)
│           │     └── load/store units, special-function unit (exp, rsqrt, sin...)
│           ├── 128 KiB L1 data cache / shared memory (split is configurable; up to 100 KiB shared on cc 8.9)
│           └── texture units, RT core (graphics only)
├── L2 cache (shared by all SMs)             ── 24 MiB on the reference GPU, 72 MiB on an RTX 4090
└── memory controllers ── VRAM (GDDR6, 96-bit bus on the reference GPU; 384-bit GDDR6X on an RTX 4090)
```

The Ada whitepaper describes each Ada SM as 128 CUDA cores, four fourth-generation tensor cores, a 256 KB
register file and 128 KB of L1/shared memory ([Ada whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf)).
The reference GPU has 20 such SMs: 20 × 128 = 2,560 CUDA cores and 20 × 4 = 80 tensor cores, matching NVIDIA's
listing for the RTX 1000 Ada Laptop GPU.

### From `a @ b` to transistors

When PyTorch executes `y = x @ W` on the GPU:

1. **The CPU launches a kernel.** PyTorch calls cuBLAS, which picks a pre-compiled matrix-multiply kernel for
   the shapes and dtype, and the CUDA driver puts a *launch command* in a queue (a *stream*). This costs a few
   microseconds of CPU time and returns immediately (lesson 3.3 measures it).
2. **The grid is split into blocks.** The output matrix is cut into tiles (for example 128×128). Each tile is
   one thread block. A 4096×4096 output has (4096/128)² = 1,024 blocks.
3. **Blocks are distributed to SMs.** The hardware block scheduler places blocks on SMs as long as an SM has
   enough free registers, shared memory and warp slots. With 20 SMs and 1,024 blocks, each SM processes about 51
   blocks one after another (several at a time if resources allow). A *wave* is one round of blocks across all SMs.
4. **Inside a block, warps run.** A 256-thread block is 8 warps. Each warp loads tiles of `x` and `W` from VRAM
   (through L2) into shared memory, then each warp issues tensor-core instructions (`mma`) that multiply
   16×16-ish tiles held in registers, accumulating into registers.
5. **The epilogue writes results.** When the K loop is done, the accumulators (FP32) are converted to the output
   dtype and written back to VRAM.

### SIMT, warps and divergence

NVIDIA calls its model **SIMT** (single instruction, multiple threads): the 32 threads of a warp share one
instruction stream. If the code has `if (x > 0) A else B` and some threads take A while others take B, the warp
runs A with the B-threads masked off, then B with the A-threads masked off — **warp divergence**, which halves
throughput for that region. LLM kernels have almost no data-dependent branches, so divergence is rarely the
problem in inference; memory access patterns and occupancy are.

**Coalescing.** When the 32 threads of a warp load 32 consecutive 4-byte values, the hardware merges them into a
few 32-byte *sectors* of one 128-byte line: one memory transaction serves the whole warp. If the threads load
values that are far apart (a strided or transposed access), each needs its own transaction, and effective
bandwidth can drop by 8–32×. This is why tensor layout (lesson 3.3) matters.

### Latency hiding and occupancy

A load from VRAM takes roughly 400–800 clock cycles to return (order of magnitude; exact values vary by chip and
are not published as a single figure). The SM does not stall; each sub-partition's scheduler simply issues an
instruction from *another* resident warp that is ready. To hide a long latency you need many warps resident.

**Occupancy** = resident warps / maximum resident warps per SM. On cc 8.9 the maximum is 48 warps (1,536
threads) per SM — the script below reads it from the device. What limits residency:

* **Registers.** 65,536 per SM. A kernel using 128 registers per thread can keep 65,536 / 128 = 512 threads
  = 16 warps → occupancy 16/48 = 33%.
* **Shared memory.** Up to 100 KiB per SM on cc 8.9. A block that needs 48 KiB lets only 2 blocks reside.
* **Block and warp slots.** At most 24 blocks and 48 warps per SM on cc 8.9.

High occupancy is not a goal in itself: a well-written matmul kernel deliberately uses many registers per thread
(big tiles, more reuse) at 25–50% occupancy and still saturates the tensor cores. Occupancy matters most for
memory-bound kernels (element-wise ops, normalization, decode-time GEMV), which need many loads in flight.

### Tensor cores

A **tensor core** executes a warp-wide matrix multiply-accumulate `D = A × B + C` on small tiles in one
instruction. For FP16 inputs on Ampere/Ada, a typical warp-level shape is m16n8k16: A is 16×16, B is 16×8,
C/D are 16×8. That single instruction performs 16 × 8 × 16 = 2,048 multiply-adds (4,096 FLOPs). The inputs are
low precision (FP16/BF16/FP8/INT8); the accumulator C/D is usually FP32 (or INT32 for integer inputs).

| Generation | Architecture (cc) | New input types added | Notes |
|---|---|---|---|
| 1st | Volta (7.0) | FP16 | V100 |
| 2nd | Turing (7.5) | INT8, INT4, INT1 | RTX 20xx, T4 |
| 3rd | Ampere (8.0, 8.6) | TF32, BF16, FP64 (A100), 2:4 structured sparsity | A100, RTX 30xx |
| 4th | Ada (8.9) | FP8 (E4M3, E5M2) | RTX 40xx, L4, L40S, RTX Ada pro cards |
| 4th | Hopper (9.0) | FP8 + Transformer Engine, warpgroup MMA (`wgmma`) | H100, H200 |
| 5th | Blackwell (10.x, 12.x) | FP6, FP4, microscaled MX formats, NVFP4 | B200, RTX 50xx |

(Sources: the Ada and Hopper architecture documents in the references; FP4/NVFP4 on Blackwell per NVIDIA's NVFP4
blog. Module 4 explains every format.)

**What runs where in an LLM:**

| Operation | Unit | Usually limited by |
|---|---|---|
| Q/K/V/O, gate/up/down, LM head matmuls | Tensor cores | Compute (prefill) or memory bandwidth (decode) |
| Attention score/value matmuls | Tensor cores (FlashAttention/SDPA) | Compute (prefill), KV-cache bandwidth (decode) |
| RMSNorm, residual add, RoPE, SiLU, softmax | CUDA cores + SFUs | Memory bandwidth |
| Sampling (top-k/top-p, argmax) | CUDA cores | Launch overhead + bandwidth (tiny) |

### Clocks and power

The SM clock is not fixed. NVIDIA GPU Boost raises it until a power, temperature or voltage limit is hit. The
reference laptop GPU reports a maximum SM clock of 3,105 MHz, but under a sustained matmul at its ~25–30 W limit
nvidia-smi sampled it near **1,000 MHz** (lesson 3.3 measures this). A desktop RTX 4090 sustains ~2.5 GHz at
450 W. Same architecture, very different delivered FLOPS: **clock × SMs × per-SM rate** is what you get, and the
clock depends on the power budget.

### Apple Silicon mapping

Apple GPUs have "GPU cores" (roughly an SM), each running SIMD-groups of 32 threads (roughly a warp), with
threadgroup memory (roughly shared memory). There are no separate tensor cores on M1–M4 class chips; matrix work
runs on the GPU ALUs (and the separate Neural Engine, which PyTorch/MLX LLM inference generally does not use). The
memory is unified with the CPU (lesson 3.2).

## 4. Mathematics

### Peak throughput

Let:

* `N_SM` = number of SMs,
* `r` = operations per clock per SM for the data type (an FMA counts as 2 FLOPs),
* `f` = SM clock in Hz.

Then **peak = N_SM × r × f**.

**Worked example 1 — RTX 4090, FP32 on CUDA cores.** 128 SMs × 128 lanes × 2 FLOPs/FMA × 2.52 GHz
= 82.6 TFLOPS, exactly the whitepaper's "Peak FP32 TFLOPS" (82.6). 

**Worked example 2 — RTX 4090, FP16 tensor cores with FP32 accumulate.** The whitepaper lists 165.2 TFLOPS dense.
Solve for r: 165.2×10¹² / (128 × 2.52×10⁹) = **512 FLOPs per clock per SM** (= 128 per tensor core). With FP16
accumulate it lists 330.3 TFLOPS → 1,024 per clock per SM. GeForce Ada cards run FP16-with-FP32-accumulate at
half the FP16-accumulate rate — a product-segmentation choice, not a physics limit. PyTorch's FP16/BF16 matmuls
accumulate in FP32, so 165.2 is the number that applies to PyTorch on a 4090.

**Worked example 3 — the reference GPU, FP32.** 2,560 CUDA cores × 2 × f. At the 3,105 MHz maximum clock that
is 15.9 TFLOPS; at the ~1 GHz sustained under the 30 W limit it is ~5.1 TFLOPS. Lesson 3.3 measures 2.7 TFLOPS
for a 4096³ FP32 matmul — about half of the clock-adjusted peak, which is typical for SGEMM on a power-limited
laptop part.

### Occupancy

`warps_resident = min( 48, floor(65536 / (regs_per_thread × 32)), blocks_by_smem × warps_per_block, 24 × warps_per_block )`

Example: a kernel with 96 registers/thread and 256-thread blocks using 32 KiB shared memory each:

* registers: 65,536 / (96 × 32) = 21.3 → 21 warps → 2 whole blocks of 8 warps (16 warps)
* shared memory: 100 KiB / 32 KiB = 3 blocks (24 warps)
* → 2 blocks, 16 warps, occupancy 16/48 = 33%.

### Little's law: how many bytes must be in flight

To sustain bandwidth B with memory latency L, the GPU needs `B × L` bytes requested-but-not-yet-returned at all
times. With B = 192 GB/s and L ≈ 600 ns (assumed, order of magnitude), that is 192×10⁹ × 600×10⁻⁹ ≈ 115 KB in
flight across 20 SMs ≈ 5.8 KB per SM — for example 45 warps each with one 128-byte load outstanding. This is why
memory-bound kernels need either high occupancy or each thread issuing several independent loads (vectorized
16-byte loads, unrolled loops).

## 5. Practical implementation

[`code/gpu_inspect.py`](code/gpu_inspect.py) prints the device properties, the driver's view of memory, the PyTorch
allocator's view after a 256 MiB allocation, and nvidia-smi's view.

```bash
# from the course root
python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/gpu_inspect.py
```

**Output on the reference machine** (RTX 1000 Ada Laptop, torch 2.8.0+cu128, Windows 11 WDDM):

```
== Device properties (torch.cuda.get_device_properties) ==
  name                                     NVIDIA RTX 1000 Ada Generation Laptop GPU
  compute capability                       8.9 (Ada Lovelace)
  SMs (multi_processor_count)              20
  warp size                                32
  max threads per SM                       1536
  max resident warps per SM                48
  32-bit registers per SM                  65536
  register file per SM (KiB)               256
  shared memory per SM (KiB)               100
  shared memory per block, opt-in (KiB)    99
  L2 cache (MiB)                           24.0
  total memory (MiB)                       6140
  integrated (shares system RAM)           0
  total registers on chip (MiB)            5.00

== Driver view: torch.cuda.mem_get_info (whole GPU, all processes) ==
  free     5083 MiB   total     6141 MiB   used     1058 MiB

== After allocating one 256 MiB tensor ==
  memory_allocated      256.0 MiB  (bytes in live tensors)
  memory_reserved       256.0 MiB  (bytes the caching allocator holds)
  driver 'used' grew    256.0 MiB  (first CUDA use also creates the context)
  stats['num_alloc_retries'] = 0
  stats['num_ooms'] = 0
  stats['allocation.all.current'] = 1
  stats['segment.all.current'] = 1
  stats['active_bytes.all.peak'] = 268435456
  stats['inactive_split_bytes.all.current'] = 0

  after del: allocated 0.0 MiB, reserved 256.0 MiB  <- the cache keeps the block
  after empty_cache: reserved 0.0 MiB

== nvidia-smi ==
name, driver_model.current, memory.total [MiB], memory.used [MiB], utilization.gpu [%], clocks.current.sm [MHz], clocks.max.sm [MHz], clocks.current.memory [MHz], clocks.max.memory [MHz], pcie.link.gen.current, pcie.link.gen.max, pcie.link.width.current, power.draw [W], temperature.gpu
NVIDIA RTX 1000 Ada Generation Laptop GPU, WDDM, 6141 MiB, 231 MiB, 0 %, 210 MHz, 3105 MHz, 405 MHz, 8001 MHz, 3, 4, 8, 2.21 W, 61
```

How to read it:

* **20 SMs × 48 warps × 32 threads = 30,720 threads** can be resident at once. A kernel with fewer than ~20 blocks
  leaves SMs idle — the reason batch-1 decode kernels, which have little parallel work, under-use big GPUs.
* **Register file 256 KiB/SM, 5 MiB total** — smaller than the 24 MiB L2 but far faster; the
  registers are the fastest memory on the chip (lesson 3.2).
* **L2 24 MiB.** Anything smaller than this can stay on-chip between kernels; lesson 3.2 shows small benchmarks
  "beating" VRAM bandwidth because of it.
* **The driver says 1,058 MiB used before our tensor, nvidia-smi says 231 MiB.** On Windows (WDDM) the two
  tools answer different questions: `cudaMemGetInfo` reports what *this process* can still get from its WDDM
  memory budget (it accounts for the CUDA context and memory the OS reserves), while nvidia-smi's "used" is a
  device-wide counter that WDDM does not attribute per process (the process list shows "N/A"). Treat
  `mem_get_info` as the number that predicts *your* out-of-memory point. On Linux they agree closely.
* **PCIe gen 3 current, gen 4 max.** The link drops to a lower generation when idle to save power and goes back up
  under load.
* **Memory clock 8,001 MHz.** GDDR6 transfers 2 bits per clock per pin relative to this reported clock (16 Gbps
  effective); 16 Gbps × 96 pins / 8 = **192 GB/s**, the datasheet bandwidth.

## 6. Performance implications

* **SM count scales everything.** Same architecture, same clock: an RTX 4090 (128 SMs) has 6.4× the per-clock
  compute of the reference GPU (20 SMs). With the clock difference (2.5 vs ~1 GHz under load) the gap in
  delivered tensor throughput is roughly an order of magnitude.
* **Tensor cores are where the FLOPS are.** On the reference GPU, lesson 3.3 measures 2.7 TFLOPS FP32 (CUDA
  cores) vs 18 TFLOPS BF16 (tensor cores) vs 38 TFLOPS FP8: 6.5× and 14× more. A model running in FP32 throws
  most of the GPU away.
* **Small kernels cannot fill the GPU.** Decode at batch 1 multiplies a 1×896 vector by an 896×4864 matrix: the
  work is a few million FMAs, done in microseconds, and the kernel is bound by reading the weight (memory) and
  by the launch overhead, not by SMs or tensor cores (lessons 3.3 and 3.4).
* **Power limits matter on laptops.** The measured SM clock under load (~1 GHz) is one third of the maximum boost
  clock; a desktop card with the same chip but a higher power limit would be roughly 2–3× faster on compute-bound
  work, while bandwidth-bound decode changes much less (memory clock is not power-throttled as hard).

## 7. Experiments

1. **Run `gpu_inspect.py` and fill in the table** below for your GPU. Predict, then compute, total resident
   threads and total register file size.

   | Field | Your GPU | Reference GPU |
   |---|---|---|
   | cc / architecture | | 8.9 / Ada |
   | SMs | | 20 |
   | max resident threads | | 30,720 |
   | L2 | | 24 MiB |
   | VRAM, bus width, bandwidth | | 6 GiB, 96-bit, 192 GB/s |

2. **Watch the clock.** In one terminal run `nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv -lms 500`;
   in another run `matmul_tflops.py` (lesson 3.3). Record the SM clock at idle, at the start of the run and
   after 30 s. On a laptop, plug/unplug the charger and repeat: battery mode usually lowers the power limit.
3. **Occupancy by hand.** For a kernel using 64 registers/thread, 128-thread blocks and 16 KiB shared memory per
   block on cc 8.9, compute the resident blocks and the occupancy. Then do it for 255 registers/thread.

## 8. Common mistakes

* **Counting "CUDA cores" as cores.** 2,560 CUDA cores are 20 SMs with 128 FP32 lanes each. They execute in
  lock-step groups of 32; they cannot each run independent code like CPU cores.
* **Comparing TFLOPS across marketing pages without checking the footnotes.** NVIDIA datasheets often quote
  *sparse* tensor TFLOPS (2:4 structured sparsity, which dense LLM weights do not use) and FP16-*accumulate*
  rates. Use the **dense, FP32-accumulate** figure for PyTorch-style inference.
* **Assuming the max boost clock.** Laptop and small-form-factor GPUs are power-limited; measure the clock under load.
* **Assuming compute capability ≥ 8.0 everywhere.** BF16 and FlashAttention-2 need cc ≥ 8.0; FP8 tensor cores
  need cc ≥ 8.9. A Turing T4 (7.5) or GTX 10xx (6.x) silently falls back to slower paths or errors.
* **Reading nvidia-smi "Memory-Usage" on Windows as your process's usage.** WDDM reports N/A per process; use
  `torch.cuda.mem_get_info` and the allocator stats (lesson 3.2).

## 9. Best practices

* Record GPU name, cc, SM count, driver, power limit and the measured clock next to every benchmark (the course's
  `llmlab.measure.save_result` stores most of this automatically).
* Learn three numbers for every GPU you use: **VRAM capacity, memory bandwidth, dense BF16 tensor TFLOPS**.
  Lesson 3.4 shows that these three predict LLM speed better than anything else on the spec sheet.
* Prefer BF16 (or FP16) over FP32 for inference on any GPU with tensor cores; prefer FP8 kernels on cc ≥ 8.9 when
  the runtime supports them and accuracy is verified (Module 5).
* Check `torch.cuda.get_device_capability()` in code before enabling dtype- or kernel-specific paths.

## 10. Knowledge checks

1. Why is a GPU better than a CPU for LLM decode even though one CUDA core is much slower than one CPU core?
2. An RTX 4080 has 76 SMs and a boost clock of 2,505 MHz. Using 512 FLOPs/clock/SM for FP16-with-FP32-accumulate,
   compute its dense tensor TFLOPS. Compare with the whitepaper's 97.5.
3. What is a warp, and what happens when half of a warp takes an `if` branch?
4. A kernel uses 168 registers per thread and 128-thread blocks, no shared memory. How many warps can be resident
   per SM on cc 8.9? What is the occupancy?
5. Which LLM operations run on tensor cores and which on CUDA cores?
6. Your laptop GPU's nvidia-smi says max SM clock 3,105 MHz. Why might a benchmark achieve one third of the peak
   computed with that clock?
7. *Implementation:* extend `gpu_inspect.py` to print "theoretical FP32 TFLOPS at max clock" using
   `clocks.max.sm` from nvidia-smi and 128 FP32 lanes per SM (valid for cc 8.6/8.9).

<details>
<summary>Answers</summary>

1. Decode reads every weight once per token and does ~2 FLOPs per weight. The GPU has several times the memory
   bandwidth of the CPU (192 GB/s vs ~60–90 GB/s on the reference laptop; 1,008 GB/s on an RTX 4090) and
   thousands of lanes to consume the data; the CPU's per-core speed does not help when the bottleneck is bytes.
2. 76 × 512 × 2.505×10⁹ = 97.5×10¹² → 97.5 TFLOPS, matching the whitepaper exactly.
3. 32 threads issued one instruction at a time by a warp scheduler. With divergence, the warp executes both paths
   one after the other with the inactive threads masked, so that region takes the time of both paths.
4. 65,536 / (168 × 32) = 12.19 → 12 warps → whole blocks of 4 warps: 3 blocks = 12 warps. Occupancy 12/48 = 25%.
5. Tensor cores: all linear projections, the LM head, and the attention matmuls (QKᵀ and PV) in
   FlashAttention/SDPA kernels. CUDA cores/SFUs: normalization, activations (SiLU), RoPE, softmax, residual adds,
   sampling.
6. Power (and thermal) limits: GPU Boost only reaches max clock when power allows. Under sustained tensor-core
   load the reference GPU measured ~1 GHz at ~25–30 W. Also, real kernels reach 60–90% of peak at a given clock.
7. Example:
   ```python
   mhz = float(subprocess.run(["nvidia-smi", "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()[0])
   print("FP32 peak at max clock:", p.multi_processor_count * 128 * 2 * mhz * 1e6 / 1e12, "TFLOPS")
   ```
   On the reference GPU: 20 × 128 × 2 × 3.105×10⁹ = 15.9 TFLOPS.
</details>

## References

* NVIDIA, *NVIDIA Ada GPU Architecture* whitepaper (SM structure, RTX 4090/4080 specification tables):
  https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf
* NVIDIA, *CUDA C++ Programming Guide* (programming model, SIMT, compute capabilities, per-cc limits):
  https://docs.nvidia.com/cuda/cuda-c-programming-guide/
* NVIDIA, *CUDA GPUs — compute capability list*: https://developer.nvidia.com/cuda-gpus
* NVIDIA Technical Blog, *NVIDIA Hopper Architecture In-Depth*: https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/
* NVIDIA Technical Blog, *Introducing NVFP4 for Efficient and Accurate Low-Precision Inference*:
  https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
* NVIDIA, *RTX professional laptop GPU comparison* (RTX 1000 Ada: 2,560 CUDA cores, 80 tensor cores, 6 GB GDDR6
  96-bit, 192 GB/s): https://www.nvidia.com/en-gb/products/workstations/professional-laptops/compare/
* PyTorch, `torch.cuda.get_device_properties`: https://pytorch.org/docs/stable/generated/torch.cuda.get_device_properties.html

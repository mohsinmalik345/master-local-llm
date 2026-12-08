# Lesson 14.2 — Interconnects, NCCL & topology

> **Track notes:** The measurements in this lesson run on any machine with Python (CPU processes simulate GPUs).
> `nvidia-smi topo`, NCCL and `nccl-tests` need **Linux (or WSL2) with NVIDIA GPUs**; on native Windows they are not
> available (shown below on the reference machine). Apple Silicon has one unified-memory GPU per machine, so this
> lesson is background for Apple users. **Prerequisites:** 14.1, 3.2 (memory hierarchy, PCIe). **Effort:** 1.5–2 h.

## 1. Learning objectives

1. Describe the links that connect GPUs — PCIe (generations, lanes, peer-to-peer, switches, host bounce), NVLink /
   NVSwitch, and network fabrics (InfiniBand/RoCE, Ethernet) — with their bandwidth numbers.
2. Read an `nvidia-smi topo -m` matrix and predict which GPU pairs will communicate fast.
3. Explain what NCCL is, which collectives inference uses (all-reduce, all-gather, all-to-all, send/recv), and how a
   **ring all-reduce** works step by step.
4. Use the **α–β (latency–bandwidth) model** to predict collective time, and explain why decode-time tensor
   parallelism is latency-bound.
5. Measure a collective's latency and effective bandwidth yourself, and know which NCCL environment variables and
   tools to use when multi-GPU inference is slow.

## 2. Conceptual explanation

### 2.1 Why the link matters

Lesson 14.1 showed that tensor parallelism (TP) performs two all-reduces per layer per step — 160 tiny collectives per
token for an 80-layer model. Each one has a fixed cost (software launch, synchronisation, wire latency) plus a
size-dependent cost (bytes ÷ bandwidth). A GPU's own memory runs at 200–8,000 GB/s; the link between two GPUs runs at
roughly 10–900 GB/s. Every byte that crosses the link is 10–100× more expensive than a byte read locally, and every
*message* has a latency floor measured in microseconds. The link decides whether a split is a win.

### 2.2 PCIe

**PCI Express (PCIe)** is the general-purpose bus that connects GPUs to the CPU. It is organised in **lanes**; a GPU
slot has 16 lanes (x16), sometimes wired as x8 or x4. Each generation doubles per-lane speed:

| Generation | Raw per lane, per direction | x16 per direction | x8 per direction |
|---|---|---|---|
| PCIe 3.0 | 0.985 GB/s | 15.75 GB/s | 7.9 GB/s |
| PCIe 4.0 | 1.97 GB/s | 31.5 GB/s | 15.75 GB/s |
| PCIe 5.0 | 3.94 GB/s | 63 GB/s | 31.5 GB/s |

These are after 128b/130b encoding but before protocol overhead; real transfers typically achieve 70–85% of them.
The reference laptop GPU is PCIe 4.0 **x8** (from `nvidia-smi -q`: "PCIe Generation Max 4, Current 4"; width 8 from
`llmlab.hardware`), and lesson 3.2 measured host↔device copies at only **~6.0 GB/s** pinned (H2D) and **~6.6 GB/s**
(D2H) — about 40% of the 15.75 GB/s x8 figure, typical for a power-managed laptop under the Windows WDDM driver.
Always measure; never trust the datasheet number for a link.

**Peer-to-peer (P2P).** Two GPUs on the same PCIe tree can read/write each other's memory directly (P2P DMA). If P2P
is unavailable, a GPU→GPU copy goes GPU0 → host RAM → GPU1: two transfers, roughly half the bandwidth and higher
latency. P2P availability depends on the platform (CPU root complex, PCIe switches, IOMMU/ACS settings) and on the
driver; NVIDIA does not enable P2P on recent GeForce consumer cards, so expect "host bounce" for two RTX 4090s.
Check, don't assume: `torch.cuda.can_device_access_peer(0, 1)` or `nvidia-smi topo -p2p r` (Linux).

**Lane splitting.** Consumer desktop CPUs have ~16–24 PCIe lanes from the CPU. Two GPUs usually run x8/x8, and a
second slot wired through the chipset can be x4 behind a DMI link shared with SSDs and USB. Workstation and server
platforms (Threadripper, Xeon, EPYC) have 64–128 lanes, giving every GPU a full x16.

### 2.3 NVLink and NVSwitch

**NVLink** is NVIDIA's direct GPU-to-GPU link. Bandwidths (total bidirectional, per GPU, from NVIDIA product pages):

| GPU | NVLink | Total bidirectional per GPU | Per direction |
|---|---|---|---|
| RTX 3090 (bridge, 2 cards) | NVLink 3 | 112.5 GB/s | ~56 GB/s |
| A100 SXM | NVLink 3 | 600 GB/s | 300 GB/s |
| H100 SXM | NVLink 4 | 900 GB/s | 450 GB/s |
| B200 | NVLink 5 | 1.8 TB/s | 900 GB/s |
| RTX 4090 / 5090 | — (no NVLink) | PCIe only | |

In 8-GPU servers (DGX/HGX), **NVSwitch** chips connect every GPU to every other at full NVLink speed — an
all-to-all fabric, so any TP group of 2, 4 or 8 is equally fast. With a 2-card bridge (RTX 3090, A6000), only that
pair is fast.

### 2.4 Between machines

When one model spans several servers, traffic leaves the box over **InfiniBand** or **RoCE** (RDMA over Converged
Ethernet), typically 200–400 Gb/s (25–50 GB/s) per NIC, often one NIC per GPU, with GPUDirect RDMA letting the NIC
read GPU memory directly. Plain TCP over 10 GbE is ~1.2 GB/s. This is why the vLLM docs recommend TP inside a node
and PP across nodes: PP sends one hidden-state vector per stage boundary, TP sends two per layer.

llama.cpp has its own cross-machine option: the RPC backend (`ggml-rpc-server.exe` ships in the reference machine's
build folder) exposes a remote machine's device to a llama.cpp client over TCP. It is layer-split over the network:
useful for capacity, slow for latency.

### 2.5 NCCL: the library that does the talking

**NCCL** (NVIDIA Collective Communications Library, pronounced "nickel") implements **collectives** — operations in
which every GPU of a group participates:

| Collective | Result | Used in inference for |
|---|---|---|
| all-reduce | every rank gets the element-wise sum of all inputs | TP: after row-parallel layers (2 per layer) |
| all-gather | every rank gets the concatenation of all inputs | TP: gathering vocab-parallel logits; sequence parallel |
| reduce-scatter | each rank gets one slice of the sum | building block of ring all-reduce; sequence parallel |
| all-to-all | rank i sends a distinct piece to every rank j | EP: MoE dispatch / combine |
| send / recv | point-to-point | PP: hidden state to the next stage |

PyTorch exposes them in `torch.distributed` with pluggable **backends**: `nccl` (NVIDIA GPUs, Linux), `gloo` (CPU,
cross-platform), `mpi`, and vendor backends (e.g. RCCL for AMD ROCm presents itself as `nccl`). vLLM, SGLang,
TensorRT-LLM and Transformers' `tp_plan` all use NCCL for GPU-to-GPU collectives (vLLM also has a custom all-reduce
kernel for small messages over NVLink/P2P, which exists precisely because small all-reduces are latency-bound).

NCCL is **not available on native Windows**. On the reference machine:

```
>>> import torch, torch.distributed as d
>>> torch.__version__, d.is_available(), d.is_gloo_available(), d.is_nccl_available()
('2.8.0+cu128', True, True, False)
```

And although `is_gloo_available()` reports True, creating a gloo device in this Windows wheel fails:

```
RuntimeError: makeDeviceForHostname(): unsupported gloo device
```

(tried with `GLOO_DEVICE_TRANSPORT` = UV/TCP and with `hostname="127.0.0.1"` — same error). This is why the lab in
lesson 14.4 falls back to its own ring all-reduce. On Linux/WSL2 both `gloo` and `nccl` work; multi-GPU serving is a
Linux activity in practice.

## 3. Internal mechanics

### 3.1 Reading `nvidia-smi topo -m`

🔒 **Requires: Linux/WSL2 with NVIDIA driver.** On the reference machine (Windows driver 596.71) the subcommand does
not exist — `nvidia-smi -h` lists `nvlink`, `c2c`, `mig`, `dmon`, `pmon` but no `topo`, and
`nvidia-smi topo --matrix` returns `ERROR: Option topo is not recognized`. A typical output on a Linux box with four
GPUs, two NVLink pairs, looks like this (illustrative layout, not from the reference machine):

```
        GPU0  GPU1  GPU2  GPU3  CPU Affinity  NUMA Affinity
GPU0     X    NV4   PHB   SYS   0-15          0
GPU1    NV4    X    SYS   PHB   0-15          0
GPU2    PHB   SYS    X    NV4   16-31         1
GPU3    SYS   PHB   NV4    X    16-31         1
```

The legend (printed by `nvidia-smi topo -m` itself), from fastest to slowest:

| Code | Path between the two GPUs |
|---|---|
| `NV#` | `#` bonded NVLink links |
| `PIX` | at most one PCIe bridge (same PCIe switch) |
| `PXB` | multiple PCIe bridges, without crossing the host bridge |
| `PHB` | through a PCIe host bridge (the CPU's root complex) |
| `NODE` | across host bridges within one NUMA node |
| `SYS` | across the inter-socket link (QPI/UPI/Infinity Fabric) — slowest |

Rule: put TP groups on `NV#` or `PIX` pairs; never stretch a TP group across `SYS`. Pin processes to the CPU cores
listed in "CPU Affinity" so host-side work stays on the GPU's NUMA node. `nvidia-smi topo -p2p r` shows whether P2P
reads are supported per pair.

### 3.2 Ring all-reduce, step by step

`p` ranks in a ring, each holding a vector of `N` elements split into `p` chunks. Two phases:

```
Reduce-scatter (p−1 steps): at step s, rank r sends chunk (r−s) mod p to rank r+1 and adds the chunk it receives
                            into its copy of chunk (r−s−1) mod p. After p−1 steps rank r owns the FULL SUM of
                            chunk (r+1) mod p.
All-gather (p−1 steps):     each rank forwards the completed chunk it just received; after p−1 steps every rank
                            has every complete chunk.

p = 3, chunks a,b,c (subscript = rank of origin):
 start      R0: a0 b0 c0       R1: a1 b1 c1       R2: a2 b2 c2
 RS step1   R0 sends a0→R1     R1 sends b1→R2     R2 sends c2→R0
            R0: c0+c2          R1: a1+a0          R2: b2+b1
 RS step2   R0 sends c02→R1    R1 sends a01→R2    R2 sends b12→R0
            R0: b=b0+b1+b2 ✓   R1: c=c0+c1+c2 ✓   R2: a=a0+a1+a2 ✓
 AG step1+2 forward the finished chunks around the ring → everyone has a, b, c
```

Each step every rank sends `N/p` elements, and there are `2(p−1)` steps, so **each rank sends `2(p−1)/p · N`
elements** — for large `p` that approaches 2N, independent of the number of GPUs. That bandwidth-optimality is why
ring all-reduce is the default for large messages. The price is `2(p−1)` sequential steps, each paying latency. NCCL
also has **tree** algorithms (lower latency at scale, `log p` depth) and protocols (`LL`, `LL128`, `Simple`) that
trade bandwidth for latency; it picks per message size automatically.

### 3.3 Algorithm bandwidth vs bus bandwidth

`nccl-tests` reports two numbers:

```
algbw = payload bytes / time
busbw = algbw · 2(p−1)/p          (for all-reduce)
```

`busbw` is the bandwidth each link actually carried, so it can be compared with the link's hardware number
regardless of `p`. If `busbw` for large messages is far below the link spec, something is wrong (P2P disabled, wrong
NUMA node, PCIe x4 slot).

## 4. Mathematics

### 4.1 The α–β model

Time to send one message of `n` bytes over one link:

```
T(n) = α + n / β          α = latency (s), β = bandwidth (bytes/s)
```

Ring all-reduce of `N` bytes over `p` ranks (2(p−1) steps of N/p bytes each):

```
T_allreduce(N, p) = 2(p−1)·α + 2(p−1)/p · N / β
```

The **crossover size** where latency and bandwidth terms are equal: `N* = p·α·β`. Below it, you are latency-bound
(making the link faster does nothing); above it, bandwidth-bound.

**Worked example 1 — PCIe 4.0 x16, two GPUs** (assumed α = 10 µs, β = 22 GB/s, the `pcie4x16` preset of
`multi_gpu_plan.py`): `N* = 2 × 10e-6 × 22e9 = 440 KB`. A decode all-reduce for Llama-3.1-70B is 16 KiB — 27×
smaller than `N*`, firmly latency-bound: T = 2·10 µs + 16,384/22e9 = 20 µs + 0.74 µs ≈ 20.7 µs. Times 160
all-reduces per token = **3.3 ms per token** (the planner's "TP comm 3.319 ms/token").

**Worked example 2 — the same model prefilling a 2,048-token prompt in one pass:** payload per all-reduce =
2048 × 8192 × 2 = 32 MiB, far above `N*`: T = 20 µs + 33.5e6/22e9 = 1.55 ms; × 160 = **248 ms** of communication for
the prompt. Prefill TP is bandwidth-bound; this is where NVLink (β ≈ 360 GB/s usable → 15 ms) earns its price.

**Worked example 3 — NVLink 4, 8 GPUs, decode batch 64:** payload = 64 × 8192 × 2 = 1 MiB; α = 3 µs, β = 360 GB/s:
T = 14 × 3 µs + (14/8) × 1.05e6 / 360e9 = 42 µs + 5.1 µs ≈ 47 µs; × 160 = 7.5 ms per decode step for 64 sequences —
0.12 ms per generated token. High batch amortises the latency.

### 4.2 Fitting α and β from measurements

Measure `T` at two message sizes `n1 < n2`; then `β ≈ (n2 − n1)/(T2 − T1)` and `α_ar ≈ T1 − n1/β` (this `α_ar` is the
whole all-reduce's fixed cost, i.e. `2(p−1)·α`). Section 5 does it with real numbers.

## 5. Practical implementation

### 5.1 Measuring a collective on the reference machine

`code/tp_sim.py` (lesson 14.4) times a bare ring all-reduce between CPU processes at four message sizes. The "link"
is Python `multiprocessing` queues (pickling + an OS pipe), so absolute numbers are ~1000× worse than NVLink — the
point is that the *shape* of the curve is the α–β model.

```bash
python modules/14-multi-gpu/code/tp_sim.py            # TP=2, Qwen2.5-0.5B block shapes
```

Output on the reference machine (Core Ultra 7 165H, Windows 11, torch 2.8.0+cu128), the all-reduce part:

```
[tp_sim] gloo unavailable here: makeDeviceForHostname(): unsupported gloo device
config=qwen2.5-0.5b {'hidden': 896, 'heads': 14, 'kv_heads': 2, 'head_dim': 64, 'inter': 4864}  tp=2  backend=ring  prefill_tokens=128
...
bare all-reduce latency on this machine (fp32, rank 0):
     1 tokens x 896 =      3.5 KiB  ->    1.127 ms  ( 0.003 GB/s effective)
     8 tokens x 896 =     28.0 KiB  ->    1.489 ms  ( 0.019 GB/s effective)
    64 tokens x 896 =    224.0 KiB  ->    1.274 ms  ( 0.180 GB/s effective)
   512 tokens x 896 =   1792.0 KiB  ->    3.364 ms  ( 0.546 GB/s effective)
```

Fit (section 4.2) with n1 = 3.5 KiB, n2 = 1,792 KiB: β ≈ (1,835,008 − 3,584) B / (3.364 − 1.127) ms ≈ **0.82 GB/s**,
α_ar ≈ 1.127 ms − 3,584/0.82e9 ≈ **1.12 ms** per all-reduce. The 1-, 8- and 64-token messages all cost ≈ 1.1–1.5 ms:
latency-bound, the same regime as decode-time TP on real GPUs. With TP=4 (the `llama-toy` config, `--tp 4`), the
latency floor rose to 2.9 ms because a 4-rank ring has 6 sequential steps instead of 2:

```
     1 tokens x 1024 =      4.0 KiB  ->    2.926 ms  ( 0.001 GB/s effective)
   512 tokens x 1024 =   2048.0 KiB  ->    9.724 ms  ( 0.216 GB/s effective)
```

2(p−1) went from 2 to 6 (3×); the latency floor went from 1.13 ms to 2.93 ms (2.6×) — the model's prediction holds
within the noise of a busy laptop.

### 5.2 On a real multi-GPU Linux box

🔒 **Requires: Linux/WSL2, 2+ NVIDIA GPUs, CUDA toolkit.** Commands from the NCCL and nccl-tests documentation:

```bash
nvidia-smi topo -m                         # topology matrix
nvidia-smi topo -p2p r                     # P2P read support per pair
nvidia-smi nvlink --status                 # NVLink link state and speed

git clone https://github.com/NVIDIA/nccl-tests && cd nccl-tests && make
./build/all_reduce_perf -b 8 -e 256M -f 2 -g 2     # sizes 8 B..256 MiB, x2 steps, 2 GPUs
```

Read the `busbw` column: small sizes show the latency floor (tens of µs on PCIe, single-digit µs on NVLink);
large sizes should approach 70–90% of the link's per-direction bandwidth.

A PyTorch micro-benchmark that works on any NCCL machine:

```python
# allreduce_bench.py -- torchrun --nproc-per-node 2 allreduce_bench.py      🔒 Linux + 2 GPUs
import os, time, torch, torch.distributed as dist
dist.init_process_group("nccl")
rank = dist.get_rank(); torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
for n in [8192, 16384, 1 << 20, 32 << 20]:            # bytes: decode-size ... prefill-size
    x = torch.ones(n // 2, dtype=torch.float16, device="cuda")
    for _ in range(5): dist.all_reduce(x)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(50): dist.all_reduce(x)
    torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 50
    if rank == 0: print(f"{n:>10} B  {dt*1e6:8.1f} us  algbw {n/dt/1e9:6.2f} GB/s")
dist.destroy_process_group()
```

### 5.3 NCCL environment variables worth knowing

All documented in the NCCL user guide ("Environment Variables"):

| Variable | Use |
|---|---|
| `NCCL_DEBUG=INFO` | prints which transport each pair uses (`P2P/IPC`, `SHM`, `NET/IB`, `NET/Socket`) — the first thing to check when TP is slow |
| `NCCL_P2P_DISABLE=1` | forces no P2P; useful to diagnose hangs on platforms with broken P2P |
| `NCCL_P2P_LEVEL` | the farthest topology distance at which P2P is used (e.g. `NVL`, `PIX`, `PHB`, `SYS`) |
| `NCCL_SHM_DISABLE=1` | disables shared-memory transport between processes |
| `NCCL_IB_DISABLE=1`, `NCCL_SOCKET_IFNAME=eth0` | multi-node: which fabric / NIC to use |
| `NCCL_ALGO`, `NCCL_PROTO` | force `Ring`/`Tree` and `LL`/`LL128`/`Simple` for experiments (normally leave alone) |

## 6. Performance implications

Decode-time communication per token for TP=2, 80-layer 70B model, batch 1 (α–β model, assumed presets):

| Link (preset) | α per step | β | Comm per token | vs 22.8 ms compute (3090-class) |
|---|---|---|---|---|
| PCIe 4.0 x8, no P2P | 25 µs | 10 GB/s | ~8.3 ms | +36% |
| PCIe 4.0 x16 | 10 µs | 22 GB/s | 3.3 ms | +14% |
| NVLink (3090 bridge) | 5 µs | 50 GB/s | 1.65 ms | +7% |
| NVLink 4 (H100) | 3 µs | 360 GB/s | ~1.0 ms | (H100 compute is 3.6× faster, so +16% of its 6.4 ms) |

Lessons from the table:

- In decode, **α dominates**: going from PCIe to NVLink helps mainly because NVLink + P2P cuts latency, not because
  of the extra bandwidth.
- In prefill, **β dominates**: long prompts move megabytes per all-reduce.
- Faster GPUs make communication *relatively* more expensive: the H100 row shows a similar relative overhead to
  PCIe on a slower GPU.
- These are model estimates. Real overheads also include kernel launch and synchronisation costs per all-reduce;
  measure with `nccl-tests` and an end-to-end benchmark before deciding.

## 7. Experiments

1. **α–β on your machine.** Run `tp_sim.py --tp 2` and `--tp 4 --config llama-toy`. Fit α_ar and β from the timing
   table for both. *Expect*: α_ar roughly proportional to 2(p−1); β roughly constant.
2. **Crossover size.** From your fit compute `N*`. Then compute the TP payload of one decode token and one 512-token
   prefill chunk for the Qwen2.5-0.5B block. Which side of `N*` is each?
3. 🔒 **nccl-tests.** On a multi-GPU Linux box, run `all_reduce_perf` with and without `NCCL_P2P_DISABLE=1`. Record
   `busbw` at 16 KiB and 256 MiB. *Expect*: little change at 16 KiB if latency is dominated by software; a large
   drop at 256 MiB without P2P.
4. **Topology placement.** On a 4-GPU box with two NVLink pairs, run vLLM TP=2 with `CUDA_VISIBLE_DEVICES=0,1`
   (an `NV#` pair) and `0,2` (`SYS`). Compare TTFT for a 4K prompt and decode tok/s.

## 8. Common mistakes

- **Trusting the datasheet.** The reference laptop's PCIe 4.0 x8 link measured ~6 GB/s, not 15.75 GB/s.
- **Ignoring P2P.** Two consumer cards in "x16" slots may still bounce every transfer through host RAM.
- **Splitting a TP group across CPU sockets** (`SYS` in the topology matrix).
- **Benchmarking collectives without warm-up or synchronisation.** NCCL sets up connections lazily on the first call;
  GPU work is asynchronous (always `torch.cuda.synchronize()` before reading a clock — Module 13).
- **Using Windows for multi-GPU serving.** NCCL is Linux-only; use WSL2 or Linux. llama.cpp's own multi-GPU split
  (no NCCL needed for `-sm layer`) is the exception that works natively on Windows.

## 9. Best practices

- Inspect topology (`nvidia-smi topo -m`) and P2P status before choosing GPU groups.
- Run `nccl-tests` once per new machine and keep the table: it is your α and β.
- Turn on `NCCL_DEBUG=INFO` the first time you launch a TP job; confirm the transport is `P2P` or `NVLS`/NVLink,
  not `SHM` or `Socket`, for intra-node pairs.
- Prefer larger batches when TP is unavoidable on a slow link — they amortise α.
- Keep TP inside the fastest domain (an NVLink pair or NVSwitch island); use PP or DP across slower links.

## 10. Knowledge checks

1. What does `PHB` mean in a topology matrix, and would you put a TP=2 pair there?
2. Derive the per-rank bytes sent by a ring all-reduce of N bytes over p ranks.
3. With α = 10 µs and β = 22 GB/s, is a 64 KiB all-reduce over 2 GPUs latency- or bandwidth-bound?
4. Why is decode-time TP latency-bound while prefill-time TP is bandwidth-bound?
5. What is the difference between `algbw` and `busbw`?
6. *Exercise:* modify `tp_sim.py` to also time an all-gather (concatenate instead of sum) and compare its cost with
   the all-reduce at the same message size. Predict the ratio first.

<details>
<summary>Answers</summary>

1. The path crosses a PCIe host bridge (the CPU root complex). It works, but latency is higher and P2P may be
   unavailable; prefer `NV#` or `PIX` pairs. For a large model on a box with no better pair, PHB is acceptable.
2. Each of the `2(p−1)` steps sends one chunk of `N/p` bytes: total `2(p−1)·N/p`.
3. `N* = p·α·β = 2 × 10e-6 × 22e9 = 440 KB`. 64 KiB is well below: latency-bound (T ≈ 20 µs + 3 µs).
4. Decode processes one token per sequence, so each all-reduce carries `B·h·2` bytes (KiB-scale), below `N*`;
   prefill carries `B·T·h·2` bytes with T in the thousands (MiB-scale), above `N*`.
5. `algbw` = payload ÷ time; `busbw` = `algbw · 2(p−1)/p`, the bytes per second each link actually carried —
   comparable to the link spec independent of p.
6. A ring all-gather has only the `p−1` all-gather steps (each rank sends `(p−1)/p · N` bytes), so expect about half
   the all-reduce time for bandwidth-bound sizes and about half the latency floor for tiny messages.

</details>

## References

- NVIDIA, *NCCL User Guide* (collectives, environment variables). https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html
- NVIDIA, *nccl-tests* (and `doc/PERFORMANCE.md` for algbw vs busbw). https://github.com/NVIDIA/nccl-tests
- Patarasuk & Yuan, *Bandwidth optimal all-reduce algorithms for clusters of workstations*, JPDC 2009.
  https://doi.org/10.1016/j.jpdc.2008.09.002
- Thakur, Rabenseifner & Gropp, *Optimization of Collective Communication Operations in MPICH*, IJHPCA 2005.
  https://doi.org/10.1177/1094342005051521
- NVIDIA NVLink and NVSwitch overview. https://www.nvidia.com/en-us/data-center/nvlink/
- PyTorch, *Distributed communication package — torch.distributed* (backends table). https://pytorch.org/docs/stable/distributed.html
- vLLM docs, *Parallelism and Scaling*. https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html
- llama.cpp RPC backend. https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc

# Hardware profiling

Before you download a model you should know five numbers about your machine. They determine what you can run
and how fast it will be:

| Number | Why it matters | Where it shows up in the course |
|---|---|---|
| **VRAM capacity** (GiB) | hard limit on weights + KV cache + activations that stay on the GPU | M06, M07 |
| **Memory bandwidth** (GB/s) | upper bound on decode speed: every token reads all weights once | M03, M13 |
| **Compute throughput** (TFLOPS per dtype) | upper bound on prefill speed and batched throughput | M03, M13 |
| **Compute capability** (e.g. 8.9) | which data types and kernels exist: BF16, FP8, FlashAttention, Marlin… | M03, M04, M05 |
| **System RAM + PCIe** | how much you can offload, and how badly offloading hurts | M03, M10 |

## 1. Run the diagnostic

```bash
python tools/hardware_diagnostic.py            # report + recommended learning track
python tools/hardware_diagnostic.py --bench    # also measures GPU memory bandwidth (~2 s)
python tools/hardware_diagnostic.py --json my_machine.json
```

It detects, where possible: OS (incl. WSL2), Python, CPU model and cores, RAM, free disk, NVIDIA GPU model,
driver version and the newest CUDA the driver supports (from `nvidia-smi`), PCIe link, PyTorch version and its
CUDA build, CUDA availability, every CUDA device's compute capability, architecture, SM count, total and free
VRAM, BF16/FP8/INT8 tensor-core support, Apple Silicon chip and unified memory, and the versions of every
library the course uses. Missing tools are reported as "not detected" instead of crashing, so it works on
CPU-only machines and on machines without PyTorch.

Output on the reference machine:

```
SYSTEM
  OS              : Windows-10-10.0.26100-SP0
  Python          : 3.11.9
  CPU             : Intel(R) Core(TM) Ultra 7 165H
  Cores (phys/log): 16 / 22
  RAM total/avail : 31.45 GiB / 4.56 GiB
  Disk free (lab) : 462.57 GiB

NVIDIA DRIVER (nvidia-smi)
  GPU 0: NVIDIA RTX 1000 Ada Generation Laptop GPU
    driver 596.71, max CUDA supported by driver 13.2
    VRAM total/used/free: 6.00 GiB / not detected / 5.78 GiB
    PCIe max: gen 4 x8, power limit not detected

PYTORCH
  torch 2.8.0+cu128  (CUDA build 12.8, cuDNN 91002)
  CUDA available: True   MPS (Apple) available: False
  cuda:0 NVIDIA RTX 1000 Ada Generation Laptop GPU  CC 8.9 (Ada Lovelace), 20 SMs
    VRAM 6.00 GiB total, 4.96 GiB free right now
    BF16: True  FP8 tensor cores: True  INT8 tensor cores: True  FlashAttention-2 capable: True

MEASURED GPU COPY BANDWIDTH: 133.55 GB/s

RECOMMENDED TRACK
  NVIDIA on Windows track (Transformers, bitsandbytes, llama.cpp, Ollama natively; vLLM/SGLang via WSL2).
```

Read it like an engineer:
- **"4.96 GiB free right now" out of 6.00.** About 1 GiB is already taken by the Windows desktop and browser
  (on Windows, the display driver shares the GPU). Your real budget is *free* VRAM, not the sticker number.
- **133.6 GB/s measured vs ~192 GB/s datasheet.** (Module 3's longer, larger-buffer benchmark measured 165 GB/s copy and
  183 GB/s read on the same GPU. Clocks and buffer size move this number, so repeat runs and use the one you measured.) A device-to-device copy typically reaches 70–90 % of peak.
  Use the *measured* number in speed estimates. A 0.5 B model in BF16 (~0.99 GB) therefore cannot decode faster
  than ~134 tokens/s on this GPU, whatever the software does (Module 3, lesson 3.4).
- **RAM available 4.56 GiB of 31.45.** Other applications are using most of it. Loading a model
  through system RAM, or offloading layers to the CPU, competes with them. Close applications before large experiments.
- **CC 8.9 → FP8 tensor cores: True.** Ada and newer GPUs can run FP8 matmuls natively. Ampere (8.0/8.6)
  cannot, so FP8 checkpoints there are dequantized or run through weight-only kernels.

## 2. What to look up that software cannot detect

Fill this table for your GPU from the vendor's datasheet (and keep it next to your notes):

| Property | Reference machine | Yours |
|---|---|---|
| GPU | RTX 1000 Ada Laptop | |
| VRAM | 6 GiB GDDR6, 96-bit bus | |
| Datasheet bandwidth | ~192 GB/s (16 Gbps × 96 bit / 8) | |
| Measured bandwidth (`--bench`) | 133.6 GB/s | |
| Dense FP16 tensor TFLOPS | measure in Module 3 (`matmul_tflops.py`) | |
| TDP / power limit | 35–140 W class laptop part (OEM-configured) | |
| PCIe | Gen4 x8 (~16 GB/s per direction theoretical) | |

Bandwidth from bus width: `GB/s = (data rate in Gbps per pin) × (bus width in bits) / 8`. For example,
16 Gbps × 96 bits / 8 = 192 GB/s, and 21 Gbps × 384 bits / 8 = 1008 GB/s (an RTX 4090).

## 3. Per-track notes

### NVIDIA on Linux
- `nvidia-smi -q -d CLOCK,POWER,PERFORMANCE` shows throttling reasons (power, thermal) that silently lower
  benchmark numbers.
- `nvidia-smi topo -m` shows how multiple GPUs are connected (NVLink vs PCIe): Module 14.
- Persistence mode (`sudo nvidia-smi -pm 1`) avoids a ~1 s driver re-initialisation between short runs.

### NVIDIA on Windows
- The GPU runs under **WDDM** (shared with the display). Per-process memory shows as "N/A" in `nvidia-smi`. Use
  PyTorch's counters or Task Manager → Performance → GPU → "Dedicated GPU memory".
- **Sysmem fallback:** when VRAM runs out, recent drivers can spill allocations into *shared* system memory
  instead of raising out-of-memory. The model keeps working but runs 5–20× slower. Watch "Shared GPU memory" in
  Task Manager during experiments. NVIDIA Control Panel → Manage 3D settings → *CUDA – Sysmem Fallback Policy* →
  "Prefer No Sysmem Fallback" makes it fail loudly instead.
- Laptop GPUs change clocks with power source and temperature: benchmark on AC power, and repeat runs.

### Windows + WSL2
- Run `nvidia-smi` inside WSL. It should show the same GPU, because the Windows driver is shared. Do **not**
  install a Linux driver in WSL.
- WSL gets a fixed share of RAM (default 50 % of host). Raise it in `%UserProfile%\.wslconfig` (`memory=24GB`)
  if you offload large models there.
- Keep models on the Linux filesystem (`~/`), not `/mnt/c/`. Reading from the Windows drive through WSL is
  several times slower, which shows up as long model load times.

### Apple Silicon
- `sysctl -n machdep.cpu.brand_string` and `sysctl -n hw.memsize` give chip and unified memory. The diagnostic
  prints both.
- Unified memory is shared by CPU and GPU. By default macOS lets the GPU wire roughly two-thirds to three-quarters
  of it; `sudo sysctl iogpu.wired_limit_mb=<MB>` raises the limit (resets at reboot; leave headroom for the OS).
- Bandwidth differs a lot between chip tiers (base, Pro, Max, Ultra), and it, not the GPU core count, usually
  decides decode speed. Look up your chip's GB/s.

### CPU-only
- Decode speed ≈ RAM bandwidth / model bytes. Dual-channel DDR5-5600 ≈ 90 GB/s theoretical, so a 4.4 GB
  Q4_K_M 7B model tops out near 20 tok/s, and real numbers are usually lower.
- Prefill is compute-bound and much slower on CPU than on any GPU. Long prompts are the pain point.
- Use physical-core counts for `--threads` in llama.cpp; hyper-threads rarely help.

## 4. Turning the profile into a budget

The diagnostic answers "what do I have". [Project 3](projects/p3-vram-calculator/) and `llmlab.vram` answer
"what fits":

```python
from llmlab import vram
spec = vram.EXAMPLES["Llama-3.1-8B"]
e = vram.estimate(spec, "q4_k_m", context=8192, budget_gib=4.9)   # use FREE VRAM, not total
print(f"{e.total_gib:.2f} GiB, fits={e.fits}, headroom={e.headroom_gib:.2f} GiB")
print(vram.max_context(spec, 4.9, weight_format="q4_k_m", prefill_chunk=512))
print(vram.decode_tok_s_upper_bound(spec, "q4_k_m", 4096, bandwidth_gbs=133.6))  # theoretical ceiling
```

Output on the reference machine:

```
7.14 GiB, fits=False, headroom=-2.24 GiB
0
24.717586715323733
```

The weights alone are ~4.53 GiB, so on a GPU with 4.9 GiB free an 8B model at Q4_K_M does not fit with *any*
useful context (`max_context` returns 0). The options are a smaller model, a lower-bit quantization, or offloading
some layers to the CPU, and Module 16 teaches how to choose between them. Even if it fit, 134 GB/s caps decode at
~25 tok/s.

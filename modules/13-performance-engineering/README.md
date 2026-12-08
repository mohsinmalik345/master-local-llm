# Module 13 — Performance engineering

How to know *why* local inference is as fast or as slow as it is: the roofline model, benchmarks you can trust,
profilers, and a repeatable bottleneck diagnosis. All numbers in this module were measured on the reference laptop
(RTX-class 6 GiB GPU, Windows, torch 2.8 cu128).

## Learning objectives

- Compute arithmetic intensity and place kernels on a measured roofline (bandwidth ceiling and compute ceiling).
- Explain why quantized kernels win at decode (M = 1) and can lose at prefill.
- Benchmark correctly: synchronisation, warm-up, repetitions and confidence intervals, plus thermal and clock state.
- Profile with `torch.profiler`, Nsight Systems and Nsight Compute, and read allocator statistics.
- Diagnose a bottleneck (launch overhead, bandwidth, compute, PCIe offload, KV growth, contention) from measurements.

## Lessons

| # | Lesson | Key code |
|---|---|---|
| 13.1 | [Roofline & arithmetic intensity](01-roofline-arithmetic-intensity.md) | `roofline.py`, `quant_kernel_efficiency.py` |
| 13.2 | [Benchmark methodology](02-benchmark-methodology.md) | `bench_methodology.py`, `concurrent_workloads.py` |
| 13.3 | [Profiling labs](03-profiling-labs.md) | `profile_lab.py`, `fragmentation_demo.py` |
| 13.4 | [Bottleneck diagnosis](04-bottleneck-diagnosis.md) | `diagnose.py` |

## Prerequisites

M03 (GPU architecture, bandwidth), M05 (quantization), M07–M08 (KV cache, inference optimisation).

## Track notes

| Track | What runs |
|---|---|
| NVIDIA Windows (reference) | everything except ncu counters without admin rights 🔒 |
| NVIDIA Linux / WSL2 | everything; `expandable_segments` allocator option |
| Apple Silicon | theory, `bench_methodology.py` statistics, llama.cpp parts; use Instruments instead of Nsight |
| CPU only | theory, `diagnose()` unit tests, statistics helpers |

## How to run

```bash
python tools/gpu_lock_run.py python modules/13-performance-engineering/code/<script>.py [args]
python -m pytest tests/test_perf.py -q
```

Results go to `~/llm-lab/results/m13_*.jsonl` through `llmlab.measure.save_result`. The project that applies this
module is [P6 — limited-GPU optimization](../../projects/p6-limited-gpu-optimization/README.md).

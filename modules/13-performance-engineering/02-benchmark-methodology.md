# Lesson 13.2 — Benchmark methodology

> **Track notes:** `bench_methodology.py` and `concurrent_workloads.py` need an NVIDIA GPU (the statistics helper
> `summarize()` runs anywhere). On Apple Silicon, replace CUDA events with `torch.mps.synchronize()` + `time.perf_counter`
> and `nvidia-smi` sampling with `powermetrics` (needs sudo). On Linux you can usually lock clocks
> (`sudo nvidia-smi -lgc`); on Windows laptops you usually cannot (we show the error). **Prerequisites:** 3.3, 3.4,
> 8.1–8.3, 13.1. **Effort:** 3 hours.

## 1. Learning objectives

1. Time GPU work correctly: synchronisation, CUDA events, warm-up, and what each timer includes.
2. Run enough repetitions and report a median, spread and a 95 % confidence interval — and decide whether two
   configurations really differ.
3. Detect and control thermal and power throttling on a laptop GPU; record clocks, temperature and power with results.
4. Separate the metrics that matter for LLMs (TTFT, prefill tok/s, decode tok/s, ITL percentiles, throughput,
   peak memory) and keep workloads matched across runtimes.
5. Measure concurrent workloads correctly and explain why two processes on one GPU are slower than one batching
   process.
6. Write a benchmark report another engineer can reproduce.

## 2. Conceptual explanation

### 2.1 Why LLM benchmarks lie

A benchmark number is the product of the code, the inputs, the hardware state and the measuring method. Change any of
them silently and the number means something else. The classic failures, each demonstrated in §5:

| Failure | What you measure instead | Typical error |
|---|---|---|
| No `synchronize()` | kernel *launch* time | 30× too fast (§5.1) |
| No warm-up | cuBLAS heuristics, allocator growth, clock ramp, (compilation) | first call 1.4× – 100× slower |
| One run | noise: clocks, other processes, OS scheduling | ±10 % on a laptop (§5.3) |
| Throttling ignored | a hot, power-capped GPU after minute 1 | clocks vary 945–1,320 MHz (§5.4) |
| Mismatched workload | different prompt length, output length, sampling, KV type, batch | anything |
| Mixed metrics | "tok/s" that blends prefill and decode | meaningless |
| Concurrent jobs | contention for VRAM bandwidth and SMs | 20–60 % (§5.5) |

### 2.2 GPU execution is asynchronous

When Python calls `x @ x` on CUDA, PyTorch *enqueues* a kernel on a stream and returns immediately. The CPU races
ahead; the GPU works through its queue. A CPU timer around a single op therefore measures the launch (a few
microseconds) unless you call `torch.cuda.synchronize()` (block until the queue is empty) before reading the clock.
**CUDA events** (`torch.cuda.Event(enable_timing=True)`) are markers placed *in the stream*; `elapsed_time` returns
the GPU time between them, excluding CPU-side gaps before the first event. Use:

- CUDA events for "how long do these kernels take on the GPU";
- `synchronize()` + `time.perf_counter()` for "how long does the user wait" (includes Python, launches, host copies).

For LLM generation the user-facing metric is the second one; `llmlab.measure.time_generate` uses it, with a
streamer that timestamps every token as it is copied to the CPU.

### 2.3 Warm-up

First calls are slow because of: CUDA context creation (hundreds of ms, once per process); cuBLAS/cuDNN choosing
algorithms for a new shape; the caching allocator requesting memory from the driver; lazy module loading; GPU clocks
ramping from idle; and with `torch.compile`/llama.cpp graph building, compilation or graph capture (seconds). Rule:
run the exact workload (same shapes) at least once — better 3–5 times — before timing.

### 2.4 Variance, confidence intervals and "is B faster than A?"

Repeat a measurement `n` times. Report the **median** (robust to outliers), the **mean** with its 95 % confidence
interval `mean ± t_{0.975, n−1} · s/√n`, and min/max. The coefficient of variation `CV = s/mean` summarises
stability (heuristic: < 2 % is a quiet desktop, 5–10 % is a typical laptop, > 15 % means something else is running).
Two configurations differ meaningfully only if their difference exceeds the noise: compare their CIs, or better,
interleave runs A B A B … so that slow drift (heat) hits both equally.

### 2.5 Thermal and power limits on laptops

A laptop GPU has a power budget (the reference RTX 1000 Ada reports a 30 W cap in `nvidia-smi`; the platform can
shift extra power between CPU and GPU) and thermal limits. The driver lowers clocks when either is hit and reports why
in `clocks_event_reasons.active`, a bit mask (NVML): `0x1` idle, `0x4` software power cap, `0x8` hardware slowdown,
`0x20` software thermal slowdown, `0x40` hardware thermal slowdown, `0x80` power-brake slowdown. Laptop results also
depend on the Windows power plan, whether the charger is plugged in, fan profile and room temperature. Record them.

**Controlling clocks.** On Linux servers/workstations, `sudo nvidia-smi -lgc <min>,<max>` locks the graphics clock and
`-rgc` resets it; `-pl` sets a power limit. This removes boost variance at the cost of peak speed. On the reference
Windows laptop the user is not allowed to change clocks (§5.6). Alternative: run long enough to reach the *sustained*
state and report that.

### 2.6 The LLM metrics (and what each depends on)

| Metric | Definition | Depends mostly on |
|---|---|---|
| TTFT | request sent → first token received | prompt length, prefill speed, queueing |
| Prefill tok/s | prompt tokens / prefill time | compute (TFLOP/s), attention backend |
| Decode tok/s | (generated − 1) / (time last token − time first token) | memory bandwidth, overhead, batch |
| ITL (inter-token latency) | time between consecutive tokens, report p50/p95/p99 | decode step time + interference |
| E2E latency | request → last token | all of the above × output length |
| Throughput | total generated tokens / wall time, across all users | batching, scheduler |
| Peak VRAM | max allocated (framework) and device used (driver) | weights, KV, activations, buffers |

Never report a single "tokens per second" without saying which one. A 2,000-token prompt with 20 generated tokens
gives a "total tok/s" dominated by prefill, which tells you nothing about chat speed.

### 2.7 Matching workloads across runtimes

To compare llama.cpp, Ollama and Transformers you must match: model and revision, weight format (bf16 vs Q4_K_M is a
different experiment), prompt tokens (count with *each* runtime's tokenizer), generated tokens (force with
`min_new_tokens` / `ignore_eos` / `-n`), sampling (greedy for speed tests), KV-cache dtype, context size allocated,
batch size, number of GPU layers, flash attention on/off, and the warm/cold state. Module 9's lab and Project 5 do
this end-to-end.

## 3. Internal mechanics

### 3.1 What a timer actually brackets

```
CPU:  [py] launch k1 [py] launch k2 [py] launch k3 ......... sync() returns
GPU:          [==== k1 ====][== k2 ==]   idle   [=== k3 ===]
       ▲ perf_counter start                                   ▲ perf_counter end (after sync)
                ▲ event.record (start)                      ▲ event.record (end)
perf_counter+sync = everything incl. GPU idle gaps caused by slow Python
CUDA events       = GPU-side span from first to last marker (still includes gaps between kernels in the span)
profiler kernel sum = only kernel execution time (no gaps) → "GPU busy"
```

The ratio *kernel sum / wall time* is the GPU-busy fraction that Lesson 13.4 uses to detect launch overhead.

### 3.2 Two processes on one GPU

Two CUDA processes get separate contexts; by default the GPU **time-slices** between them (unless NVIDIA MPS is used,
Linux only). Each process's kernels run alone in its slice, so neither gets the weight-read amortisation that
batching gives (Lesson 8.2), and context switches add overhead. A single process that batches both users' tokens into
one forward pass reads the weights once for both.

## 4. Mathematics

### 4.1 Confidence interval of the mean

For `n` samples `x_i` with mean `x̄` and sample standard deviation `s = √(Σ(x_i − x̄)²/(n−1))`:

```
CI95 = x̄ ± t_{0.975, n−1} · s / √n
```

`t_{0.975, 29} = 2.045`. **Worked example** (our §5.3 run): n = 30, x̄ = 16.41 TFLOP/s, s = 1.69 →
half-width `2.045 × 1.69 / √30 = 2.045 × 0.3086 = 0.63` → **16.41 ± 0.63 TFLOP/s**. A configuration measured at
17.5 TFLOP/s with a similar CI is credibly faster; one at 16.8 is not distinguishable.

### 4.2 How many repetitions?

To get a CI half-width of `h` with CV `c` (as a fraction of the mean): `n ≈ (1.96 · c / h)²`. For c = 10 % and
h = 2 %: `n ≈ (1.96 × 0.10 / 0.02)² = 9.8² ≈ 96`. With c = 3 % you need only ~9. Reducing noise is cheaper than
adding repetitions.

### 4.3 Throughput vs latency under concurrency

If one process alone decodes at `r₁` tok/s and two processes time-slice, each gets at most `r₁/2` and the total at
most `r₁` (minus switching overhead). A batching process with `B = 2` reaches `≈ 2 · r₁ / (1 + ε)` where `ε` is the
relative step-time increase from the second sequence (small while memory-bound). Measured below: `r₁ = 227`,
time-sliced total `177` (−22 %), batched total `382` (+68 %).

## 5. Practical implementation

```bash
python tools/gpu_lock_run.py python modules/13-performance-engineering/code/bench_methodology.py
python tools/gpu_lock_run.py python modules/13-performance-engineering/code/concurrent_workloads.py
```

`bench_methodology.py` runs five parts (`--parts sync warmup stats thermal clocks`). Output on the reference machine
(one run; numbers are split into the subsections below):

### 5.1 Synchronisation

```text
GPU: NVIDIA RTX 1000 Ada Generation Laptop GPU  idle state: SM/mem MHz, temp, W = ['2310', '6001', '64', '17.75']
== sync: timing x @ x (4096^2 fp16) ==
no sync      :    0.170 ms   <- measures only the kernel LAUNCH
with sync    :    5.039 ms
CUDA events  :    5.050 ms   <- GPU-side time, excludes Python/launch overhead
```

Without synchronisation the 4096³ matmul "takes" 0.17 ms, implying 800 TFLOP/s — 25× the GPU's real peak. Any
benchmark showing impossible numbers should be checked for this first.

### 5.2 Warm-up

```text
== warmup: first 8 calls of a NEW shape (4095 x 4097 fp16 matmul), ms each ==
  12.56  10.44  9.65  9.15  8.94  8.79  8.78  8.69
  first / median(rest) = 1.4x
```

The first call of a new (deliberately unaligned) shape is 1.4× slower, and the time keeps falling for ~5 calls as the
clocks ramp up from the idle state. With `torch.compile` or CUDA-graph capture the first call is seconds (Lesson 8.3
measured 4.5–9.5 s first calls).

### 5.3 Repetitions and statistics

```text
== stats: 30 repetitions of 20 matmuls each (TFLOP/s per repetition) ==
  n=30 mean=16.41 median=16.54 stdev=1.69 95% CI = 16.41 +/- 0.63  min=14.25 max=22.45 CV=10.3%
```

A CV of 10 % on a pure matmul loop: the laptop's clocks move constantly. Min 14.3, max 22.5 — a single run could have
reported either. Report median and CI, never the best run alone (unless you clearly label it "peak burst").

### 5.4 Thermal and power behaviour

```text
== thermal: 30 s sustained fp16 matmul; nvidia-smi sampled every 2 s ==
    t s  SM MHz mem MHz temp C power W  throttle-reasons  TFLOP/s(window)
      0     945    7801     69   33.85  0x0000000000000004    nan
      2    1260    7001     70   36.50  0x0000000000000004  21.18
      4    1290    7001     70   37.74  0x0000000000000004  24.17
      6    1140    7801     70   38.30  0x0000000000000004  24.49
      8    1305    7001     71   38.36  0x0000000000000004  24.37
     ...
     27    1275    7001     72   36.95  0x0000000000000004  24.49
     29    1275    7001     72   37.56  0x0000000000000004  24.35
  mean TFLOP/s first 5 s = 23.06, last 5 s = 24.41  (+5.8%)
```

Throughout the run the active reason is `0x4` — **software power cap**: the GPU runs at ~37 W and holds the SM clock
at ~1,250–1,300 MHz, far below its 3,105 MHz maximum (`nvidia-smi --query-gpu=clocks.max.sm`). The idle sample at the
start of the script showed 2,310 MHz: short bursts run much faster than sustained work. This explains why Module 3
measured ~18 TFLOP/s in one session and why Lesson 13.1's roofline run measured 30 TFLOP/s in a short burst: *the
peak of a laptop GPU is a function of time and power*. Here throughput rose slightly after warm-up and then held
steady; in a hotter room, on battery, or with the CPU also loaded you would see it fall (thermal bits `0x20`/`0x40`).
Note also the memory clock alternating between 7,001 and 7,801 MHz — memory bandwidth, and therefore decode speed,
moves with it.

### 5.5 Concurrent workloads

```text
model=...qwen2.5-0.5b-instruct-q4_k_m.gguf decode 128 tokens, all layers on GPU
1 process alone                :   227.1 tok/s
2 processes concurrently       :    89.1 +    88.2 =   177.3 tok/s total
1 process, batch of 2 sequences:   382.5 tok/s total (batch 1 in the same tool: 228.9)
```

Two llama.cpp processes sharing the GPU each get 39 % of the single-process speed and together 22 % *less* than one
alone: time-slicing plus context switches, no weight-read sharing. One process decoding two sequences delivers 1.68×.
For multiple users, run **one** server with parallel slots (`llama-server -np`), never one process per user. And when
benchmarking, make sure nothing else is using the GPU: that is why the course's `tools/gpu_lock_run.py` exists.

### 5.6 Clock locking

```text
== clocks: try to lock SM clocks (nvidia-smi -lgc) ==
  exit=4: The current user does not have permission to change clocks for GPU 00000000:01:00.0.
```

On the Windows laptop clock locking is not available to a normal user (and often not supported at all on mobile GPUs
even as administrator). Strategy here: warm up to the sustained state, interleave A/B runs, record clocks and
throttle reasons, and report CIs.

### 5.7 A benchmark record template

Every number in this course is saved with `llmlab.measure.save_result(name, result, config)`, which appends the
config and the full `llmlab.hardware.collect()` snapshot (GPU, driver, CUDA, package versions, RAM) to a JSONL file.
Add the run conditions the snapshot cannot see:

```json
{"model": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "7ae5576", "format": "bf16", "runtime": "transformers 5.25.1",
 "prompt_tokens": 512, "new_tokens": 128, "sampling": "greedy", "batch": 1, "kv_dtype": "bf16",
 "attn": "sdpa", "warmup_runs": 3, "reps": 10, "statistic": "median + 95% CI",
 "power": "AC, Windows 'Best performance'", "clocks": "not locked; sustained ~1.27 GHz, reason 0x4"}
```

## 6. Performance implications

Methodology does not make anything faster; it decides whether the speed-ups you report are real. Rules of thumb
from this lesson's measurements (heuristic, reference laptop): expect ±10 % run-to-run noise, 1.4× first-call
penalties for new shapes, 25–30 % difference between burst and sustained compute, and 20–60 % slow-downs from any
concurrent GPU job. A claimed optimisation smaller than ~5 % on a laptop needs many interleaved repetitions to be
believed.

## 7. Experiments

1. Run `bench_methodology.py --parts thermal --thermal-seconds 300` on battery and on AC. Plot TFLOP/s and SM MHz over
   time. Which throttle bits appear?
2. Interleaving: write a loop that alternates config A (fp16 matmul 4096) and B (4095 shape) 20 times and compute the
   CI of the *difference*. Compare with running all A then all B.
3. Measure `time_generate` decode tok/s 10 times for Qwen2.5-0.5B and compute the CV. How many repetitions do you need
   for a ±2 % CI?
4. Concurrency: run `concurrent_workloads.py --n 512`. Does the time-sliced penalty change with longer runs?
5. Ollama vs llama.cpp fairness: list every setting you must match (Ollama defaults `num_ctx`, `num_batch`, flash
   attention, KV type) — then verify with `ollama show --modelfile` and the server log.

## 8. Common mistakes

- Timing without `synchronize()` or measuring the first call.
- Reporting the best of N runs as "the" result.
- Comparing a cold first request on one runtime with a warm run on another (Ollama loads the model on first use).
- Letting generation stop at EOS in one runtime and run to max tokens in another.
- Benchmarking while a browser plays video, a game runs, or another benchmark uses the GPU.
- Mixing "total tok/s" with "decode tok/s".
- Ignoring that the laptop was on battery or in a quiet/eco power mode.
- Reporting averages of ITL instead of percentiles: users feel the p99.

## 9. Best practices

- Warm up with the same shapes; repeat ≥ 5–10 times; report median + 95 % CI + CV.
- Separate prefill and decode metrics; report TTFT and ITL percentiles for serving.
- Record clocks, temperature, power and throttle reasons (`nvidia-smi --query-gpu=...`) during runs.
- Use one exclusive GPU per benchmark (lock files, scheduling).
- Save configs and hardware snapshots with every result (`save_result`).
- Prefer long, steady-state runs for capacity planning and short, warmed runs for micro-optimisations.

## 10. Knowledge checks

1. Why did the unsynchronised timing report 0.17 ms for a 5 ms matmul?
2. 20 runs, mean 41.0 tok/s, s = 2.0. Compute the 95 % CI (t₀.₉₇₅,₁₉ = 2.093).
3. Your benchmark shows throttle reason `0x4` throughout. What does it mean and what does it imply for comparing
   results across days?
4. Two processes each running a model on one GPU produced 177 tok/s total vs 227 alone. Explain.
5. List five settings you must match when comparing two runtimes' decode speed.
6. *Implementation:* add `--parts interleave` to `bench_methodology.py` that alternates two matmul shapes and reports
   the mean difference with its CI.

<details>
<summary>Answers</summary>

1. The call only enqueued the kernel; the CPU timer stopped before the GPU executed it.
2. Half-width = 2.093 × 2.0 / √20 = 2.093 × 0.447 = 0.94 → 41.0 ± 0.94 tok/s.
3. Software power cap: the GPU is power-limited, so clocks (and results) depend on power budget, temperature and what
   else draws power (CPU load, battery). Compare only runs with the same power state; prefer interleaved A/B runs.
4. Time-slicing: each process gets the GPU part of the time, no weight-read sharing, plus context-switch overhead;
   batching in one process shares each weight read across sequences.
5. Model + revision, weight format/quantization, prompt and output token counts, sampling (greedy), batch size,
   KV-cache dtype, context size, GPU layers, flash attention, warm state.
6. Loop `for i in range(n): tA = time(A); tB = time(B); diffs.append(tB − tA)`, then `summarize(diffs)`; the CI of
   the paired difference is much tighter than comparing two independent CIs.

</details>

## References

- NVIDIA, *CUDA C++ Best Practices Guide*, "Timing" (CUDA events): https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- PyTorch docs, CUDA semantics (asynchronous execution, streams, events): https://pytorch.org/docs/stable/notes/cuda.html
- NVIDIA NVML API reference, clock event reasons: https://docs.nvidia.com/deploy/nvml-api/group__nvmlClocksEventReasons.html
- `nvidia-smi --help-query-gpu` (installed driver 596.71) for field names used in `bench_methodology.py`.
- Hoefler, Belli. *Scientific Benchmarking of Parallel Computing Systems* (SC 2015): https://htor.inf.ethz.ch/publications/img/hoefler-scientific-benchmarking.pdf
- NVIDIA Multi-Process Service (MPS): https://docs.nvidia.com/deploy/mps/index.html

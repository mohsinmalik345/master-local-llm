# Final project — Local LLM optimization platform

> **Track notes:** pure Python, runs on every track (NVIDIA Linux/Windows, WSL2, Apple, CPU). Auto-detection reads
> `nvidia-smi` / PyTorch / macOS sysctl through `llmlab.hardware.collect()`; `--measure-bandwidth` needs CUDA.
> **Prerequisites:** M06 (VRAM model), M07 (KV cache), M09 (runtimes), M12 (evaluation), M13 (roofline), M14
> (multi-GPU), M16 (selection). Uses P3's estimator (`llmlab.vram`) and, if present, results from P2/P5/M12.
> **Effort:** 8–12 h.

## 1. Goal

Turn everything in the course into one tool that answers the seven questions an engineer faces before running a
model locally:

| Question | Where the answer comes from |
|---|---|
| Will it fit? | `llmlab.vram.estimate` per format, tried in order: full GPU → llama.cpp partial offload → CPU |
| Which quantization? | every format that fits, ranked by **quality tier first, then theoretical speed** |
| How much KV VRAM? | `llmlab.vram.kv_cache_bytes` for fp16 / q8_0 / q4_0 at several contexts × users |
| Which runtime? | rules of thumb from M09 and M16 (hardware kind, OS, format, users, use case) |
| What context? | `llmlab.vram.max_context` per format, capped by the model's native context |
| What to benchmark? | generated `llama-bench` / `llama-perplexity` commands + pointers to P5 and M12 |
| What accuracy trade-offs? | per-format notes; GGUF numbers are the ones `llama-quantize --help` prints |

It **does not** tell you that one quantization is "the best". It tells you which ones fit, what each costs in
memory and (theoretically) speed, what each is known to cost in accuracy on a reference model, and exactly what to
measure to decide on *your* model and task.

## 2. Background (what you already know, in one page)

- **Memory** (M06): `total = weights + KV + activations + fragmentation + runtime overhead`. Weights and KV are
  exact arithmetic; activations/overhead are calibrated heuristics (0.6 GiB per GPU here, 0.3 GiB for CPU).
- **KV cache** (M07): `2 × layers × kv_heads × head_dim × bytes × tokens × users`. Llama-3.1-8B: 128 KiB per
  token at fp16, so 16 384 tokens = 2.00 GiB — the table below shows it.
- **Decode speed** (M03/M13): one generated token reads every active weight once plus the whole KV cache, so
  `tok/s ≤ bandwidth / bytes_per_token`. This is an **upper bound**; real engines reach roughly 50–85 % of it.
- **Partial offload** (M10): when weights exceed VRAM, llama.cpp `-ngl N` keeps N layers on the GPU and the rest in
  system RAM. Each token then reads the CPU-side bytes at *RAM* bandwidth, which dominates:
  `t_token = bytes·f / BW_gpu + bytes·(1−f) / BW_ram` with `f = N / layers`.
- **Multi-GPU** (M14): layer split (llama.cpp `-sm layer`, pipeline) does not speed up a single stream — GPUs take
  turns, so the bound equals one GPU's. Tensor parallelism (vLLM `--tensor-parallel-size`) reads both GPUs' halves
  at once: ideal bound = 2× minus all-reduce time. It requires attention heads divisible by the GPU count.
- **Accuracy** (M05/M12): the reference numbers are the perplexity increases that the installed llama.cpp
  (b12952) prints in `llama-quantize --help`, measured on Llama-3-8B / wikitext-2:

  | Q8_0 | Q6_K | Q5_K_M | Q4_K_M | Q4_K_S | Q3_K_M | Q2_K |
  |---|---|---|---|---|---|---|
  | +0.0026 | +0.0217 | +0.0569 | +0.1754 | +0.2689 | +0.6569 | +3.5199 |

  They are one model on one dataset. Smaller models (< 3B) and maths/code tasks degrade more per bit; that is why
  the plan always ends with *your* evaluation.

## 3. Architecture

```
          ┌─────────────── inputs ────────────────┐
          │ model: EXAMPLES name | HF repo | manual│   load_model_spec()  (HF: config.json only)
          │ hardware: auto | nvidia | apple | cpu  │   detect_hardware(llmlab.hardware.collect())
          │ workload: context, users, KV dtype     │
          └───────────────────┬────────────────────┘
                              ▼
   platform_core.analyze(spec, hw, context, users, kv_dtype, use_case, native_ctx)   ← pure function
     for each format in QUANTS (filtered by hardware: no AWQ/GPTQ/FP8/NF4 on CPU/Apple):
        _placement()   gpu → partial (GGUF only) → cpu        (llmlab.vram.estimate with a budget)
        gpu_layers()   -ngl estimate for partial offload
        max_context()  llmlab.vram.max_context, capped by native context
        decode_bounds() llmlab.vram.decode_tok_s_upper_bound (+ partial / layer-split / TP variants)
        runtimes()     M09/M16 rules
     rank: placement (gpu < partial < cpu) → quality tier → theoretical speed
     answers(), kv_table(), bench_plan()
                              ▼
     cli.py  (text or --json)          app.py (Streamlit)       load_measured(): P2/P5/M12 JSONL results
```

Files:

| File | Role |
|---|---|
| `platform_core.py` | all logic, pure functions (only `load_model_spec` and `load_measured` do I/O) |
| `cli.py` | argparse front end; `--json` dumps the whole analysis |
| `app.py` | Streamlit UI over the same `analyze()` |
| `../../tests/test_platform.py` | 9 fast tests (no network, no model loads), including a headless render of the app |

## 4. Step-by-step build

1. **Hardware model.** `Hardware(kind, gpu_vram_gib, n_gpus, gpu_bandwidth_gbs, ram_gib, ram_bandwidth_gbs, os,
   compute_capability)`. Apple's GPU budget defaults to 70 % of unified memory (macOS's default wired limit is
   ~65–75 %, see `llmlab.hardware.apple_info`). Bandwidth is *not* auto-detectable portably: pass the datasheet
   value, or `--measure-bandwidth` (device-copy bandwidth, ~70 % of datasheet on the reference machine). When no
   bandwidth is given, the speed columns are left empty rather than guessed.
2. **Model spec.** EXAMPLES names map to `llmlab.vram.EXAMPLES`; a repo id downloads `config.json` with
   `huggingface_hub.hf_hub_download` and runs `llmlab.vram.from_hf_config` (gated, missing and offline cases give
   clear errors); `--manual` takes ModelSpec fields as JSON.
3. **Placement per format.** Budgets: GPU = `n_gpus × VRAM`, overhead `0.6 × n_gpus`; partial = VRAM + (RAM − 4 GiB
   OS reserve); CPU = RAM − 4 GiB. Partial offload is only considered for GGUF (llama.cpp's mechanism); the CPU path
   for GGUF and BF16.
4. **`-ngl` estimate.** Average per-layer bytes (weights without embeddings + that layer's share of the KV cache);
   the fixed GPU cost is CUDA context + activations for a 512-token micro-batch + the output head (llama.cpp keeps
   `token_embd` in RAM). Capped at `layers − 1` because full placement was already judged not to fit.
5. **Speed bounds.** Single GPU: the roofline. Multi-GPU: `layer_split` (= one GPU) and `tensor_parallel_ideal`
   (= n × one GPU, before all-reduce cost). Partial: the two-bandwidth formula above. CPU: RAM bandwidth.
6. **Ranking.** Placement first (a model that fits in VRAM beats any offload), then quality tier, then speed.
7. **Answers + plan.** The benchmark plan uses only flags verified in `llama-bench --help` / `llama-perplexity
   --help` of b12952: `-m -ngl -fa -p -n -d -ctk -ctv -r -o -sm -ts`, `-f -c --chunks --kl-divergence-base
   --kl-divergence`. Quantized V cache needs flash attention in llama.cpp, hence `-fa on`.
8. **Measured results.** `load_measured` reads `quant_lab`, `inference_benchmark`, `eval_framework` JSONL files via
   `llmlab.measure.load_results`, keeps the records whose config mentions the model, and flattens nested dicts so
   any record shape becomes a table row.

## 5. How to run

```bash
cd projects/final-optimization-platform
PY=~/llm-lab/venv/Scripts/python          # Linux/macOS: your venv's python

# A hypothetical 8 GiB card (RTX 4060-class: 272 GB/s datasheet) with 32 GiB of RAM at ~60 GB/s
$PY cli.py --model Llama-3.1-8B --hw nvidia --vram 8 --gpu-bandwidth 272 --ram 32 --ram-bandwidth 60 \
           --cc 8.9 --os windows --context 16384

# Any Hugging Face model (downloads config.json only)
$PY cli.py --model Qwen/Qwen2.5-7B-Instruct --hw nvidia --vram 24 --gpu-bandwidth 1008 --users 8 --use-case serve

# This machine: auto-detect + measure GPU bandwidth (uses the GPU, so take the lab lock; run from the course root)
$PY tools/gpu_lock_run.py $PY projects/final-optimization-platform/cli.py --hw auto --measure-bandwidth

# The UI
$PY -m streamlit run app.py                       # http://localhost:8501
$PY -m streamlit run app.py --server.headless true --server.port 8599   # no browser

# Tests (from the course root)
$PY -m pytest tests/test_platform.py -q
```

The bandwidth figures for the hypothetical cards above (272 GB/s, 936/1008 GB/s) are datasheet values; RAM
bandwidths (60–80 GB/s) are assumptions for dual-channel DDR5 — measure yours (M03) and pass the real number.

## 6. Expected output (reference machine)

All outputs below were produced on the reference machine (RTX 1000 Ada 6 GiB, Core Ultra 7 165H, 32 GB RAM,
Windows 11, Python 3.11.9, llmlab 0.1.0). Only the last scenario describes the reference machine itself; the
others are hypothetical hardware described on the command line.

### 6.1 Llama-3.1-8B, 8 GiB GPU, 16K context (Checkpoint 2 of the roadmap)

```text
MODEL     Llama-3.1-8B  params=8.03B layers=32 kv_heads=8 native_ctx=131072
HARDWARE  custom kind=nvidia 1x8.0 GiB gpu_bw=272.0 GB/s ram=32 GiB ram_bw=60.0 GB/s os=windows
REQUEST   context=16384 users=1 kv=fp16 use=chat

WILL IT FIT          Yes, fully in VRAM from iq4_xs down (4 formats).
WHICH QUANT          Highest quality that fits: iq4_xs (small loss). Ranked list below; pick lower bit-widths only to buy context, users or speed you have measured you need.
KV VRAM              2.00 GiB for 16384 tokens x 1 user(s) at fp16; 128 KiB/token at fp16.
WHICH RUNTIME        llama.cpp / llama-server (alternatives: Ollama).
WHAT CONTEXT         iq4_xs: up to 26112 tokens per user; q2_k: up to 35584 (memory limit, 1 user(s), KV fp16).
WHAT TO BENCHMARK    Decode tok/s and TTFT at depth 0 and at your real context, the top 2-3 formats, KV f16 vs q8_0; then perplexity/KL-divergence vs a 16-bit baseline (plan below).
ACCURACY TRADEOFFS   iq4_xs: Non-linear 4.25 bpw; best with an importance matrix; close to Q4_K_S quality. | q4_k_m: +0.1754 ppl @ Llama-3-8B: the common 'sweet spot'; small but measurable loss, larger on small (<3B) models and on maths/code. | q3_k_m: +0.6569 ppl @ Llama-3-8B: noticeable degradation; use only to fit a bigger model. | q2_k: +3.5199 ppl @ Llama-3-8B: severe loss; a smaller model at 4-bit is usually better.

RANKED FORMATS (quality tier first, then speed; decode = THEORETICAL upper bound, real engines reach ~50-85%)
format         quality          placement      weights     KV   total  budget  max_ctx  decode tok/s bound
iq4_xs         small loss       gpu               3.97   2.00    6.73     8.0    26112  gpu=42.4
q4_k_m         small loss       gpu               4.53   2.00    7.29     8.0    21760  gpu=38.8
q3_k_m         noticeable loss  gpu               3.66   2.00    6.42     8.0    28672  gpu=44.8
q2_k           severe loss      gpu               2.77   2.00    5.53     8.0    35584  gpu=53.1
q8_0           near-lossless    partial ngl=24    7.95   2.00   11.01    36.0   131072  partial_offload=13.5
q5_k_m         very small loss  partial ngl=31    5.33   2.00    8.39    36.0   131072  partial_offload=31.1
q6_k           very small loss  partial ngl=30    6.13   2.00    9.19    36.0   131072  partial_offload=25.5
bf16           reference        cpu              14.96   2.00   17.42    28.0    98816  cpu=3.3
fp8            near-lossless    does not fit      8.46   2.00   11.22       -        0  -
awq-int4-g128  small loss       does not fit      5.33   2.00    8.09       -        0  -
gptq-int4-g128 small loss       does not fit      5.33   2.00    8.09       -        0  -
nf4            small loss       does not fit      5.31   2.00    8.07       -        0  -

KV CACHE (GiB, 1 user(s))        fp16     q8_0     q4_0
      2048 tokens                0.250    0.133    0.070
      8192 tokens                1.000    0.531    0.281
     16384 tokens                2.000    1.062    0.562
     32768 tokens                4.000    2.125    1.125
    131072 tokens               16.000    8.500    4.500

BENCHMARK PLAN
  1. speed: iq4_xs
     llama-bench.exe -m <models>/Llama-3.1-8B-IQ4_XS.gguf -ngl 99 -fa on -p 512 -n 128 -d 0,16384 -ctk f16,q8_0 -ctv f16,q8_0 -r 5 -o jsonl
  2. speed: q4_k_m
     llama-bench.exe -m <models>/Llama-3.1-8B-Q4_K_M.gguf -ngl 99 -fa on -p 512 -n 128 -d 0,16384 -ctk f16,q8_0 -ctv f16,q8_0 -r 5 -o jsonl
  3. speed: q3_k_m
     llama-bench.exe -m <models>/Llama-3.1-8B-Q3_K_M.gguf -ngl 99 -fa on -p 512 -n 128 -d 0,16384 -ctk f16,q8_0 -ctv f16,q8_0 -r 5 -o jsonl
  4. accuracy baseline (16-bit logits; needs RAM for the fp16 file)
     llama-perplexity.exe -m <models>/Llama-3.1-8B-FP16.gguf -f wiki.test.raw -c 512 --chunks 100 --kl-divergence-base base_logits.kld
  5. accuracy: iq4_xs vs baseline
     llama-perplexity.exe -m <models>/Llama-3.1-8B-IQ4_XS.gguf -f wiki.test.raw -c 512 --chunks 100 --kl-divergence-base base_logits.kld --kl-divergence
  6. accuracy: q4_k_m vs baseline
     llama-perplexity.exe -m <models>/Llama-3.1-8B-Q4_K_M.gguf -f wiki.test.raw -c 512 --chunks 100 --kl-divergence-base base_logits.kld --kl-divergence
  7. accuracy: q3_k_m vs baseline
     llama-perplexity.exe -m <models>/Llama-3.1-8B-Q3_K_M.gguf -f wiki.test.raw -c 512 --chunks 100 --kl-divergence-base base_logits.kld --kl-divergence
  8. end-to-end latency/throughput harness
     projects/p5-inference-benchmark/ -- see that project's README for flags
  9. task accuracy (your use case)
     modules/12-evaluation/ (quantization evaluation framework) -- see its README for flags

MEASURED RESULTS (from ~/llm-lab/results)
  quant_lab: 0 record(s)
  inference_benchmark: 0 record(s)
  eval_framework: 0 record(s)
```

How to read it:

- **Q4_K_M fits with 16K context** (7.29 of 8 GiB) — the answer to Checkpoint 2 — but with only 0.7 GiB headroom;
  IQ4_XS buys ~4K more tokens of context. Q5_K_M/Q6_K/Q8_0 need partial offload, and the bound shows the price:
  Q8_0 with 24 of 32 layers on the GPU is bounded at 13.5 tok/s vs 38.8 for Q4_K_M fully on the GPU, because a
  quarter of the bytes are read at 60 GB/s instead of 272 GB/s.
- **AWQ/GPTQ/NF4 do not fit where Q4_K_M does**, although all are "4-bit": they keep the 128 256 × 4096 embedding
  *and* lm_head in 16-bit (2 GiB together), which GGUF quantizes. That is the byte-level difference M05 teaches.
- **The KV table** is the long-context story: 128K tokens at fp16 is 16 GiB — twice the whole GPU — and still
  8.5 GiB at q8_0. Long context on 8 GiB needs a smaller model or KV in RAM.

### 6.2 Llama-3.1-70B on 2 × 24 GiB (hypothetical, 936 GB/s each), 16K context — ranked formats

```text
format         quality          placement      weights     KV   total  budget  max_ctx  decode tok/s bound
iq4_xs         small loss       gpu              34.91   5.00   41.48    48.0    36608  layer_split=21.8, tensor_parallel_ideal=43.7
nf4            small loss       gpu              36.80   5.00   43.37    48.0    30720  layer_split=20.9, tensor_parallel_ideal=41.7
awq-int4-g128  small loss       gpu              37.03   5.00   43.60    48.0    29952  layer_split=20.7, tensor_parallel_ideal=41.5
gptq-int4-g128 small loss       gpu              37.03   5.00   43.60    48.0    29952  layer_split=20.7, tensor_parallel_ideal=41.5
q4_k_m         small loss       gpu              39.83   5.00   46.40    48.0    21248  layer_split=19.4, tensor_parallel_ideal=38.9
q3_k_m         noticeable loss  gpu              32.11   5.00   38.68    48.0    45312  layer_split=23.5, tensor_parallel_ideal=47.0
q2_k           severe loss      gpu              24.31   5.00   30.88    48.0    69632  layer_split=29.7, tensor_parallel_ideal=59.5
q8_0           near-lossless    partial ngl=50   69.81   5.00   76.68   108.0   113920  partial_offload=2.3
q5_k_m         very small loss  partial ngl=73   46.81   5.00   53.68   108.0   131072  partial_offload=8.7
q6_k           very small loss  partial ngl=64   53.90   5.00   60.77   108.0   131072  partial_offload=4.7
bf16           reference        does not fit    131.41   5.00  137.38       -        0  -
fp8            near-lossless    does not fit     67.66   5.00   73.63       -        0  -
```

The two speed columns are the M14 lesson in one line: llama.cpp's default layer split gives ~20 tok/s at best for
one stream, tensor parallelism up to ~2× that *before* all-reduce costs, which over PCIe are significant.

### 6.3 Llama-3.1-70B on a CPU-only box with 32 GiB RAM (~60 GB/s), 4K context

```text
WILL IT FIT          Only with cpu placement (q2_k).
WHICH QUANT          Highest quality that fits: q2_k (severe loss). Ranked list below; pick lower bit-widths only to buy context, users or speed you have measured you need.
KV VRAM              1.25 GiB for 4096 tokens x 1 user(s) at fp16; 320 KiB/token at fp16.
WHICH RUNTIME        llama.cpp (CPU, GGUF) (alternatives: Ollama).
WHAT CONTEXT         q2_k: up to 9984 tokens per user (memory limit, 1 user(s), KV fp16).
...
q2_k           severe loss      cpu              24.31   1.25   26.04    28.0     9984  cpu=2.2
```

Fits — technically. At ≤ 2.2 tok/s (bound) and +3.5 perplexity on the 8B reference, the accuracy note's advice
("a smaller model at 4-bit is usually better") is the real answer: Qwen2.5-32B or a 14B at Q4_K_M.

### 6.4 Qwen2.5-32B on one 24 GiB GPU (1008 GB/s), 4 users × 32K context, `--use-case serve`

```text
WILL IT FIT          Only with partial placement (q8_0, about -ngl 22 of 64 layers on the GPU).
KV VRAM              32.00 GiB for 32768 tokens x 4 user(s) at fp16; 256 KiB/token at fp16.
```

Four users at 32K need 32 GiB of KV — more than the GPU — so nothing fits fully; every format is pushed to partial
offload at 2.7–7.6 tok/s (bound). With 1 user × 16K the same GPU fits IQ4_XS…Q4_K_M fully (Q4_K_M 23.40 GiB,
≤ 41.7 tok/s). The fix for multi-user is KV precision (`--kv-dtype q8_0` halves it), fewer/shorter sessions, or a
second GPU — which is exactly what the capacity-planning lesson (M15.5) computes.

### 6.5 This machine, auto-detected, bandwidth measured

Command (course root): `python tools/gpu_lock_run.py python projects/final-optimization-platform/cli.py --hw auto --measure-bandwidth --context 8192` (default model `Qwen/Qwen2.5-0.5B-Instruct`, config.json from the HF cache).

```text
MODEL     Qwen/Qwen2.5-0.5B-Instruct  params=0.49B layers=24 kv_heads=2 native_ctx=32768
HARDWARE  NVIDIA RTX 1000 Ada Generation Laptop GPU kind=nvidia 1x6.0 GiB gpu_bw=137.5136593789458 GB/s ram=31 GiB ram_bw=None GB/s os=windows
REQUEST   context=8192 users=1 kv=fp16 use=chat

WILL IT FIT          Yes, fully in VRAM from bf16 down (12 formats).
WHICH QUANT          Highest quality that fits: bf16 (reference). Ranked list below; pick lower bit-widths only to buy context, users or speed you have measured you need.
KV VRAM              0.09 GiB for 8192 tokens x 1 user(s) at fp16; 12 KiB/token at fp16.
WHICH RUNTIME        Transformers (single user, research) (alternatives: vLLM (Linux/WSL2, not native Windows), llama.cpp with a BF16/F16 GGUF).
WHAT CONTEXT         bf16: up to 32768 tokens per user; q2_k: up to 32768 (memory limit, 1 user(s), KV fp16).
WHAT TO BENCHMARK    Decode tok/s and TTFT at depth 0 and at your real context, the top 2-3 formats, KV f16 vs q8_0; then perplexity/KL-divergence vs a 16-bit baseline (plan below).
ACCURACY TRADEOFFS   bf16: Reference quality (the checkpoint as trained). 2 bytes/weight. | q8_0: +0.0026 ppl @ Llama-3-8B: indistinguishable from 16-bit in practice. | fp8: Near-lossless in published FP8 results for 7B+ models; native FP8 math needs compute capability >= 8.9 (Ada/Hopper/Blackwell). Verify on your eval set. | q5_k_m: +0.0569 ppl @ Llama-3-8B: very small loss. Small (<3B) models lose more per bit than these 8B numbers.

RANKED FORMATS (quality tier first, then speed; decode = THEORETICAL upper bound, real engines reach ~50-85%)
format         quality          placement      weights     KV   total  budget  max_ctx  decode tok/s bound
bf16           reference        gpu               0.92   0.09    1.64     6.0    32768  gpu=126.3
q8_0           near-lossless    gpu               0.49   0.09    1.21     6.0    32768  gpu=219.8
fp8            near-lossless    gpu               0.59   0.09    1.30     6.0    32768  gpu=188.2
q5_k_m         very small loss  gpu               0.33   0.09    1.05     6.0    32768  gpu=303.8
q6_k           very small loss  gpu               0.38   0.09    1.09     6.0    32768  gpu=271.8
iq4_xs         small loss       gpu               0.24   0.09    0.96     6.0    32768  gpu=378.7
q4_k_m         small loss       gpu               0.28   0.09    1.00     6.0    32768  gpu=343.7
nf4            small loss       gpu               0.43   0.09    1.14     6.0    32768  gpu=246.6
awq-int4-g128  small loss       gpu               0.43   0.09    1.14     6.0    32768  gpu=246.1
gptq-int4-g128 small loss       gpu               0.43   0.09    1.14     6.0    32768  gpu=246.1
q3_k_m         noticeable loss  gpu               0.22   0.09    0.94     6.0    32768  gpu=402.0
q2_k           severe loss      gpu               0.17   0.09    0.89     6.0    32768  gpu=485.2

KV CACHE (GiB, 1 user(s))        fp16     q8_0     q4_0
  ...
```

Detected: 1 × 6.0 GiB, compute capability 8.9, 31 GiB RAM, Windows; measured device-copy bandwidth 137.5 GB/s (datasheet 192 GB/s). RAM bandwidth is not detectable, so the CPU bound is omitted. Everything fits: for a 0.5B model the question is not memory but quality vs speed — and the note *Small (<3B) models lose more per bit* is why P2 measures it. The plan uses the real GGUF paths found in `~/llm-lab/models/gguf` (q8_0, fp16) and placeholders for files you have not downloaded yet.

### 6.6 The Streamlit app

`streamlit run app.py --server.headless true --server.port 8599` started on the reference machine and
`GET /_stcore/health` returned `ok`; the server was then stopped. `tests/test_platform.py` also renders the script
headless with `streamlit.testing.v1.AppTest` (no exceptions; 5 sections, 2 tables, 9 command blocks for the default
Llama-3.1-8B / 8 GiB inputs).

```text
$ ~/llm-lab/venv/Scripts/python -m pytest tests/test_platform.py -q
.........                                                                [100%]
9 passed in 2.25s
```

## 7. Limitations (read before trusting a number)

- **Estimates, not measurements.** Activations/overhead are calibrated on one machine (M06.3); the `-ngl` estimate
  uses average layer size; llama.cpp's own `--fit` (on by default in b12952) and its load log are the ground truth.
- **Speeds are rooflines.** They ignore compute (prefill), kernel efficiency, and, for tensor parallelism, the
  all-reduce time that M14 shows can dominate over PCIe.
- **Quality tiers are heuristic.** The GGUF perplexity deltas come from one 8B model; IQ4_XS, AWQ, GPTQ, NF4 and FP8
  have no number in that table and are placed by published results (see References). Rank order *within* a tier is
  by speed only.
- **Runtime rules are rules of thumb**, not benchmarks; vLLM is not installed here, so its benchmark command is
  marked unverified.

## 8. Extension ideas

1. Calibrate: read `inference_benchmark` results and fit an efficiency factor (measured / bound) per runtime, then
   show "expected tok/s" next to the bound.
2. Read the GGUF file directly (`gguf` package) for exact weight bytes instead of average bits per weight.
3. Add MoE expert offload (`--n-cpu-moe`) placement for models like Qwen3-30B-A3B.
4. Tensor-parallel all-reduce cost model from M14 (link bandwidth/latency inputs) to turn `tensor_parallel_ideal`
   into a realistic bound.
5. Add vLLM FP8 KV and paged-block granularity to the capacity model; add a "users at target tok/s" solver (M15.5).
6. Export the report as Markdown for a design review.

## 9. Evaluation rubric

| Criterion | Weight | Excellent |
|---|---|---|
| Correctness of the memory model | 25 % | KV/weight numbers match `llmlab.vram` exactly; tests cover fit, ngl, CPU-only, multi-GPU, nothing-fits |
| Honesty of predictions | 20 % | every speed labelled as a theoretical bound; estimates vs measurements kept separate |
| Decision quality | 20 % | ranking never declares a universal best; runtime rules justified; head-divisibility and native-context warnings |
| Benchmark plan | 15 % | commands use only verified flags and run unchanged on the learner's machine |
| Measured-vs-predicted view | 10 % | P2/P5/M12 results shown beside predictions, robust to record shape |
| Code quality | 10 % | pure core, thin UIs, clear errors for gated/offline/unknown models |

## References

- llama.cpp `llama-quantize --help`, `llama-bench --help`, `llama-perplexity --help` (build b12952, installed in
  `~/llm-lab/llama.cpp`) — source of the GGUF perplexity deltas and every flag used.
- llama.cpp repository: https://github.com/ggml-org/llama.cpp
- Frantar et al., *GPTQ* (2022): https://arxiv.org/abs/2210.17323
- Lin et al., *AWQ* (2023): https://arxiv.org/abs/2306.00978
- Dettmers et al., *QLoRA* (NF4) (2023): https://arxiv.org/abs/2305.14314
- Dettmers & Zettlemoyer, *The case for 4-bit precision: k-bit inference scaling laws* (2022):
  https://arxiv.org/abs/2212.09720
- Huang et al., *How Good Are Low-bit Quantized LLaMA3 Models? An Empirical Study* (2024):
  https://arxiv.org/abs/2404.14047
- Streamlit app testing (`streamlit.testing.v1.AppTest`): https://docs.streamlit.io/develop/api-reference/app-testing
- Hugging Face Hub `hf_hub_download`: https://huggingface.co/docs/huggingface_hub/guides/download

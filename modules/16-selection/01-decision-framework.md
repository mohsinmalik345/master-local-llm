# Lesson 16.1 — Decision framework

> **Track notes:** The calculator (`code/profile_table.py`) is pure Python and runs on every track (NVIDIA
> Linux / NVIDIA Windows / WSL2 / Apple / CPU) in under a second. The measurement script (`code/bench_quants.py`)
> needs the llama.cpp binaries; on CPU-only machines run it with `--ngl 0`; on Apple Silicon the Metal build of
> llama.cpp works unchanged. Nothing in this lesson needs more than the 6 GiB reference GPU: decisions for larger
> hardware are computed, and the computations are labelled as such.
> **Prerequisites:** M05 (quantization formats), M06 (VRAM model), M07 (KV cache), M09 (runtimes), M12
> (evaluation), M13 (roofline / benchmarking). M14 and M15 help for the multi-GPU and serving rows.
> **Effort:** 2–3 hours.

## 1. Learning objectives

After this lesson you can:

1. State the question a model/hardware choice actually answers — *maximise task quality subject to memory,
   latency, throughput and operational constraints* — and turn a vague request ("make it run on my laptop") into
   those constraints with numbers.
2. Compare 4-, 5-, 6- and 8-bit weights using published divergence data (KL divergence, top-token agreement,
   perplexity) and explain why the same bit-width hurts some models and tasks more than others.
3. Choose between FP16 and BF16 for a given GPU and model, and explain the one failure mode that matters (FP16
   overflow).
4. Decide whether to spend your quantization budget on the **weights** or the **KV cache**, using the context
   length at which the KV cache becomes larger than the weights.
5. Decide CPU vs GPU vs hybrid, single vs multi-GPU, and llama.cpp vs vLLM vs Ollama (vs Transformers) from the
   workload, not from preference.
6. Argue, with evidence and caveats, when a larger model at ~4 bits beats a smaller model at 16 bits in the same
   memory — and when it does not.
7. Produce, for any (model, hardware) pair, the fit / KV / max-context / decode-bound table with
   `profile_table.py`, and know which numbers in it are exact and which are heuristics or upper bounds.

## 2. Conceptual explanation

### 2.1 The decision is an optimisation problem, not a ranking

Engineers new to local LLMs often ask "which quantization is best?" There is no answer to that question,
because "best" is not a property of a format. It is a property of a **(model, task, hardware, workload)**
combination. The useful question is:

> Maximise **task quality** subject to: weights + KV cache + activations + runtime overhead ≤ **memory budget**;
> time-to-first-token ≤ **TTFT target**; per-user decode speed ≥ **tokens/s target**; total throughput ≥
> **load**; and the stack must run on the **platform** you operate (OS, drivers, containers, team skills).

Every term in that sentence is a number you can write down before you download anything:

| Constraint | How to quantify it | Where it was taught |
|---|---|---|
| Task quality | A small, fixed evaluation set for *your* task (accuracy, pass@1, judge score) plus a cheap fidelity metric (KL divergence vs the 16-bit model, perplexity) | M12 |
| Memory budget | VRAM (or unified memory / RAM) minus what the desktop, driver and other processes use | M06 |
| Context | Longest prompt + generated tokens a single request must hold | M07 |
| Concurrency | Simultaneous sequences that must be resident (users × requests in flight) | M15 |
| Latency | TTFT (prefill speed) and inter-token latency (decode speed) targets | M13 |
| Platform | Windows / Linux / macOS, container or not, who maintains it | M09, M15 |

**Definitions used below.**
*Bits per weight (bpw)*: storage bits per parameter including scales and block metadata (Q4_K_M is ~4.85 bpw,
not 4). *KL divergence (KLD)*: how far the quantized model's next-token probability distribution is from the
16-bit model's, averaged over a text; 0 means identical. *Top-token agreement* ("same top p" in llama.cpp): the
fraction of positions where both models put the highest probability on the same token. *Perplexity (PPL)*:
exp(mean negative log-likelihood) of a reference text; lower is better, but a quantized model can have a
near-identical PPL while still disagreeing on many individual tokens — that is why KLD is the better fidelity
metric (M12, lesson 12.1). *Decode bound*: the memory-bandwidth roofline for generating one token: every step
must stream all active weights plus the KV cache from memory once (M03 lesson 3.4, M13 lesson 13.1).

### 2.2 The seven questions, in order

```mermaid
flowchart TD
    Q1[1. What task and quality bar?<br/>build the eval set first] --> Q2[2. Memory budget?<br/>VRAM / unified / RAM minus margin]
    Q2 --> Q3[3. Context per request?]
    Q3 --> Q4[4. Concurrent sequences?]
    Q4 --> Q5{Fits at 8-bit<br/>with KV + overhead?}
    Q5 -- yes --> A[Profile A candidate:<br/>8-bit or 16-bit]
    Q5 -- no --> Q6{Fits at 4-6 bit?}
    Q6 -- yes --> B[Profile B: Q4_K_M-Q6_K / AWQ / GPTQ<br/>consider a LARGER model at 4-bit]
    Q6 -- no --> Q7{KV dominates?<br/>context > W / kv_per_token}
    Q7 -- yes --> E[Quantize KV to 8-bit, cut context,<br/>Profile E]
    Q7 -- no --> F[Offload: -ngl / MoE experts to CPU<br/>Profile F, or go below 4 bits: Profile C]
    A --> R[Pick runtime by workload:<br/>1 user -> llama.cpp/Ollama<br/>many users -> vLLM/SGLang]
    B --> R
    E --> R
    F --> R
    R --> V[Measure: llama-bench + eval set + KLD.<br/>Prediction vs measurement gap explained?]
```

The order matters. Choosing the runtime first ("we use Ollama") or the format first ("we use 4-bit") silently
fixes the answer to later questions. Quality is first because it is the only constraint that can veto every
other choice: a configuration that is fast and fits but fails your eval is not a candidate.

### 2.3 Bit-width: 4 vs 5 vs 6 vs 8 bits

The best public, reproducible measurements for llama.cpp formats are the KL-divergence scoreboards in the
llama.cpp perplexity tool README (Llama-3-8B, Wikitext-2 test set, RTX 4090). Selected rows, with the PPL
change computed from the published PPL values (FP16 PPL = 6.2332):

| Format | Size GiB | PPL | ΔPPL vs FP16 | Mean KLD | Top-token agreement |
|---|---|---|---|---|---|
| f16 | 14.97 | 6.2332 | — | ~0 | — |
| q8_0 | 7.96 | 6.2343 | +0.02 % | 0.0014 | 97.7 % |
| q6_K | 6.14 | 6.2534 | +0.32 % | 0.0055 | 96.0 % |
| q5_K_M | 5.33 | 6.2886 | +0.89 % | 0.0108 | — |
| q4_K_M (imatrix) | 4.58 | 6.3829 | +2.40 % | 0.0282 | — |
| q4_K_M | 4.58 | 6.4071 | +2.79 % | 0.0313 | 91.9 % |
| q4_0 | 4.34 | 6.7001 | +7.49 % | 0.0719 | — |
| q3_K_M | 3.74 | 6.8885 | +10.5 % | 0.1019 | — |
| q2_K | 2.96 | 9.7516 | +56.4 % | 0.4451 | 71.1 % |
| iq2_XXS (imatrix) | 2.24 | 14.0918 | +126 % | 0.8120 | — |

How to read it:

- **8-bit (q8_0, INT8, FP8)** is close to indistinguishable from 16-bit on fidelity metrics: the top token
  differs at ~2 % of positions, mostly where the model was nearly undecided anyway. Independent evidence on
  vLLM-style formats agrees: Kurtic et al. (2024) report FP8 weights+activations as "effectively lossless across
  all model scales" and well-tuned INT8 at 1–3 % accuracy degradation.
- **6-bit (q6_K)** is the "near-lossless" tier: KLD four times that of q8_0 but still tiny, at 77 % of q8_0's
  size.
- **5-bit (q5_K_M)** roughly doubles KLD again; on most chat and knowledge tasks it is hard to tell apart from
  8-bit in blind use, but it is measurably different.
- **~4.5–4.9-bit (q4_K_M, AWQ/GPTQ int4 g128, NF4)** is the knee of the curve: every bit below this point costs
  much more quality per byte saved. The top token now changes at ~8 % of positions. On easy tasks this is
  invisible; on long chains of reasoning (math, code) small per-token deviations compound and you *must* measure.
  Kurtic et al. found well-tuned W4A16 (4-bit weights, 16-bit activations) "rivaling 8-bit" on their benchmarks —
  note the qualifier "well-tuned" (GPTQ/AWQ with calibration, group size 128).
- **3-bit and below** degrade fast and unevenly. q2_K raises Llama-3-8B's PPL by 56 % and changes the top token
  at almost 3 positions in 10. Importance-matrix ("imatrix") calibration (M05, lesson 5.5) helps every K-quant and
  is mandatory for IQ2/IQ3 types, but it does not change the shape of the curve.

**The same bit-width hurts some models more.** The same README compares Llama-2-7B and Llama-3-8B: at q4_K_M,
KLD is 0.0127 (Llama-2) vs 0.0313 (Llama-3); at q2_K, 0.109 vs 0.445; top-token agreement at q2_K is 85.6 % vs
71.1 %. Llama-3 was trained on far more tokens (~15T vs ~2T). Ouyang et al. (2024) fit scaling laws over 1,500+
quantized checkpoints and find exactly this pattern: *models trained on more tokens per parameter lose more to
low-bit quantization*, and larger models lose less. Huang et al. (2024) report non-negligible degradation for
LLaMA-3 at low bit-widths in a systematic study. Practical consequence: a quantization verdict for one model
family does not transfer to the next one — re-measure when you change models.

**The same bit-width hurts some tasks more** (*heuristic, well-supported*): tasks where one wrong token ruins the
output — arithmetic, code, structured output (JSON), exact retrieval from long context — are more sensitive than
open-ended chat. Small models (≤ 3B) are more sensitive than large ones because each weight carries more of the
model's capacity.

### 2.4 FP16 vs BF16

Both are 16-bit, 2 bytes per element, so memory and bandwidth cost are identical. The difference is the split
between exponent and mantissa (M04, lesson 4.1):

| | Sign | Exponent | Mantissa | Max finite | Relative precision (ulp at 1.0) |
|---|---|---|---|---|---|
| FP16 | 1 | 5 | 10 | 65,504 | 2^-10 ≈ 9.8e-4 |
| BF16 | 1 | 8 | 7 | ~3.4e38 (same range as FP32) | 2^-7 ≈ 7.8e-3 |

Decision rule (*fact-based*):

- **Most current open models are trained and released in BF16.** Run them in BF16 when the hardware supports it:
  NVIDIA compute capability ≥ 8.0 (Ampere and newer — the reference Ada GPU, cc 8.9, does), recent Apple GPUs
  via MPS, and CPUs with AVX512-BF16/AMX. BF16 → BF16 is lossless.
- **FP16 is the fallback for older GPUs** (Turing cc 7.5, Pascal) that lack fast BF16. Converting BF16 → FP16
  loses nothing for values inside FP16's range (FP16 has *more* mantissa bits), but any activation above 65,504
  becomes `inf` and then `NaN`. This happens in practice in some models' residual streams and attention logits;
  the symptom is garbage output or NaN logits after a few layers. If you see it, use FP32 for the offending
  layers, or a runtime that keeps accumulations in FP32 (llama.cpp does for most ops).
- **GGUF "f16" files** are FP16. llama.cpp also supports `bf16` GGUF; for a model that is quantized anyway (Q4_K_M
  etc.), the 16-bit choice only matters for the few tensors left unquantized and for the intermediate file.

### 2.5 Weight quantization vs KV-cache quantization

Weights are a **fixed** cost; the KV cache **grows** with context × concurrent sequences (M07). Which one to
quantize first depends on which one is bigger in your workload:

```
memory
  ^                                                KV (fp16)  /
  |                                                         /
  |                                               /       / KV (q8_0)
  | weights (bf16) ----------------------------/--------/----------
  |                                         /       /
  |                                       /      /
  | weights (q4_k_m) -------------------x-----x---------------------
  |                                  /    /
  |                               /   /
  +------------------------------------------------------------> context x sequences
                               ctx*        ctx* for q8_0 KV
```

The crossover context `ctx*` where KV = weights is computed in section 4. Below it, weight quantization buys
the most; above it, KV quantization does. Quality-wise the two are different kinds of error:

- **Weight quantization** perturbs every token's computation by a similar amount, at every context length.
- **KV quantization** perturbs the *memory* of past tokens; its effect grows with how much the answer depends on
  precise recall of distant tokens. 8-bit KV (llama.cpp `q8_0`, vLLM `fp8`) is close to lossless on most
  measurements (*commonly reported, verify on your long-context task*); 4-bit KV needs careful per-channel key
  quantization to stay accurate (KIVI, KVQuant). In llama.cpp a quantized **V** cache requires Flash Attention
  (`-fa on`, or `auto` when the backend supports it).

### 2.6 CPU vs GPU vs hybrid

Decode is memory-bandwidth-bound (M03 lesson 3.4), so the first-order speed ratio between devices is their
bandwidth ratio:

| Device | Memory bandwidth (datasheet) | Capacity | Decode bound, Llama-3.1-8B q4_k_m (4.53 GiB) |
|---|---|---|---|
| Dual-channel DDR5-5600 desktop/laptop CPU | 89.6 GB/s | 32–128 GB | ~18 tok/s |
| Apple M4 Pro (unified) | 273 GB/s | 24–64 GB | ~56 tok/s |
| RTX 4060 8 GB | 272 GB/s | 8 GiB | ~56 tok/s |
| RTX 3060 12 GB | 360 GB/s | 12 GiB | ~74 tok/s |
| RTX 4090 | 1,008 GB/s | 24 GiB | ~207 tok/s |

(bound = bandwidth / 4.53 GiB at short context; real engines reach roughly 50–85 % of it.)

Prefill (prompt processing) is compute-bound, and there the gap is far larger — a GPU's tensor cores deliver
10–100× a CPU's matrix throughput, so a 4,000-token prompt that a GPU ingests in about a second can take a
minute on CPU. **CPU-only is viable for short prompts, a single user, and models whose active bytes per token are
small** — which is exactly what Mixture-of-Experts models provide: Qwen3-30B-A3B has 30.5B parameters but reads
only ~3.3B per token, so on a 32 GB CPU machine its decode bound is ~32 tok/s at Q4_K_M (section 5), faster than
a dense 8B. **Hybrid** (some layers or experts on the GPU, the rest in RAM, profile F) lets a model larger than
VRAM run; its speed is governed by the slow part (section 4.4).

### 2.7 Single vs multi-GPU

Splitting a model over GPUs (M14) solves **capacity** first and speed second:

- **Layer split / pipeline** (llama.cpp default `-sm layer`, vLLM `--pipeline-parallel-size`): each GPU holds a
  contiguous block of layers. A single sequence visits the GPUs one after the other, so single-stream decode runs
  at roughly *one* GPU's bandwidth — you get the memory of two GPUs, not the speed. Communication is tiny (one
  hidden-state vector per token per boundary), so PCIe is fine.
- **Tensor parallel** (vLLM `--tensor-parallel-size`, llama.cpp `-sm row` and the EXPERIMENTAL `-sm tensor` in
  build b12952): every layer is split, both GPUs read their half of the weights at once, so the ideal decode bound
  doubles — minus two all-reduces per layer per token. Over NVLink that overhead is small; over consumer PCIe it
  can eat most of the gain for small models (M14, lesson 14.2).

Rule (*heuristic*): if the model fits on one GPU with your context and concurrency, use one GPU. Use two when
the model does not fit (layer split is simplest), or when you serve many users with vLLM and have a fast
interconnect (tensor parallel).

### 2.8 llama.cpp vs vLLM vs Ollama (vs Transformers)

| | llama.cpp (`llama-server`) | Ollama | vLLM | Transformers |
|---|---|---|---|---|
| Sweet spot | 1–few users, any OS, any hardware, partial offload | Easiest local setup, model management | Many concurrent users on NVIDIA/AMD Linux | Research, custom code, fine-tuning, eval |
| Formats | GGUF (Q2–Q8, IQ*, f16/bf16) | GGUF (via llama.cpp engine) | safetensors BF16/FP16, FP8, AWQ, GPTQ, compressed-tensors, others | safetensors + bitsandbytes, HQQ, Quanto, GPTQ/AWQ loaders |
| CPU / hybrid | Excellent (`-ngl`, `-ot`, `--cpu-moe`, `-ncmoe`) | Automatic layer offload | Limited (CPU backend; `--cpu-offload-gb`) | `device_map="auto"` offload (slow) |
| Batching | Continuous batching, `-np` slots | `OLLAMA_NUM_PARALLEL` (default 1 on most backends) | PagedAttention + continuous batching, chunked prefill, prefix caching | Static batching in `generate` |
| KV quantization | `-ctk/-ctv q8_0, q4_0, ...` | `OLLAMA_KV_CACHE_TYPE=f16|q8_0|q4_0` (global) | `--kv-cache-dtype fp8` and others | `cache_implementation="quantized"` (quanto/hqq/fp8 backends) |
| Windows native | Yes | Yes | No (Linux / WSL2) | Yes |

Selection is mostly about **concurrency and platform**: one user on a laptop → llama.cpp or Ollama; a team
behind one GPU server → vLLM (or SGLang); experiments that need hooks into the model → Transformers. Ollama is a
convenience layer over the llama.cpp engine: it trades knobs for ease (note its default context of 4,096 tokens,
per the Ollama FAQ, which silently truncates long prompts unless you raise `num_ctx` / `OLLAMA_CONTEXT_LENGTH`).

### 2.9 A small model at 16 bits vs a larger model at ~4 bits

Fix the memory and ask which model to put in it. With 24 GiB you can hold Qwen2.5-7B in BF16 (14.2 GiB),
Qwen2.5-14B in Q8_0 (14.6 GiB), or Qwen2.5-32B in Q4_K_M (18.5 GiB) — section 5 shows the full table.

**Evidence.** Dettmers & Zettlemoyer (2022) ran 35,000+ zero-shot experiments across model families from 19M to
176B parameters and bit-widths from 3 to 16, holding *total model bits* fixed. Their conclusion: "4-bit precision
is almost universally optimal for total model bits and zero-shot accuracy" — i.e. for a fixed memory budget, a
model with twice the parameters at 4 bits generally beats one at 8 bits, and four times the parameters beats 16
bits. The llama.cpp numbers above are consistent: the gap from FP16 to Q4_K_M within one model (+2.8 % PPL) is
small compared with the typical gap between adjacent model sizes in a family.

**Caveats — when the rule breaks:**

1. **Below ~4 bits it reverses quickly.** Dettmers & Zettlemoyer found 3-bit worse than 4-bit at equal total
   bits; the llama.cpp table shows why (q2_K: +56 % PPL). "70B at 2 bits beats 32B at 4 bits" is not a safe
   assumption.
2. **Heavily-trained small models quantize worse** (Ouyang et al. 2024; the Llama-2 vs Llama-3 KLD comparison).
   The benefit is smaller for modern over-trained families than for the 2022 models in the original study.
3. **Different models are not the same model at a different size.** A newer 8B model can beat an older 14B one
   at any precision. Compare *candidates you could actually deploy*, on your eval.
4. **The larger model costs more than memory**: more bytes per token → slower decode (32B Q4_K_M: 46 tok/s bound
   vs 7B BF16: 64 tok/s on the same 1,008 GB/s GPU), more FLOPs per token → slower prefill, and less room for KV
   (32B Q4_K_M leaves 16K context vs 154K for 7B BF16 in 24 GiB).
5. **Zero-shot accuracy is not your task.** Code, math, long-context retrieval and multilingual text are more
   sensitive; measure them.

So the honest statement is: *when memory-matched, a larger model at ~4–5 bits usually beats a smaller model at
16 bits on general quality, provided the bit-width stays at or above ~4 bits and the larger model still leaves
enough room for your context — verify on your task.*

### 2.10 Short vs long context

Long context changes three things at once: (1) KV memory grows linearly (and with concurrency), (2) per-token
decode slows because every step reads the whole KV cache, and (3) prefill time grows (attention is quadratic in
the prompt; FlashAttention removes the quadratic *memory*, not the quadratic *compute*). Also: a model's
*advertised* window is not its *effective* window — many models need RoPE scaling (YaRN) beyond their native
training length (e.g. Qwen2.5 models are natively 32K and documented to use YaRN for longer), and retrieval
accuracy degrades well before the limit. Ask for the context the task needs, not the maximum the model allows.

## 3. Internal mechanics

### 3.1 Where the bytes go per generated token

One decode step for a dense model reads (M13, lesson 13.1):

```
bytes_per_token = W_bytes            (every weight matrix, once)
                + KV_bytes(ctx)      (every cached K and V vector of every layer)
                + small terms        (activations, norms, sampling)
```

Quantization shrinks the first term by `16 / bpw`; KV quantization shrinks the second by `2 / kv_bytes`.
Batching B sequences shares the first term across B tokens — the reason throughput servers (profile D) can afford
less aggressive weight quantization than a single-user laptop: batching already amortises the weight reads.

### 3.2 How quantization error reaches the output

A weight matrix `W` is stored as `Ŵ = W + E`, with `E` the rounding error (M05). Each layer's output picks up
`E·x`; the residual stream carries these perturbations forward, and the final logits shift by a small random-ish
vector. The softmax turns a small logit shift into a small probability shift — **unless two tokens were nearly
tied**, where it can flip the argmax. That is why top-token agreement drops before perplexity moves much, and why
tasks with many near-ties per answer (long reasoning chains) degrade first. Outlier channels — a few hidden
dimensions with very large activations — amplify `E·x` for the weights that multiply them; AWQ, imatrix and
SmoothQuant-style methods exist to protect those channels.

### 3.3 Why the embedding share matters for small models

Formats differ in what they leave unquantized. bitsandbytes/GPTQ/AWQ keep embeddings and `lm_head` in 16-bit;
llama.cpp's `_M` mixes keep some tensors (often `output`/`token_embd`) at 6-bit. For Llama-3.1-8B the embedding
matrices are 1.05B of 8.03B parameters (13 %); for Qwen2.5-0.5B the tied embedding is 136M of 494M (27.5 %). So
the *effective* bits per weight of "4-bit" files is much higher for small models — measured in section 5: our
0.5B Q4_K_M file is **6.16 bpw**, not 4.85.

### 3.4 Why MoE offload works and dense offload hurts

In `-ngl N` dense offload, the layers in RAM are read in full every token at CPU bandwidth. In MoE expert
offload (`--cpu-moe`), only the **k active experts** of each layer are read from RAM per token (8 of 128 for
Qwen3-30B-A3B), while the always-used attention weights, router and KV cache sit on the GPU. The CPU's share of
bytes per token is 1/16 of the expert weights, not all of them.

## 4. Mathematics

**Variables.** `P` total parameters; `P_act` active parameters per token (= `P` for dense); `b` bits per weight
(effective, incl. metadata); `W = P·b/8` weight bytes; `L` layers; `H_kv` KV heads; `d` head dimension;
`s_kv` bytes per KV element (2 for FP16, 1.0625 for q8_0); `n` context tokens; `B` concurrent sequences;
`BW` memory bandwidth in bytes/s; `M` memory budget in bytes.

### 4.1 Memory-matched model size

For a fixed weight budget `M_w`, the largest model you can hold is

```
P_max = 8 · M_w / b
```

Halving `b` doubles `P_max`. With `M_w = 18.5 GiB = 19.86e9 bytes`: `b = 16 → 9.9B`, `b = 8.5 → 18.7B`,
`b = 4.85 → 32.8B` parameters. That is exactly the 7B-BF16 / 14B-Q8 / 32B-Q4_K_M ladder in section 5.

### 4.2 KV bytes and the weight/KV crossover

```
kv_per_token = 2 · L · H_kv · d · s_kv          (bytes; the 2 is K and V)
KV(n, B)     = kv_per_token · n · B
ctx*         = W / (kv_per_token · B)           (context where KV equals weights)
```

**Worked example — Llama-3.1-8B, Q4_K_M, FP16 KV, one sequence.** `L = 32, H_kv = 8, d = 128, s_kv = 2`:
`kv_per_token = 2·32·8·128·2 = 131,072 B = 128 KiB`. `W = 8.03e9 · 4.85 / 8 = 4.87e9 B = 4.53 GiB`.
`ctx* = 4.87e9 / 131,072 = 37,150 tokens`. Below ~37K tokens the weights dominate; past it the KV cache does. With
`q8_0` KV (`s_kv = 1.0625`), `kv_per_token = 69,632 B` and `ctx* ≈ 69,900`. With 8 concurrent sequences in FP16,
`ctx* = 37,150 / 8 ≈ 4,600` tokens each — for a multi-user server, KV quantization pays off at *ordinary*
context lengths.

### 4.3 Decode bound

```
tok/s ≤ B · BW / (P_act · b/8 + KV(n, B))
```

**Worked example — 8 GiB RTX 4060 (BW = 272e9).** Llama-3.1-8B Q4_K_M at 8K context, FP16 KV:
bytes per step = 4.87e9 + 131,072·8,192 = 4.87e9 + 1.07e9 = 5.94e9 → **45.8 tok/s** (the `profile_table.py`
sweep prints 46). At Q8_0 the model does not fit in 8 GiB at all (section 5); at Q5_K_M: 5.72e9 + 1.07e9 →
**40 tok/s**. Going from 5.7 to 4.85 bpw buys 15 % speed and 6K more context, for roughly a doubling of KLD
(0.0108 → 0.0313 on Llama-3-8B).

### 4.4 Hybrid (CPU + GPU) speed is a weighted harmonic mean

If a fraction `f` of the per-token bytes `T` lives on the GPU and `1−f` in RAM, and the two are read one after
the other:

```
t_token = f·T / BW_gpu + (1−f)·T / BW_cpu
```

**Worked example.** Qwen2.5-32B Q4_K_M + 8K FP16 KV ≈ 20.5 GiB on an 8 GiB GPU (272 GB/s) with DDR5 (89.6 GB/s).
The calculator places 21 of 64 layers on the GPU (6.7 GiB) and 13.8 GiB in RAM:
`t = 6.7·2^30/272e9 + 13.8·2^30/89.6e9 = 0.0265 + 0.1654 = 0.192 s` → **5.2 tok/s**. The GPU holds a third of
the model yet contributes only 14 % of the time: **the RAM part sets the speed**. A 32B dense model on an 8 GiB
GPU is a capacity solution, not a speed solution. Compare the MoE case in section 5: 53.6 tok/s bound for
Qwen3-30B-A3B with experts in RAM.

### 4.5 Quality per byte (how to compare candidates)

There is no closed-form quality model. Use a measured one: for each candidate configuration record
`(memory GiB, decode tok/s, eval score, KLD vs 16-bit)` and keep only the **Pareto front** — configurations for
which no other candidate is at least as good on every axis. M12's lab produces the eval and KLD columns; this
lesson's scripts produce the memory and speed columns. The final project (`projects/final-optimization-platform`)
puts them side by side.

## 5. Practical implementation

Two scripts in `modules/16-selection/code/`:

- `profile_table.py` — CPU-only calculator built on `llmlab.vram`. `--sweep` prints a model × format table for
  one hardware target; the default mode prints the profile table used in lesson 16.2; `--hybrid` prints the
  offload table.
- `bench_quants.py` — runs `llama-bench` on the same model at FP16, Q8_0 and Q4_K_M and prints measured speed
  next to the bandwidth bound computed from the real file size. Logs every row with
  `llmlab.measure.save_result("selection_quant_bench", ...)`.

### 5.1 Memory-matched sweep on a 24 GiB GPU

```bash
python modules/16-selection/code/profile_table.py --sweep --hardware 24g
```

Output (pure computation — identical on every machine):

```
24 GiB GPU (e.g. RTX 4090, 1008 GB/s): usable 23.5 GiB, context 8,192, KV fp16, 1 sequence, prefill chunk 512

| model | format | bits/w | weights GiB | total GiB | fits | max ctx | decode bound tok/s |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | bf16 | 16 | 14.19 | 15.32 | yes | 153,856 | 64 |
| Qwen2.5-7B | q8_0 | 8.5 | 7.54 | 8.67 | yes | 272,384 | 118 |
| Qwen2.5-7B | q6_k | 6.5625 | 5.82 | 6.95 | yes | 303,104 | 150 |
| Qwen2.5-7B | q5_k_m | 5.7 | 5.06 | 6.19 | yes | 316,672 | 171 |
| Qwen2.5-7B | q4_k_m | 4.85 | 4.30 | 5.43 | yes | 330,240 | 198 |
| Qwen2.5-7B | q3_k_m | 3.91 | 3.47 | 4.60 | yes | 345,088 | 240 |
| Qwen2.5-7B | q2_k | 2.96 | 2.63 | 3.76 | yes | 360,192 | 306 |
| Qwen2.5-14B | bf16 | 16 | 27.51 | 29.75 | NO | 0 | 32 |
| Qwen2.5-14B | q8_0 | 8.5 | 14.62 | 16.85 | yes | 42,752 | 58 |
| Qwen2.5-14B | q6_k | 6.5625 | 11.28 | 13.52 | yes | 59,904 | 73 |
| Qwen2.5-14B | q5_k_m | 5.7 | 9.80 | 12.04 | yes | 67,584 | 83 |
| Qwen2.5-14B | q4_k_m | 4.85 | 8.34 | 10.58 | yes | 75,264 | 95 |
| Qwen2.5-14B | q3_k_m | 3.91 | 6.72 | 8.96 | yes | 83,712 | 114 |
| Qwen2.5-14B | q2_k | 2.96 | 5.09 | 7.33 | yes | 92,160 | 142 |
| Qwen2.5-32B | bf16 | 16 | 61.02 | 63.82 | NO | 0 | 15 |
| Qwen2.5-32B | q8_0 | 8.5 | 32.42 | 35.22 | NO | 0 | 27 |
| Qwen2.5-32B | q6_k | 6.5625 | 25.03 | 27.83 | NO | 0 | 35 |
| Qwen2.5-32B | q5_k_m | 5.7 | 21.74 | 24.54 | NO | 4,096 | 40 |
| Qwen2.5-32B | q4_k_m | 4.85 | 18.50 | 21.30 | yes | 16,640 | 46 |
| Qwen2.5-32B | q3_k_m | 3.91 | 14.91 | 17.72 | yes | 30,720 | 56 |
| Qwen2.5-32B | q2_k | 2.96 | 11.29 | 14.09 | yes | 44,800 | 71 |
| Llama-3.1-70B | bf16 | 16 | 131.41 | 134.75 | NO | 0 | 7 |
| Llama-3.1-70B | q8_0 | 8.5 | 69.81 | 73.16 | NO | 0 | 13 |
| Llama-3.1-70B | q6_k | 6.5625 | 53.90 | 57.24 | NO | 0 | 17 |
| Llama-3.1-70B | q5_k_m | 5.7 | 46.81 | 50.16 | NO | 0 | 19 |
| Llama-3.1-70B | q4_k_m | 4.85 | 39.83 | 43.18 | NO | 0 | 22 |
| Llama-3.1-70B | q3_k_m | 3.91 | 32.11 | 35.46 | NO | 0 | 27 |
| Llama-3.1-70B | q2_k | 2.96 | 24.31 | 27.66 | NO | 0 | 35 |
```

Reading it as a decision:

- **Fidelity-first (profile A):** Qwen2.5-14B Q8_0 — 14.6 GiB weights, 42K max context, 58 tok/s bound.
- **Quality-per-GiB (profile B):** Qwen2.5-32B Q4_K_M — the largest model that fits at ≥ 4 bits, but only 16.6K
  max context and 46 tok/s bound. By the evidence in 2.9 it is likely the strongest general model in this
  memory; whether it beats 14B Q8_0 *on your task* is what your eval decides.
- **Rejected:** Llama-3.1-70B Q2_K does not fit at all (27.7 GiB), and even if it did, q2_K is in the
  steep part of the quality curve. 32B Q5_K_M "fits" only to 4K context — not a usable configuration.
- **"Max ctx" is the context that fits for one sequence**, assuming 0.6 GiB runtime overhead, a 512-token
  prefill chunk and 0.5 GiB left for the desktop. It is not the model's supported window (Qwen2.5 is 32K native,
  128K with YaRN), so "153,856" for 7B BF16 means "memory is not the limit — the model is".

### 5.2 The 8 GiB case

```bash
python modules/16-selection/code/profile_table.py --sweep --hardware 8g \
    --models Qwen3-4B Llama-3.1-8B Qwen2.5-14B --formats bf16 q8_0 q6_k q5_k_m q4_k_m q3_k_m q2_k
```

```
8 GiB GPU (e.g. RTX 4060, 272 GB/s): usable 7.5 GiB, context 8,192, KV fp16, 1 sequence, prefill chunk 512

| model | format | bits/w | weights GiB | total GiB | fits | max ctx | decode bound tok/s |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | bf16 | 16 | 7.49 | 9.31 | NO | 0 | 29 |
| Qwen3-4B | q8_0 | 8.5 | 3.98 | 5.80 | yes | 19,968 | 50 |
| Qwen3-4B | q6_k | 6.5625 | 3.07 | 4.89 | yes | 26,112 | 60 |
| Qwen3-4B | q5_k_m | 5.7 | 2.67 | 4.49 | yes | 28,928 | 67 |
| Qwen3-4B | q4_k_m | 4.85 | 2.27 | 4.09 | yes | 31,744 | 75 |
| Qwen3-4B | q3_k_m | 3.91 | 1.83 | 3.65 | yes | 34,816 | 86 |
| Qwen3-4B | q2_k | 2.96 | 1.39 | 3.21 | yes | 37,888 | 101 |
| Llama-3.1-8B | bf16 | 16 | 14.96 | 16.67 | NO | 0 | 16 |
| Llama-3.1-8B | q8_0 | 8.5 | 7.95 | 9.66 | NO | 0 | 28 |
| Llama-3.1-8B | q6_k | 6.5625 | 6.13 | 7.84 | NO | 5,376 | 36 |
| Llama-3.1-8B | q5_k_m | 5.7 | 5.33 | 7.04 | yes | 11,776 | 40 |
| Llama-3.1-8B | q4_k_m | 4.85 | 4.53 | 6.24 | yes | 17,920 | 46 |
| Llama-3.1-8B | q3_k_m | 3.91 | 3.66 | 5.37 | yes | 24,832 | 54 |
| Llama-3.1-8B | q2_k | 2.96 | 2.77 | 4.48 | yes | 31,744 | 67 |
| Qwen2.5-14B | bf16 | 16 | 27.51 | 29.75 | NO | 0 | 9 |
| Qwen2.5-14B | q8_0 | 8.5 | 14.62 | 16.85 | NO | 0 | 16 |
| Qwen2.5-14B | q6_k | 6.5625 | 11.28 | 13.52 | NO | 0 | 20 |
| Qwen2.5-14B | q5_k_m | 5.7 | 9.80 | 12.04 | NO | 0 | 22 |
| Qwen2.5-14B | q4_k_m | 4.85 | 8.34 | 10.58 | NO | 0 | 26 |
| Qwen2.5-14B | q3_k_m | 3.91 | 6.72 | 8.96 | NO | 512 | 31 |
| Qwen2.5-14B | q2_k | 2.96 | 5.09 | 7.33 | yes | 8,960 | 38 |
```

With 8 GiB the interesting comparison is **Qwen3-4B Q8_0 (near-lossless, 20K context) vs Llama-3.1-8B Q4_K_M
(larger, 18K context) vs Llama-3.1-8B Q5_K_M (12K context)**. Q6_K for the 8B "fits" only at 5K context — on
an 8 GiB card the KV cache, not the weights, decides between Q5 and Q6. And the same 8B Q4_K_M with `q8_0` KV:

```bash
python modules/16-selection/code/profile_table.py --sweep --hardware 8g --models Llama-3.1-8B \
    --formats q4_k_m --kv-dtype q8_0
```

```
| model | format | bits/w | weights GiB | total GiB | fits | max ctx | decode bound tok/s |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | q4_k_m | 4.85 | 4.53 | 5.75 | yes | 33,792 | 50 |
```

KV quantization nearly doubles the affordable context (17,920 → 33,792) and raises the bound (46 → 50 tok/s,
because each step reads half the KV bytes) at a much smaller fidelity cost than dropping the weights to Q3.

### 5.3 Measured: the same model at 16, 8 and ~4.85 bits on the reference GPU

```bash
python tools/gpu_lock_run.py python modules/16-selection/code/bench_quants.py
```

Output on the reference machine (RTX 1000 Ada Laptop 6 GiB, llama.cpp b12952 CUDA, Qwen2.5-0.5B-Instruct GGUF,
`-ngl 99`, pp128 / tg32, 2 repetitions):

```
llama-bench build 12952, backend CUDA, -ngl 99, pp128 / tg32, 2 reps

| quant | file GiB | bits/weight | prefill tok/s | decode tok/s | decode bound @ 134 GB/s | % of bound |
|---|---|---|---|---|---|---|
| fp16 | 1.174 | 16.00 | 8,053 ± 1726 | 106.7 ± 3.6 | 106 | 100% |
| q8_0 | 0.624 | 8.50 | 8,672 ± 3189 | 203.4 ± 31.6 | 200 | 102% |
| q4_k_m | 0.452 | 6.16 | 8,085 ± 2494 | 235.7 ± 1.2 | 276 | 85% |
```

(The first run of the script printed `±` as a replacement character on the Windows console; the script now
prints `+/-`. Numbers are from `~/llm-lab/results/selection_quant_bench.jsonl`.)

What it shows:

1. **Decode speed tracks bytes.** FP16 → Q8_0 halves the bytes and doubles decode speed (107 → 203 tok/s).
2. **Q4_K_M does not deliver its nominal 4.85-bit saving on a 0.5B model.** The file is 6.16 bpw because the
   tied 136M-parameter embedding (27.5 % of the model) is kept at higher precision. Bytes drop only 28 % from
   Q8_0, and speed rises only 16 % (dequantizing K-quant blocks costs more ALU work than Q8_0, which is visible
   at 85 % of the bound).
3. **"% of bound" can exceed 100 %** because the bound uses the *copy* bandwidth measured in M03 (134 GB/s,
   reads + writes); pure reads achieve more (datasheet 192 GB/s). Against 192 GB/s, FP16 runs at 70 %. Always say
   which bandwidth a bound used.
4. **Prefill is flat (~8,000 tok/s) across formats**, with large run-to-run noise at this tiny size (2 reps, a
   128-token prompt is ~16 ms). Prefill is compute-bound; quantization does not speed it up and can slow it.
5. **Accuracy is not in this table.** Speed alone would pick Q4_K_M; for a 0.5B model the M12 lab shows it is
   also the most damaging. Never decide from a speed table.

## 6. Performance implications

| Decision | Memory | Decode speed (single stream) | Prefill | Quality risk |
|---|---|---|---|---|
| BF16 → Q8_0 | −47 % weights | up to ~1.9× (measured 1.9× above) | ~same | very low (KLD 0.0014 on Llama-3-8B) |
| Q8_0 → Q6_K | −23 % | ~1.25× | ~same | low |
| Q6_K → Q4_K_M | −26 % | ~1.3× (less on small models) | ~same or slower | moderate; measure reasoning/code |
| Q4_K_M → Q2_K | −39 % | ~1.5× | ~same | high (top-token agreement 92 % → 71 %) |
| FP16 KV → q8_0 KV | −47 % KV | small at short ctx, large at long ctx | ~same | low (verify long-context recall) |
| GPU → CPU (DDR5) | RAM is cheap | ÷3 vs 272 GB/s GPU, ÷11 vs 4090 | ÷10–100 | none |
| 1 → 2 GPUs (layer) | 2× capacity | ~1× | ~1× | none |
| 1 → 2 GPUs (TP, NVLink) | 2× capacity | up to ~1.6–1.9× | up to ~2× | none |
| 7B BF16 → 32B Q4_K_M (24 GiB) | same budget | 64 → 46 tok/s bound | ~4× slower (4.3× FLOPs) | usually better quality; less context |

Theoretical vs measured: the bound column in every table is an upper bound; the measured fraction on the
reference GPU was 85–102 % for a tiny model against copy bandwidth. M13 shows 50–85 % against datasheet
bandwidth for larger models, where kernel efficiency rather than launch overhead dominates.

## 7. Experiments

1. **Bit-width vs fidelity on your model.** Use the M12 framework (or `llama-perplexity --kl-divergence`) to
   compute KLD and top-token agreement of Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M against FP16 for Qwen2.5-0.5B. Create
   the missing types from the FP16 file with `llama-quantize`. *Expect* a curve with the same shape as the
   Llama-3-8B table but shifted up (a 0.5B model is more sensitive). Record: format, file size, bpw, KLD, PPL,
   eval accuracy.
2. **Speed at each bit-width.** Extend `bench_quants.py --quants fp16 q8_0 q6_k q5_k_m q4_k_m q3_k_m` and plot
   decode tok/s against file size. *Expect* tok/s ≈ c / size until dequantization cost flattens the curve at the
   small end.
3. **The crossover context.** For Llama-3.1-8B Q4_K_M compute `ctx*` (37K tokens) and then, with
   `profile_table.py --sweep --context N` for N = 4K, 16K, 32K, 64K, watch the decode bound fall as KV bytes catch
   up with weight bytes. Repeat with `--kv-dtype q8_0`.
4. **Memory-matched comparison on the reference machine.** Pick two models that fit 5.5 GiB in two ways — e.g.
   Qwen2.5-1.5B-Instruct at Q8_0 vs Qwen2.5-3B-Instruct at Q4_K_M (each < 2.1 GiB file; stay within the download
   budget) — and run the M12 task eval on both. Record which wins and on which task types. *Expect* the 3B Q4_K_M
   to win on knowledge/reasoning, with exceptions.
5. **CPU vs GPU.** Run `bench_quants.py --ngl 0` and compare decode tok/s to the GPU run. *Expect* the ratio to be
   close to the ratio of the two memory bandwidths (measure your RAM bandwidth with a STREAM-style test or trust
   the DDR5 datasheet × ~0.7).

## 8. Common mistakes

1. **Asking "which quantization is best?"** without a model, task and memory budget. There is no universal
   winner; Q4_K_M is a good *default*, not a verdict.
2. **Comparing formats by bits alone.** Q4_K_M is ~4.85 bpw on an 8B model and 6.16 bpw on our 0.5B model;
   NF4 keeps embeddings in 16-bit. Compare by measured file size and measured quality.
3. **Using perplexity as the only quality metric.** PPL can move 2 % while the top token changes at 8 % of
   positions. Use KLD + a task eval.
4. **Transferring a verdict across model families.** Llama-3 quantizes worse than Llama-2 at the same bit-width.
5. **Forgetting the KV cache in the fit check**, then discovering the model "fits" only at 4K context.
6. **Choosing 70B at 2 bits over 32B at 4 bits** because "bigger is better". Below ~4 bits the rule breaks.
7. **Running a BF16-trained model in FP16 on hardware that supports BF16**, and getting NaNs from overflow.
8. **Expecting two GPUs to double single-user speed with layer split.** They double capacity.
9. **Partial offload of a dense model and expecting GPU-like speed.** The RAM share sets the speed (section 4.4).
10. **Using Ollama's default context** (4,096) for long documents and blaming the model for forgetting.
11. **Quoting a bandwidth bound without saying which bandwidth** (copy vs read vs datasheet).

## 9. Best practices

1. Write the constraints down first: task eval, memory budget (with margin), context, concurrency, latency.
2. Build the shortlist with the calculator (`profile_table.py`, P3, the final project) before downloading.
3. Prefer, in order: the largest model that fits at **≥ 4–5 bits with your context**; then 8-bit KV if context
   is the bottleneck; then a smaller model; go below 4 bits only with imatrix quants and a measured eval.
4. Keep BF16 for BF16-trained models whenever the hardware supports it.
5. Measure three things for every candidate: memory (actual peak), speed (llama-bench / P5 harness: TTFT and
   decode tok/s), quality (KLD vs 16-bit + task eval). Keep the Pareto front.
6. Pick the runtime by workload: llama.cpp/Ollama for one user and hybrid offload, vLLM for many users on Linux,
   Transformers for research. Re-evaluate when the workload changes.
7. Record model revision, file hash, runtime build and flags with every result (`save_result` does the hardware
   part).
8. Re-run the decision when the model family changes; quantization robustness is model-specific.

## 10. Knowledge checks

1. Why is "Q4_K_M is the best quantization" an ill-posed statement? Name the four things it depends on.
2. Using the llama.cpp table, how much does KLD grow from q8_0 to q6_K, and from q4_K_M to q2_K? What does that
   tell you about where to stop?
3. Compute `kv_per_token` and `ctx*` for Qwen2.5-7B (L = 28, H_kv = 4, d = 128) at Q4_K_M (4.30 GiB), FP16 KV.
4. A BF16-trained model produces NaN logits on a Turing GPU in FP16. Explain the cause and two fixes.
5. You have 2× RTX 3090 over PCIe and one user. Llama-3.1-70B Q4_K_M fits with layer split. What single-stream
   decode bound do you expect, and why not twice that?
6. Why does `--cpu-moe` on Qwen3-30B-A3B reach a much higher bound than `-ngl` offload of Qwen2.5-32B on the same
   8 GiB GPU?
7. Give two reasons a 32B Q4_K_M might be the *wrong* choice over 14B Q8_0 on a 24 GiB GPU.
8. *Implementation:* add a `--json` flag to `profile_table.py --sweep` that writes the rows to a file, and plot
   decode bound vs weights GiB for all four models.
9. *Implementation:* write a function `pareto(rows, keys)` that keeps rows not dominated on (lower memory, higher
   tok/s, higher score), and test it on five made-up rows.

<details>
<summary>Answers</summary>

1. "Best" depends on the **model** (family, size, training tokens — e.g. Llama-3 vs Llama-2 robustness), the
   **task** (code/math/long-context are more sensitive), the **memory budget and context** (what else must fit),
   and the **runtime/hardware** (GGUF vs AWQ/FP8 support, dequantization speed). A format is a point on a
   size/quality/speed trade-off, not a winner.
2. q8_0 → q6_K: 0.0014 → 0.0055 (≈4×) for 23 % fewer bytes. q4_K_M → q2_K: 0.031 → 0.445 (≈14×) for 35 % fewer
   bytes, with top-token agreement 91.9 % → 71.1 %. The cost per byte saved explodes below ~4 bits, so the knee
   (q4_K_M / imatrix) is where most deployments should stop unless they measure.
3. `kv_per_token = 2·28·4·128·2 = 57,344 B = 56 KiB`. `ctx* = 4.30·2^30 / 57,344 = 4.617e9 / 57,344 ≈ 80,500`
   tokens. Qwen2.5-7B's aggressive GQA (4 KV heads) makes its KV cache small, so weights dominate up to ~80K
   tokens for one sequence.
4. Activations exceed FP16's max (65,504) → `inf` → `inf − inf` or `0·inf` → NaN. Fixes: run in FP32 (or BF16 on
   hardware that has it), keep the sensitive ops (norms, attention logits, residual adds) in FP32, or use a
   quantized GGUF via llama.cpp which accumulates in FP32; some models ship FP16-safe checkpoints.
5. Layer split: each token visits GPU 0's layers then GPU 1's; each GPU reads ~half the weights but *sequentially*,
   so time per token ≈ (19.9 GiB / 936 GB/s) + (19.9 GiB / 936 GB/s) = whole model at one GPU's bandwidth:
   ~21 tok/s bound (the profile table prints 21). Twice that (42) needs tensor parallelism, where both GPUs read
   concurrently; over PCIe the per-layer all-reduces eat part of that gain.
6. `-ngl`: every RAM-resident dense layer is read in full each token at 89.6 GB/s (13.8 GiB per token → 5.2 tok/s).
   `--cpu-moe`: only 8 of 128 experts per layer are read from RAM (~1 GiB per token), the rest of the per-token
   bytes are on the GPU → 53.6 tok/s bound.
7. (a) Context: 32B Q4_K_M leaves ~16.6K tokens vs ~42.8K for 14B Q8_0 — fails a long-document task. (b) Speed:
   46 vs 58 tok/s bound and ~2.3× slower prefill. (c) Task sensitivity: on code/math the Q4 errors may cost more
   than the size gain. (d) Concurrency: no room for a second sequence.
8. Example: collect each row as a dict in `sweep()`, `json.dump(rows, open(path, "w"), indent=1)`; plot with
   matplotlib `scatter(weights_gib, bound)` coloured by model — each model is a hyperbola `c / (weights + kv)`.
9. ```python
   def pareto(rows, better=(("mem", -1), ("tok_s", 1), ("score", 1))):
       def dom(a, b):  # a dominates b
           ge = all(s * a[k] >= s * b[k] for k, s in better)
           gt = any(s * a[k] > s * b[k] for k, s in better)
           return ge and gt
       return [r for r in rows if not any(dom(o, r) for o in rows if o is not r)]

   rows = [dict(mem=5, tok_s=40, score=0.70), dict(mem=6, tok_s=35, score=0.69),
           dict(mem=4, tok_s=50, score=0.60), dict(mem=8, tok_s=30, score=0.75), dict(mem=5, tok_s=40, score=0.65)]
   assert pareto(rows) == [rows[0], rows[2], rows[3]]
   ```

</details>

## References

- Dettmers, T. & Zettlemoyer, L. (2022). *The case for 4-bit precision: k-bit Inference Scaling Laws.*
  https://arxiv.org/abs/2212.09720
- Kurtic, E., Marques, A., Pandit, S., Kurtz, M. & Alistarh, D. (2024). *"Give Me BF16 or Give Me Death"?
  Accuracy-Performance Trade-Offs in LLM Quantization.* https://arxiv.org/abs/2411.02355
- Ouyang, X. et al. (2024). *Low-Bit Quantization Favors Undertrained LLMs: Scaling Laws for Quantized LLMs with
  100T Training Tokens.* https://arxiv.org/abs/2411.17691
- Huang, W. et al. (2024). *An empirical study of LLaMA3 quantization: from LLMs to MLLMs.*
  https://arxiv.org/abs/2404.14047
- llama.cpp perplexity tool README (KLD scoreboards for LLaMA 3 8B, LLaMA 2 vs 3):
  https://github.com/ggml-org/llama.cpp/blob/master/tools/perplexity/README.md
- llama.cpp quantize tool README (bits/weight table for Llama-3.1-8B):
  https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md
- Liu, Z. et al. (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.*
  https://arxiv.org/abs/2402.02750
- Hooper, C. et al. (2024). *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache
  Quantization.* https://arxiv.org/abs/2401.18079
- Kalamkar, D. et al. (2019). *A Study of BFLOAT16 for Deep Learning Training.* https://arxiv.org/abs/1905.12322
- Kwon, W. et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention.*
  https://arxiv.org/abs/2309.06180
- vLLM engine arguments: https://docs.vllm.ai/en/latest/configuration/engine_args.html
- Ollama FAQ (context length, KV cache type, parallelism): https://docs.ollama.com/faq
- Course: M05 lesson 5.5 (GGUF), M06 (VRAM model), M07 (KV cache), M12 (evaluation), M13 (roofline), M14
  (multi-GPU), `llmlab/vram.py`.

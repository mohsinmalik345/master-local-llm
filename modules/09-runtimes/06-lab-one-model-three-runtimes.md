# Lesson 9.6 — Lab: one model, three runtimes

> **Track notes:** NVIDIA Windows (reference machine) and NVIDIA Linux/WSL2: everything runs. Apple Silicon: run
> Transformers with `device="mps"`, llama.cpp with Metal, Ollama natively; the scripts auto-detect. CPU-only: works
> (pass `--gguf q4_k_m` to keep it short; llama-server falls back to CPU). vLLM is the fourth runtime in Project P5
> (🔒 Linux/WSL2). **Prerequisites:** 9.1, 9.2, 9.4. **Effort:** 2–3 h.

## 1. Learning objectives

1. Run the *same* model — Qwen2.5-0.5B-Instruct — in Transformers, llama.cpp and Ollama with matched prompt,
   chat template, greedy decoding and token budget.
2. Measure TTFT, decode tok/s, GPU memory and output agreement with one harness, and know what each number
   includes.
3. Explain, with evidence, *why* the outputs differ (precision/quantization, numerics of kernels, templates,
   sampling defaults, prompt caching) and *why* the speeds differ (bytes per token, launch overhead, CUDA graphs).
4. Build the habit of proving that a comparison is fair before interpreting it.

## 2. Conceptual explanation

"Which runtime is faster?" is only meaningful if everything except the runtime is held fixed. For LLMs that list
is longer than people expect:

| Must match | How this lab matches it | What goes wrong otherwise |
|---|---|---|
| Model weights and revision | Qwen2.5-0.5B-Instruct, HF commit `7ae5576…`; GGUFs converted from it | different model, different answers |
| Precision / quantization | reported per row: bf16, fp32, F16, Q8_0, Q4_K_M | "engine A is faster" when A just reads fewer bytes |
| Chat template + system prompt | explicit system message in all runtimes; prompt-token count printed | silently different prompts (default system prompts, missing generation prompt) |
| Decoding | greedy: `do_sample=False, repetition_penalty=1.0` (HF); `temperature 0` (llama.cpp, Ollama) | three different default samplers (Lessons 9.1, 9.2, 9.4) |
| Token budget | `max_tokens = 64` everywhere; actual `new_tokens` recorded | different lengths → different averages |
| Warm-up | one untimed request per runtime | first-request initialization counted as speed |
| Concurrency | batch 1, one request at a time | — (Project P5 varies it) |
| Clock | client-side `time.perf_counter()`, same streaming parser | server-reported vs client-measured numbers mixed |

Even with all of that matched, outputs will differ. The lab is designed to show by how much, and why.

## 3. Internal mechanics — where differences come from

**Outputs.** Greedy decoding picks `argmax(logits)` at every step. Anything that perturbs the logits slightly can
flip a near-tie (top-2 logits within ~0.1), and after the first different token the two continuations are
conditioned on different text and diverge completely. Perturbation sources:

1. **Weight precision.** Q4_K_M changes every weight by up to half a quantization step (Module 5); Q8_0 by much
   less; F16 vs bf16 differ in rounding (bf16 → f16 conversion is exact for most weights here, but not all).
2. **Activation/accumulation precision.** Transformers in bf16 keeps *activations* in bf16 (8 bits of mantissa);
   llama.cpp dequantizes weights and accumulates in f32 for most ops. fp32 Transformers is the closest thing to
   "exact" we have.
3. **Kernel numerics.** Different matmul/attention kernels sum in different orders; floating-point addition is not
   associative. Even the *same* engine changes numerics when batch shapes change — e.g. with and without a
   prompt-cache hit (Section 5.3 shows Ollama doing exactly that).
4. **Templates.** A different system prompt or a missing `<|im_start|>assistant\n` changes the input itself.

**Speeds.** Decode time per token ≈ (bytes of weights read) / (achieved bandwidth) + (fixed per-token overhead).
Engines differ in the first term through quantization and in the second through how they launch work: llama.cpp
replays a CUDA graph per decode step (`graphs reused` in its log); Transformers launches ~1,400 kernels from Python
(Lesson 9.4's profile). TTFT is prefill compute plus scheduling and HTTP; for a 30-token prompt it is dominated by
fixed costs, not by FLOPs.

## 4. Mathematics — predictions before measuring

Write down predictions first (the lab's real value is the gap between prediction and measurement):

**Decode ceilings** at 134 GB/s (bytes per token from Lesson 10.1's inspector; token embedding excluded):

| Runtime / precision | Bytes per token | Ceiling tok/s | Prediction (η) |
|---|---:|---:|---|
| Transformers bf16 | 988 MB | 136 | far below: launch-bound (~20–30) |
| Transformers fp32 | 1,976 MB | 68 | launch-bound too (~20–30) |
| llama.cpp F16 | 988 MB | 136 | η ≈ 0.65 → ~90 |
| llama.cpp Q8_0 | 525 MB | 255 | η ≈ 0.85 → ~215 |
| llama.cpp Q4_K_M | 392 MB | 342 | η ≈ 0.7 → ~240 |
| Ollama Q4_K_M (398 MB blob) | ~330 MB | ~400 | same engine as llama.cpp → ~240 |

**Memory predictions** (GPU, beyond the CUDA context): Transformers bf16 = 0.92 GiB weights + allocator cache
≈ 1.0–1.1 GiB; fp32 ≈ 1.9–2.0 GiB; llama.cpp = file size + 48 MiB KV (`-c 4096`) + compute buffers:
F16 ≈ 1.25 GiB… minus the token-embedding table if kept on the host; Q8_0 ≈ 0.7 GiB; Q4_K_M ≈ 0.55 GiB.

**Prompt length** must be identical: 30 tokens (`<|im_start|>system\nYou are a concise assistant.<|im_end|>\n
<|im_start|>user\nExplain in two sentences what a KV cache is.<|im_end|>\n<|im_start|>assistant\n`).

## 5. Practical implementation

### 5.1 The harness

All three runtimes go through [`code/runtime_clients.py`](code/runtime_clients.py):

- `TransformersBackend.generate()` — `apply_chat_template` + `llmlab.measure.time_generate` with explicit greedy
  settings.
- `openai_chat_stream()` — streaming `/v1/chat/completions` (llama-server; also vLLM, LM Studio, Ollama `/v1`),
  parsing SSE, TTFT = first non-empty content chunk, token count from the final `usage`.
- `ollama_chat_stream()` — streaming native `/api/chat`, keeping Ollama's nanosecond counters as extras.
- `llama_server()` — context manager that starts llama-server, waits for `/health`, and **always** terminates it.

`decode_tok_s = (new_tokens − 1) / (t_last − t_first)` excludes the first token so it measures steady-state decode,
the same definition as `llmlab.measure.time_generate`.

A lesson learned while building it: the first version created an `httpx.Client` per request. On this Windows
machine constructing one costs **370–590 ms** (it builds an SSL context even for `http://` URLs), and that time
landed inside every HTTP runtime's TTFT — the first run reported ~370 ms TTFT for llama.cpp. The fixed version uses
one shared client created outside the timed region. Always benchmark your benchmark: time a trivial request first.

### 5.2 Run it

[`code/three_runtimes_lab.py`](code/three_runtimes_lab.py): Transformers bf16 and fp32; llama.cpp F16, Q8_0,
Q4_K_M (`-ngl all -c 4096 -np 1`); Ollama `qwen2.5:0.5b` (`num_ctx 4096`); 2 prompts × 2 repetitions after one
warm-up; every request logged with `save_result("three_runtimes", ...)`.

```bash
~/llm-lab/venv/Scripts/python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python \
    modules/09-runtimes/code/three_runtimes_lab.py
```

Output on the reference machine:

```
transformers bf16: loaded in 6.2 s
transformers fp32: loaded in 5.2 s

max_tokens=64, greedy, reps=2, prompts=2

runtime      precision  prompt tok  TTFT ms  decode tok/s  GPU MiB  same as bf16  words agree
transformers bf16               30     52.7          23.1     1117           2/2  28/28 54/54
transformers fp32               30     39.9          26.4     2006           0/2    8/28 3/54
llama.cpp    FP16               30     19.5          81.6     1134           0/2    8/28 2/54
llama.cpp    Q8_0               30      9.4         203.8      676           0/2    8/28 2/54
llama.cpp    Q4_K_M             30     13.2         221.1      548           0/2    5/28 2/54
ollama       Q4_K_M             30     20.3         225.6      461           0/2    8/28 0/54

Outputs for prompt 1: 'Explain in two sentences what a KV cache is.'
  [transformers bf16] 'A KV cache is a type of memory storage that stores frequently accessed data in a fast, fast-access memory format, typically using a hash table or dictionary structure.'
  [transformers fp32] 'A KV cache is a type of memory cache that stores frequently accessed data in a fast, volatile form, typically using a hash table or dictionary data structure.'
  [llama.cpp FP16] 'A KV cache is a type of memory cache that stores key-value pairs, allowing for fast access to data by quickly retrieving the most recently used data.'
  [llama.cpp Q8_0] 'A KV cache is a type of memory cache that stores frequently accessed data in a fast, volatile form, typically using a hash table or linked list structure.'
  [llama.cpp Q4_K_M] 'A KV cache is a temporary storage device that stores frequently accessed data, such as user data, in a fast, temporary location to speed up access times.'
  [ollama Q4_K_M] 'A KV cache is a type of memory cache that stores frequently accessed data in a faster, more efficient manner than traditional RAM.'
```

("words agree" = length of the common word prefix with the Transformers bf16 output / its length, per prompt.)

### 5.3 Interpreting the results

**The comparison is fair on inputs.** Every runtime reports **30 prompt tokens**: Jinja in Transformers, Jinja in
llama-server (from the GGUF), and Ollama's Go template rendered the same ChatML string. Had one of them injected
Qwen's default system prompt instead, it would have reported ~20 more tokens.

**Outputs: nobody matches bf16 — not even fp32.** Measured against the most precise run, **fp32**, the common word
prefix of prompt 1 is: llama.cpp **Q8_0 25 words**, Ollama Q4_K_M 16, llama.cpp F16 11, Transformers **bf16 8**,
llama.cpp Q4_K_M 5. The 8-bit GGUF in llama.cpp tracks fp32 Transformers *better than bf16 Transformers does*,
because llama.cpp keeps activations and accumulations in f32 while bf16 Transformers rounds every activation to
8 mantissa bits. "Same model in bf16" is not a numerical reference; fp32 is. Precision of the *computation* matters
as much as precision of the *weights*.

**Same engine, same weights, different text.** llama.cpp Q4_K_M and Ollama Q4_K_M run the same engine but
different files (Qwen's 463 MiB Q4_K_M with a Q8_0 LM head vs Ollama's 380 MiB blob), so they differ from token 6.
More striking: in Lesson 9.2's tour, the *same Ollama model* answered the same greedy request differently cold
("…in a fast, volatile form, allowing for quick access…") and warm ("…in a faster, more efficient manner…"): the
warm request hit the prompt cache, so prefill ran with a different batch shape and different kernels, shifting
logits enough to flip one near-tie. Greedy decoding is deterministic only for a fixed numerical path.

**Quality is the same class everywhere.** Every answer is wrong in the same way — "memory cache that stores
frequently accessed data", confusing the transformer KV cache with a key-value store. That is the 0.5B model's
knowledge limit, not a runtime property. Measure quality with likelihood metrics over many tokens (perplexity,
KL divergence vs fp32 — Module 12), not by eyeballing one greedy sample: single samples diverge for reasons
unrelated to quality.

**Speed: bytes and launches.**

| Runtime | Predicted | Measured decode | What explains it |
|---|---:|---:|---|
| Transformers bf16 / fp32 | ~20–30 | 23.1 / 26.4 | launch-bound; fp32 is *not* slower despite 2× bytes — the GPU is idle most of the step anyway |
| llama.cpp F16 | ~90 | 81.6 | bandwidth-bound, η ≈ 0.6 |
| llama.cpp Q8_0 | ~215 | 203.8 | η ≈ 0.80 |
| llama.cpp Q4_K_M | ~240 | 221.1 | fixed per-token costs start to dominate at ~4.5 ms/token |
| Ollama Q4_K_M | ~240 | 225.6 | same engine (bundled llama-server), smaller file |

Through HTTP the llama.cpp numbers are ~12 % below `llama-bench` (Lesson 9.1: 233 and 251 tok/s for Q8_0 and
Q4_K_M) because each token is a JSON/SSE event, the sampler runs on the CPU, and 64 tokens include ramp-up.

**TTFT.** 30-token prompts: llama.cpp 9–20 ms, Ollama 20 ms (Go proxy hop + template), Transformers 40–53 ms (Python
prefill + first launch storm). For short prompts TTFT is overhead; for 4,000-token prompts it becomes prefill
compute (llama.cpp ~12,000 tok/s here → ~0.35 s; Lesson 9.1 `-ub` table).

**Memory.** Transformers bf16 1,117 MiB vs llama.cpp F16 1,134 MiB — same precision class, similar footprint.
Q8_0 676 MiB, Q4_K_M 548 MiB, Ollama 461 MiB (`size_vram`, smaller blob, plus 48 MiB KV). fp32 doubles memory for
no speed gain on this GPU.

## 6. Performance implications

- For **one user on this laptop**, llama.cpp/Ollama with Q8_0 or Q4_K_M give ~9–10× the decode speed of plain
  Transformers at half the memory. The quantization step from Q8_0 to Q4_K_M buys little speed on a 0.5B model;
  on a 7B model it is the difference between fitting in 6 GiB or not.
- If you need **numerical fidelity** (evaluation, regression tests), compare against fp32 Transformers and prefer
  Q8_0 GGUF over Q4 when you must use llama.cpp.
- For **many users**, single-stream numbers do not transfer: Project P5 runs the same three runtimes at
  concurrency 1/2/4 and shows llama.cpp's continuous batching raising aggregate throughput while Ollama
  (default `OLLAMA_NUM_PARALLEL=1`) and naive in-process Transformers queue requests.

## 7. Experiments

1. **Template sabotage.** Remove the system message from `messages_for()` and rerun. Which runtimes now report a
   different prompt-token count? (Transformers and llama-server inject Qwen's default system prompt; Ollama's
   `SYSTEM` line injects the same text — verify.)
2. **Default sampling.** Remove `temperature` from the llama.cpp and Ollama requests and `do_sample=False` from
   Transformers. Run each three times. Record how many distinct outputs you get per runtime.
3. **Logit-level agreement.** For prompt 1, take the fp32 Transformers greedy tokens as the reference; teacher-force
   them through bf16 Transformers and through llama-server's `/completion` with `n_probs` (or `llama-perplexity
   --kl-divergence`) and compute the KL divergence per token. Which precision is closest to fp32?
4. **Longer outputs.** `--max-tokens 256`: does decode tok/s drop as the KV cache grows? By how much for each
   runtime, and why is Transformers' drop proportionally smaller?
5. **CPU track.** Re-run llama.cpp with `-ngl 0` (edit the server args) and compare decode speed with Lesson 9.1's
   `-t` sweep.

## 8. Common mistakes

- Comparing a Q4 GGUF with bf16 Transformers and calling it an engine comparison.
- Not checking prompt-token counts (templates silently differ).
- Using each runtime's default sampling.
- Including client construction, model load or first-request initialization in TTFT.
- Judging quality from one greedy sample.
- Running other GPU or CPU work during the measurement (use the lab lock; CPU-heavy jobs also perturb results, as
  Lesson 9.1's noisy `-ngl 0` run showed).

## 9. Best practices

- Record per row: runtime + version, file/revision, precision, context, KV dtype, decoding, max tokens, warm-up,
  repetitions — `save_result` stores them with the hardware.
- Print the evidence of fairness (prompt tokens, new tokens) next to the speed numbers.
- Keep an fp32 (or at least bf16) Transformers run as the numerical reference.
- Report mean ± stdev over repetitions (P5 does), not single runs.

## 10. Knowledge checks

1. Why do all runtimes report 30 prompt tokens, and what would a count of ~50 indicate?
2. Why does llama.cpp Q8_0 agree with fp32 Transformers longer than bf16 Transformers does?
3. Transformers fp32 reads twice the bytes of bf16 yet decodes slightly faster here. Explain.
4. Ollama returned two different greedy answers for the same request. Give the mechanism.
5. Predict decode tok/s for a 7B Q4_K_M model (4.4 GB per token) in llama.cpp on this GPU, and for the same model
   in bf16 Transformers if it fit.
6. *Exercise:* add a `--compare-to fp32` option to `three_runtimes_lab.py` that computes word agreement against the
   fp32 run instead of bf16.

<details>
<summary>Answers</summary>

1. All three render the same ChatML text from an explicit system + user message. ~50 tokens would mean an extra
   default system prompt ("You are Qwen, created by Alibaba Cloud…") was injected or the template differs.
2. llama.cpp computes activations and accumulates in f32 (weights are dequantized on the fly), so its only error
   source is the 8-bit weight rounding; bf16 Transformers rounds every intermediate activation to bf16, which perturbs
   logits more than Q8_0 weight rounding does here.
3. Decode is launch-bound: the GPU is busy only a fraction of each ~40 ms step, so doubling the kernel time (a few
   ms) is hidden behind the CPU overhead; fp32 kernels may also avoid some conversion ops.
4. The warm request hit the prompt cache, so the prompt was processed differently (no or partial prefill, different
   batch shapes and kernels); tiny logit differences flipped a near-tie at some step, and greedy decoding diverged.
5. Ceiling `134 / 4.4 ≈ 30 tok/s`; at η ≈ 0.75 → ~23 tok/s (if it fits; on 6 GiB it needs a short context or
   partial offload). bf16 would be 15 GB — it does not fit; on a GPU where it fits, the ceiling would be ~9 tok/s
   at this bandwidth, and launch overhead would matter much less relative to 110 ms of memory time.
6. Keep the rows in a dict keyed by `(label, precision)`; pick `ref = rows_by_key[("transformers", args.compare_to)]`
   and compute `common_prefix_words` against it.

</details>

## References

- llama.cpp server API: https://github.com/ggml-org/llama.cpp/tree/master/tools/server
- Ollama API: https://github.com/ollama/ollama/blob/main/docs/api.md
- Transformers generation: https://huggingface.co/docs/transformers/main/en/generation_strategies
- Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic" (non-associativity):
  https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html
- llama.cpp `llama-perplexity --kl-divergence` (quantization quality vs a reference):
  https://github.com/ggml-org/llama.cpp/tree/master/tools/perplexity

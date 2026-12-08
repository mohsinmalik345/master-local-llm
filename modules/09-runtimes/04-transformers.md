# Lesson 9.4 — Hugging Face Transformers

> **Track notes:** Runs everywhere PyTorch runs. NVIDIA Linux/Windows/WSL2: CUDA wheels of torch. Apple Silicon:
> `device="mps"` (bf16 supported on recent macOS; some kernels fall back to CPU). CPU-only: works, ~5–20 tok/s for
> a 0.5B model. FlashAttention-2/3 and `torch.compile` (which needs Triton) are Linux-first: on native Windows
> there is no official Triton wheel, which matters below. **Prerequisites:** 1.4, 1.5, 7.1, 8.1. **Effort:** 2–3 h.

## 1. Learning objectives

1. Load a model correctly in Transformers 5.x (`dtype=`, `device_map`, `revision`, `attn_implementation`) and
   know what each argument changes.
2. Explain `GenerationConfig`: where its defaults come from and how they silently change outputs.
3. Choose an attention implementation (`eager`, `sdpa`, `flash_attention_2/3`, `flex_attention`) and a KV-cache
   implementation (`dynamic`, `static`, `offloaded`, `offloaded_static`, `quantized`, `paged`).
4. Use quantization configs (`BitsAndBytesConfig`, `GPTQConfig`, `AwqConfig`, `TorchAoConfig`, …) and offloading.
5. Profile generation and explain why plain `generate()` decodes ~10× slower than llama.cpp on the same GPU —
   and what Transformers offers to close the gap (static cache + compile, continuous batching, `transformers serve`).

Everything here was checked against the installed **transformers 5.25.1** source and run with torch 2.8.0+cu128.

## 2. Conceptual explanation

**Transformers** is the reference implementation of most open models: when a lab releases a model, the
Transformers code (or `trust_remote_code` code, Lesson 10.1) is the definition every other engine is checked
against. It is a *library*, not a server: you load a PyTorch `nn.Module` and call `generate()` in your own
process. Strengths and weaknesses follow from that:

| Strength | Weakness |
|---|---|
| Every architecture, day one; exact reference numerics | Python overhead per decode step; kernels launched one by one |
| Full access: logits, hidden states, attention, hooks, training (PEFT, TRL) | No built-in multi-user scheduler in plain `generate()` |
| Many quantization backends behind one `quantization_config` | int4 kernels tuned for memory saving, not speed |
| Runs the same code on CUDA, MPS, CPU, XPU | Memory management is PyTorch's caching allocator, not paged blocks (except in CB mode) |

Use it for research, evaluation, fine-tuning, and as ground truth when another engine disagrees (Lesson 9.6).
For serving, use a serving engine — or Transformers' own newer serving pieces (Section 3.5).

### What happens in `from_pretrained`

```
AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision=..., dtype=torch.bfloat16,
                                     device_map=None|"auto"|{...}, attn_implementation="sdpa",
                                     quantization_config=None|BitsAndBytesConfig(...))
  1. resolve repo + revision in the HF cache (download if needed)          -> Lesson 10.2
  2. config.json -> model_type "qwen2" -> Qwen2ForCausalLM                   -> Lesson 10.1
  3. build the module skeleton on the "meta" device (no memory)
  4. plan placement: device_map / max_memory (accelerate)                   -> Lesson 10.3
  5. stream tensors from *.safetensors (memory-mapped) into the target dtype/device,
     quantizing on the fly if quantization_config is set
  6. load generation_config.json into model.generation_config
```

In Transformers 5 the argument is **`dtype=`** (the old `torch_dtype=` is deprecated), and `dtype="auto"` uses the
checkpoint's dtype (`"torch_dtype": "bfloat16"` in Qwen's config).

## 3. Internal mechanics

### 3.1 GenerationConfig — the hidden defaults

`generate()` merges three layers, last wins: library defaults (greedy, `max_length=20`) ← the repo's
`generation_config.json` ← arguments you pass. Qwen2.5-0.5B-Instruct ships:

```
generation_config.json defaults: {'do_sample': True, 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20,
                                  'repetition_penalty': 1.1, 'eos_token_id': [151645, 151643], 'max_length': None}
```

So `model.generate(**inputs)` is **sampled with a repetition penalty**, not greedy. To get pure greedy decoding
you must pass `do_sample=False` *and* neutralize the penalty (`repetition_penalty=1.0`); setting
`temperature/top_p/top_k=None` silences warnings about sampling parameters that greedy ignores. Two
`eos_token_id`s (`<|im_end|>` and `<|endoftext|>`) end generation. The course's `TransformersBackend` and P1's
`sampling_kwargs()` do exactly this.

### 3.2 Attention implementations

`attn_implementation=` at load time, or `model.set_attn_implementation(...)` afterwards:

| Value | What it runs | Notes |
|---|---|---|
| `"eager"` | explicit `softmax(QKᵀ/√d)V` in PyTorch ops | materializes the score matrix; needed for `output_attentions=True` |
| `"sdpa"` (default) | `torch.nn.functional.scaled_dot_product_attention` | PyTorch picks FlashAttention-2 / memory-efficient / math kernels (Lesson 8.1) |
| `"flash_attention_2"` | Dao-AILab `flash-attn` package | `pip install flash-attn`; Linux wheels; fp16/bf16 only |
| `"flash_attention_3"` | FlashAttention-3 (Hopper) | H100-class GPUs |
| `"flex_attention"` | `torch.nn.attention.flex_attention` | compiled; custom masks |
| `"kernels-community/..."` | kernels downloaded from the Hub via the `kernels` package | pre-built FA variants without compiling |

For decode with a short context the choice barely matters (measured below); for long prompts `eager` is quadratic
in memory and much slower.

### 3.3 KV-cache implementations

`cache_implementation=` in `generate()` (or in `GenerationConfig`). In 5.25.1 the valid values are
`static, offloaded_static` (fixed-size), `dynamic, offloaded, quantized` (growing) and `paged` (continuous
batching):

| Cache | Memory behaviour | When |
|---|---|---|
| `dynamic` (default) | `DynamicCache`: per-layer tensors grown with `torch.cat` each step | simple, flexible |
| `static` | `StaticCache`: preallocated to `max_cache_len`; fixed shapes | enables `torch.compile`/CUDA graphs |
| `offloaded` | dynamic, but layers not in use live in CPU RAM; prefetched one layer ahead | long contexts on small GPUs |
| `offloaded_static` | static + offloaded | compile-friendly long context |
| `quantized` | stores older KV in 2/4-bit (`quanto` or `HQQ` backend), recent tokens in full precision | ~2–4× smaller KV, slower |
| `paged` | block-paged KV used by continuous batching (`generate_batch`, `transformers serve --continuous-batching`) | many concurrent requests |

**The Windows trap.** With `cache_implementation="static"` on CUDA, `generate()` automatically compiles the forward
pass with `torch.compile` (the "auto-compile criteria" in `generation/utils.py`). Compilation needs **Triton**,
which has no official Windows wheel, so on the reference machine the first attempt crashed with
`torch._inductor.exc.TritonMissing: Cannot find a working triton installation`. Passing `disable_compile=True`
runs the static cache without compiling. On Linux with Triton the compiled static cache is the fastest plain
Transformers decode path (typically 2–4× over dynamic for small batches).

### 3.4 Quantization configs

`quantization_config=` at load time quantizes on the fly or loads a pre-quantized checkpoint. Config classes in
5.25.1 include `BitsAndBytesConfig` (8-bit LLM.int8, 4-bit NF4/FP4), `GPTQConfig`, `AwqConfig`, `HqqConfig`,
`QuantoConfig`, `TorchAoConfig`, `CompressedTensorsConfig`, `FineGrainedFP8Config`, `FbgemmFp8Config`,
`Mxfp4Config`, `NVFP4Config`, `AqlmConfig`, `VptqConfig`, `HiggsConfig`, `SpQRConfig`, `BitNetQuantConfig`,
`GgufConfig` and more. Example (Module 5.4 measures them):

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import torch
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", quantization_config=bnb,
                                             device_map={"": 0})
```

Pre-quantized repos (GPTQ, AWQ, FP8, compressed-tensors) carry `quantization_config` inside `config.json`; you
load them with no extra argument as long as the backend package is installed. Transformers can also *read* GGUF
files (`from_pretrained(repo, gguf_file="...gguf")`) but it **dequantizes them to full precision** — useful for
inspection or fine-tuning, not for saving memory.

### 3.5 Serving pieces in Transformers 5

- `model.generate_batch(inputs=[[ids...], ...], generation_config=...)` — continuous batching with paged attention
  in-process (`init_continuous_batching()` for a persistent manager).
- `transformers serve` — an OpenAI-compatible FastAPI server (`/v1/chat/completions`, `/v1/models`, `/health`)
  with `--continuous-batching`, `--attn-implementation`, `--compile`, `--quantization bnb-4bit|bnb-8bit`
  (from `transformers serve --help` of 5.25.1; needs `pip install transformers[serving]`). It is convenient for
  development; dedicated engines remain faster for production.

### 3.6 Offloading

With `device_map="auto"` and a `max_memory` budget, accelerate puts whole decoder layers on GPU, CPU or disk and
moves weights to the GPU just-in-time for each forward pass (Lesson 10.3 measures it). Unlike llama.cpp — where a
CPU-resident layer is *computed* on the CPU — Transformers *copies* the layer's weights over PCIe every step, so a
1 GiB CPU-offloaded slice costs ~1 GiB / (~12 GB/s effective) ≈ 90 ms per token. Offloading makes a model *run*;
it does not make it fast.

## 4. Mathematics

**Why plain `generate()` is slow at batch 1.** A decode step for Qwen2.5-0.5B in bf16 must read
`W = 0.92 GiB` of weights; at 134 GB/s that is `0.988e9 / 134e9 = 7.4 ms` → a bandwidth ceiling of ~135 tok/s.
We measure ~23 tok/s (~43 ms/token). The rest is **host overhead**: Python executes the model's `forward` for 24
layers, each launching dozens of small CUDA kernels (norms, projections, RoPE, attention, SwiGLU, residual adds,
cache concatenation), plus logits processing and the stopping check. The profile in Section 5.3 counts
**~1,400 kernel launches per token** at ~24 µs of CPU time per launch — about 33 ms of pure launch cost before any
Python dispatch. The GPU sits idle waiting for the CPU.

The fixes attack the launch count: **CUDA graphs** record the whole step once and replay it with one launch
(llama.cpp's `graphs reused = 31`, vLLM's decode graphs, Transformers' compiled static cache); **kernel fusion**
merges small ops (Lesson 8.3). A fixed-shape cache is a precondition for graphs, which is why `static` exists.

**Bigger models hide the overhead.** For an 8B bf16 model the bandwidth time is `16 GB / 134 GB/s ≈ 120 ms`
per token; ~30 ms of overhead is then 20 %, not 80 %. Rule of thumb (*heuristic*): Python-launch overhead matters
most for small models, small batches and fast GPUs.

## 5. Practical implementation

### 5.1 Generation defaults, attention and cache implementations

[`code/hf_generation_tour.py`](code/hf_generation_tour.py) loads the model once, shows the repo defaults vs greedy
output, then times greedy decoding (one warm-up each) for four (attention, cache) combinations and logs every run
with `save_result("hf_generation_tour", ...)`.

```bash
~/llm-lab/venv/Scripts/python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python \
    modules/09-runtimes/code/hf_generation_tour.py --max-new-tokens 64
```

Output on the reference machine:

```
loaded Qwen/Qwen2.5-0.5B-Instruct (494.0 M params, bf16) on cuda in 4.31 s; weights 0.928 GiB
generation_config.json defaults: {'do_sample': True, 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'repetition_penalty': 1.1, 'eos_token_id': [151645, 151643], 'max_length': None}

repo defaults (sampled): 'A KVM (Kernel Virtual Machine) cache is a small, fast memory block used to store frequently accessed data between the operating system and the user space application processes, improving overall system performance by reducing unnecessary'
greedy                 : 'A KV cache is a type of memory storage that stores frequently accessed data in a fast, fast-access memory format, typically using a hash table or dictionary structure.'

triton installed: False (static cache is auto-compiled with torch.compile only if it is)

attn   cache        TTFT ms  decode tok/s  peak GiB  first words
sdpa   dynamic         52.3          23.3     0.938  'A KV cache is a type of memory storage t'
eager  dynamic         37.1          23.8     0.938  'A KV cache is a type of memory storage t'
sdpa   static          53.5          25.3     0.938  'A KV cache is a fast, on-disk memory cac'
sdpa   offloaded       43.9          21.7     0.937  'A KV cache is a type of memory storage t'
```

Observations:

1. **Repo defaults vs greedy.** The sampled answer drifted into "KVM (Kernel Virtual Machine)". Same model, same
   prompt — only `generation_config.json` differs. Any comparison that does not pin decoding is meaningless.
2. **Decode ~23 tok/s regardless of attention or cache** — the bottleneck is not attention (30 tokens of context)
   but per-step host overhead (Section 4). llama.cpp decodes the same model at ~230 tok/s.
3. **Static cache changed the text** ("a fast, on-disk memory cache…"). Greedy decoding is deterministic per
   *numerical path*; the static cache attends over a fixed-length, masked buffer, so the attention kernels and
   their reduction order differ, logits change in the last bits, and at a near-tie the argmax flips. From then on
   the continuation diverges. This is the same mechanism that makes engines disagree in Lesson 9.6.
4. **Peak memory 0.938 GiB** ≈ weights 0.928 GiB + 10 MiB of KV and activations. KV for ~100 tokens is
   `100 × 12 KiB = 1.2 MiB`; offloading it buys nothing at this size. It matters at 100K tokens (1.2 GiB here,
   12.5 GiB for an 8B Llama).
5. Eager's TTFT is not meaningfully lower: at 30 prompt tokens the differences are noise (±15 ms run to run).

### 5.2 Loading recipes (copy-paste reference)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
rev = "7ae557604adf67be50417f59c2c2f167def9a775"                     # pin the commit (Lesson 10.2)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision=rev)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct", revision=rev,
    dtype=torch.bfloat16,            # or "auto"
    device_map="cuda",               # or "auto" with max_memory={0: "4GiB", "cpu": "16GiB"} (Lesson 10.3)
    attn_implementation="sdpa",
)
gen = GenerationConfig(max_new_tokens=128, do_sample=False, repetition_penalty=1.0,
                       eos_token_id=[151645, 151643], pad_token_id=151643)
msgs = [{"role": "user", "content": "Hello"}]
inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                 return_dict=True).to(model.device)
out = model.generate(**inputs, generation_config=gen)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

Long context on a small GPU: `model.generate(**inputs, cache_implementation="offloaded")` or
`cache_implementation="quantized", cache_config={"backend": "quanto", "nbits": 4}` (needs `optimum-quanto`).

### 5.3 Profiling a decode step

[`code/hf_profile_decode.py`](code/hf_profile_decode.py) wraps 16 generated tokens in `torch.profiler` and compares
GPU kernel time with wall time.

```bash
~/llm-lab/venv/Scripts/python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python \
    modules/09-runtimes/code/hf_profile_decode.py --steps 16
```

Output on the reference machine (table trimmed to the main columns):

```
16 new tokens (1 prefill + 15 decode steps)
wall time per token      : 115.3 ms  (8.7 tok/s)
GPU kernel time per token: 17.78 ms  -> GPU busy 15% of the time
kernel launches per token: 1384

Top operators by self CPU time:
                Name    Self CPU %   Self CPU   Self CUDA   Self CUDA %   # of Calls
    cudaLaunchKernel        35.72%  520.063ms     0.000us         0.00%        21368
           aten::mul         6.92%  100.740ms     7.924ms         5.57%         4336
            aten::mm         5.38%   78.364ms    92.095ms        64.76%         1552
         aten::copy_         4.30%   62.660ms    10.117ms         7.11%         4524
         aten::addmm         4.18%   60.801ms     9.540ms         6.71%         1152
           aten::add         3.52%   51.253ms     3.632ms         2.55%         2368
           aten::bmm         2.77%   40.310ms     2.233ms         1.57%          768
           aten::cat         2.71%   39.390ms     3.637ms         2.56%         1584
Self CPU time total: 1.456s
Self CUDA time total: 142.210ms
```

(This run predates a fix in the script: the "GPU kernel time" line double-counted kernel time, because CPU ops and
their kernels both carry it. The table's `Self CUDA time total` is the correct figure: 142.2 ms / 16 = 8.9 ms per
token, so the GPU was busy ~8 % of the time. The fixed script has not yet been re-run on the reference machine.)

How to read it:

- **The GPU is busy ~8 % of the time.** Kernels take 8.9 ms per token; the CPU takes 115 ms to issue them. (The
  profiler itself adds overhead — unprofiled decode is ~43 ms/token, 23 tok/s — but the GPU-busy fraction stays
  low either way: 8.9 / 43 ≈ 21 % at best.)
- **~1,400 kernel launches per token**, each costing ~24 µs of CPU time in `cudaLaunchKernel` alone: 0.52 s of
  the 1.46 s CPU total is just launching. Python op dispatch (`aten::mul`, `aten::add`, `aten::cat` — RMSNorm,
  RoPE, residuals, the dynamic cache's concatenations) is most of the rest.
- **The real work is `aten::mm`: 65 % of GPU time**, 92 ms / 16 tokens = 5.8 ms per token — close to the 7.4 ms
  bandwidth estimate for reading 0.92 GiB of bf16 weights (the LM head is `mm`, the projections with bias
  are `addmm`). Remove the overhead and this model would decode at well over 100 tok/s in Transformers too.

## 6. Performance implications

| Configuration (Qwen2.5-0.5B, RTX 1000 Ada, batch 1) | Decode tok/s | Source |
|---|---:|---|
| Transformers bf16, dynamic cache, sdpa | 23 | this lesson |
| Transformers bf16, static cache, no compile (Windows) | 25 | this lesson |
| llama.cpp F16 GGUF (same precision class) | 85–92 | Lessons 9.1, 9.6 |
| llama.cpp Q4_K_M GGUF | 220–245 | Lessons 9.1, 9.6 |
| Bandwidth ceiling, bf16 weights | ~135 | Section 4 |

Transformers sits far *below* its own bandwidth ceiling at batch 1: the gap is overhead, not memory. Batching
amortizes overhead — 8 sequences in one `generate()` call cost little more per step than one — which is why
`generate_batch` / continuous batching recovers much of the throughput, and why evaluation harnesses batch.

Memory: Transformers keeps weights in the checkpoint dtype unless you quantize; there is no GGUF-style 4–6-bit
storage with fast kernels for batch-1 decode. bitsandbytes NF4 cuts weight memory ~3.5× but decodes slower than
bf16 on small models (dequantization overhead; Module 5.4).

## 7. Experiments

1. **Batch amortization.** Generate 64 tokens for 1, 4 and 16 copies of the prompt in one call (left padding:
   `tok.padding_side = "left"`). Plot aggregate tok/s. Predict first: if step time stays ~43 ms, aggregate
   tok/s scales ~linearly.
2. **Long prompt.** Build a 4,000-token prompt; compare TTFT and peak memory for `eager` vs `sdpa`. Use the score-
   matrix formula from Lesson 8.1 to predict eager's extra memory (`14 heads × 4000² × 4 B ≈ 0.84 GiB` per layer
   at fp32 scores).
3. **Quantized cache.** Install `optimum-quanto` into the course venv and compare `quantized` vs `dynamic` peak
   memory and tok/s at 8,000 tokens of context.
4. 🔒 **Compiled static cache** (Linux/WSL2 with Triton): same script without `disable_compile`; record the first
   (compilation) call separately from steady-state tok/s.
5. **`transformers serve`**: `pip install "transformers[serving]"`, run
   `transformers serve Qwen/Qwen2.5-0.5B-Instruct --port 8100`, point P5's OpenAI client at it.

## 8. Common mistakes

- Calling `generate()` without pinning decoding: you inherit `generation_config.json` (sampling + penalty).
- `torch_dtype=` (deprecated in v5) or no dtype at all on old code paths (fp32: 2× memory, slower).
- Forgetting `add_generation_prompt=True`: the model continues the user turn instead of answering.
- Measuring time without `torch.cuda.synchronize()` (GPU work is asynchronous; `llmlab.measure` handles it).
- Timing the first call (CUDA context, cuBLAS init, kernel selection).
- Using `static` cache on Windows without `disable_compile=True` → `TritonMissing`.
- Loading a GGUF in Transformers to "save memory" — it is dequantized.
- Right-padding batched prompts for a decoder-only model (use left padding).

## 9. Best practices

- Pin `revision`, set `dtype` explicitly, pass an explicit `GenerationConfig` in benchmarks and evaluations.
- Use Transformers as the **numerical reference**: when two engines disagree, compare their logits with the bf16
  (or fp32) Transformers run on the same tokens.
- Profile before optimizing; if the GPU is idle most of the step, reduce launches (batching, static cache +
  compile, CUDA graphs) rather than buying bandwidth.
- For serving, move to a serving engine (llama.cpp, vLLM, SGLang) or at least `generate_batch`/`transformers serve
  --continuous-batching`.

## 10. Knowledge checks

1. What does `model.generate(**inputs)` do for Qwen2.5-0.5B-Instruct if you pass nothing else?
2. Why does changing the KV-cache implementation change greedy output?
3. The bandwidth ceiling for bf16 Qwen2.5-0.5B on this GPU is ~135 tok/s; Transformers reaches 23. Where does the
   time go, and name two techniques that recover it.
4. Why does a static cache trigger `torch.compile` and why did that fail on the reference machine?
5. *Exercise:* modify `hf_generation_tour.py` to add a batch dimension (`--batch 1 4 16`) and report aggregate tok/s.
6. *Exercise:* using `output_logits=True, return_dict_in_generate=True`, find the first step where the `dynamic` and
   `static` greedy runs choose different tokens and print the top-2 logit gap at that step.

<details>
<summary>Answers</summary>

1. Samples with `temperature 0.7, top_p 0.8, top_k 20` and `repetition_penalty 1.1` (from
   `generation_config.json`), stopping at `<|im_end|>` or `<|endoftext|>`; `max_new_tokens` falls back to the
   library default length if unset.
2. Different caches use different tensor layouts and attention kernels (masked fixed-length buffer vs exact-length
   tensors), so floating-point reductions happen in a different order; bf16 logits differ slightly, and when the
   top-2 logits are within that noise the argmax flips; the sequences then diverge.
3. Host overhead: Python and kernel launches (~1,400 small kernels per token, measured) leave the GPU idle most of the step.
   Recover with CUDA graphs (static cache + `torch.compile`), kernel fusion, and batching/continuous batching.
4. `generate()`'s auto-compile criteria are met on CUDA with a compileable (static) cache; `torch.compile`'s
   Inductor backend generates Triton kernels, and Triton is not installed (no official Windows wheel).
5. Repeat the messages `b` times, `tok.padding_side = "left"`, `apply_chat_template(..., padding=True)`; aggregate
   tok/s = `b × new_tokens / total_s`.
6. Run both with `output_logits=True, return_dict_in_generate=True`; walk `out.sequences` from the prompt length;
   at the first mismatch, `torch.topk(out.logits[i][0], 2)` — the gap is typically < 0.1 logits.

</details>

## References

- Transformers docs — generation strategies and `GenerationConfig`: https://huggingface.co/docs/transformers/main/en/generation_strategies
- KV-cache strategies: https://huggingface.co/docs/transformers/main/en/kv_cache
- Attention interface / `attn_implementation`: https://huggingface.co/docs/transformers/main/en/attention_interface
- Quantization overview: https://huggingface.co/docs/transformers/main/en/quantization/overview
- Installed source: `transformers/generation/configuration_utils.py` (cache implementations),
  `transformers/generation/utils.py` (`_valid_auto_compile_criteria`), `transformers/utils/quantization_config.py`
- PyTorch profiler: https://pytorch.org/docs/stable/profiler.html

# Lesson 7.4 — KV cache in real engines

> **Track notes:** Transformers and llama.cpp parts run on the reference Windows laptop (and on Linux/WSL2/Apple with
> the matching builds). vLLM sections are `🔒 Requires: Linux (or WSL2) + NVIDIA GPU with vLLM installed`; their flags
> are taken from the vLLM documentation (docs.vllm.ai, "latest", read December 2026) and are **unverified-here**
> because vLLM is not installed on the reference machine. **Prerequisites:** Lessons 7.1–7.3. **Effort:** 2 hours.

## 1. Learning objectives

1. Configure the KV cache in Hugging Face Transformers 5.25 (cache classes, `cache_implementation`, `cache_config`).
2. Configure it in llama.cpp (build b12952): context size, K/V types, flash attention, parallel slots and the unified
   buffer, cache reuse, SWA, KV offload — and read what the engine actually allocated.
3. Configure it in vLLM: KV dtype, memory fraction, prefix caching, block size, maximum length and sequences, KV
   offloading — and understand why vLLM "takes 90% of the GPU".
4. Translate one memory plan into the three engines' settings.

## 2. Conceptual explanation

Every engine answers the same four questions differently:

| Question | Transformers | llama.cpp | vLLM |
|---|---|---|---|
| When is KV memory reserved? | as tokens arrive (`DynamicCache`), or up front (`StaticCache`) | up front, for `-c` cells | up front: a pool of blocks sized from free memory |
| Granularity | whole tensors per layer, grown by `cat` | cells (one per token position) in one buffer per layer | blocks of `block_size` tokens |
| How are concurrent sequences laid out? | a batch dimension (padding) | sequences share one buffer; each cell is tagged with a sequence id | block tables per sequence (Lesson 7.3) |
| KV precision options | BF16/FP16; `QuantizedCache` (fp8, quanto int2/4, hqq int1–8) | f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1 (separately for K and V) | auto (model dtype), fp8 (e4m3/e5m2) and several newer formats |

## 3. Internal mechanics

### 3.1 Hugging Face Transformers 5.25

Verified in the installed `transformers/cache_utils.py` and `generation/configuration_utils.py`:

| `cache_implementation=` | Class built by `generate()` | Notes |
|---|---|---|
| `None` / `"dynamic"` | `DynamicCache` | default; one `DynamicLayer` per layer (`DynamicSlidingWindowLayer` for SWA layers, linear-attention layers for hybrids) |
| `"static"` | `StaticCache(config, max_cache_len)` | pre-allocated; fixed shapes for `torch.compile`/CUDA graphs; `max_cache_len` in `GenerationConfig` pre-sizes it across calls |
| `"offloaded"` | `DynamicCache(config, offloading=True)` | layers live on CPU and are prefetched one layer ahead on a side stream (there is no separate `OffloadedCache` class in 5.25; the `generate` docstring calls the flag `offloaded=True`, the constructor argument is `offloading=True`) |
| `"offloaded_static"` | `StaticCache(..., offloading=True)` | |
| `"quantized"` | `QuantizedCache(backend, config, ...)` with `cache_config={"backend": ...}` | backends: `"quanto"` (needs `optimum-quanto`; nbits 2 or 4), `"hqq"` (needs `hqq`; nbits 1, 2, 3, 4, 8), `"fp8"` (built in; per-tensor `float8_e4m3fn` scale frozen after the first update; no residual window). Only for models whose layers are all full attention. Default backend when unspecified: quanto. |
| `"paged"` | used by `generate_batch` / continuous batching | Transformers' own paged attention (M08) |

You can also build the object yourself and pass it: `model.generate(ids, cache=StaticCache(config=model.config,
max_cache_len=8192))`. Note the keyword: transformers 5.x renamed `past_key_values` to `cache` (the old name still
works with a deprecation warning that says it will be removed in 5.40/6.0).

`torch.compile` + `StaticCache` (`model.forward = torch.compile(model.forward, mode="reduce-overhead")` or
`generation_config.compile_config`) removes Python and launch overhead from decode by capturing CUDA graphs —
typically the largest decode speedup available in Transformers for small batches. `🔒 Requires: Triton` (Linux/WSL2;
not installed on the Windows reference machine). M08 Lesson 8.3 covers it.

### 3.2 llama.cpp (b12952) — every flag verified with `llama-server --help`

| Flag | Meaning | Default |
|---|---|---|
| `-c, --ctx-size N` | KV cells to allocate (shared by all slots) | `0` = the model's trained context |
| `-ctk, --cache-type-k T` / `-ctv, --cache-type-v T` | K / V storage type: `f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1` | `f16` |
| `-fa, --flash-attn on|off|auto` | flash-attention kernels; **a quantized V cache requires FA** (verified in §5.1: `quantized V cache requires flash_attn to be enabled`) | `auto` |
| `-np, --parallel N` | server slots (concurrent requests) | `-1` = auto |
| `-kvu, --kv-unified` / `-no-kvu` | one KV buffer shared by all sequences vs a fixed `c / np` share per slot | enabled if the number of slots is auto |
| `--kv-unified-per-slot N` | context limit per slot; without `-c` the pool is `np × N` | unset |
| `--cache-reuse N` | reuse chunks ≥ N tokens of a previous prompt via KV shifting (requires prompt caching) | `0` (off) |
| `-cram, --cache-ram N` | MiB of host RAM for saved prompt caches | 8192 |
| `--swa-full` | allocate full-length KV for sliding-window layers (enables prefix reuse at a memory cost) | off |
| `-kvo / -nkvo, --no-kv-offload` | keep the KV cache in host RAM instead of VRAM | KV on GPU |
| `--context-shift` | when the context is full, drop old tokens and shift the rest (infinite generation) | off |
| `-ub, --ubatch-size N` / `-b` | physical / logical micro-batch: sizes the compute buffer (Lesson 6.3) | 512 / 2048 |
| `--fit on|off` | auto-adjust unset args (e.g. `-c`) to fit device memory, keeping `--fit-target` MiB free (1024) | **on** |
| `--slot-save-path PATH` | save/restore slot KV caches to disk via the API | off |

The build's start-up line lists which K/V type pairs have FA kernels: `FA_QUANTS = q4_0-q4_0, q8_0-q8_0, f16-f16,
bf16-bf16, f8_e4m3-f8_e4m3` — mixed pairs such as K q8_0 / V q4_0 may fall back to slower paths (GGML_CUDA_FA_ALL_QUANTS
build option). Prefer matched pairs on prebuilt binaries.

**`-np` and `-c` interact.** With an explicit `-np 4 -c 8192` and the non-unified layout, each slot gets
`n_ctx_seq = 8192 / 4 = 2048` tokens; the KV buffer is still 8192 cells. With `-kvu`, all slots draw from one
8192-cell pool, so one long conversation can use more while others are short (the total is still bounded).

**`--cache-reuse`.** By default a slot reuses the longest common *prefix* of the new prompt and its previous prompt
(prompt caching). `--cache-reuse 256` additionally finds chunks of ≥ 256 tokens that moved to a different position
(e.g. a chat history after the system prompt was edited) and *shifts* their cached K by re-applying RoPE for the new
position instead of recomputing.

### 3.3 vLLM (🔒 Linux + NVIDIA; unverified-here, from docs.vllm.ai "latest", December 2026)

| Flag | Meaning |
|---|---|
| `--gpu-memory-utilization F` | fraction of total GPU memory vLLM may use. After loading weights it profiles a worst-case forward pass; **everything left inside the fraction becomes KV blocks**. Long-standing default 0.9; the latest docs describe a mode-dependent default (0.92, or 1.0 with an "extensible" KV cache) — check `vllm serve --help` for your version |
| `--kv-cache-memory-bytes N` | set the KV pool size directly (overrides the fraction) |
| `--kv-cache-dtype` | `auto` (= model dtype), `fp8` / `fp8_e4m3` / `fp8_e5m2`, plus newer formats in recent versions (`fp8_ds_mla`, NVFP4 variants, per-token-head int8/int4, …) |
| `--enable-prefix-caching` / `--disable-prefix-caching` | automatic prefix caching (hash of full blocks, Lesson 7.3); enabled by default in the V1 engine |
| `--block-size N` | tokens per KV block (16 on CUDA in the PagedAttention design) |
| `--max-model-len N` | maximum tokens per sequence (defaults to the model config); vLLM refuses to start if one sequence of this length does not fit in the pool |
| `--max-num-seqs N` | maximum concurrent sequences in a batch |
| `--kv-offloading-size GiB`, `--kv-offloading-backend native|lmcache` | offload KV blocks to CPU memory |
| `--cpu-offload-gb N` | offload *weights* (not KV) to CPU |

At start-up vLLM logs the pool it created ("GPU KV cache size: N tokens" and "Maximum concurrency for L tokens per
request: X") — the exact numbers of Lesson 7.2's users-per-GPU table, computed by the engine.

```bash
# 🔒 Requires: Linux/WSL2 + NVIDIA GPU + `pip install vllm` (not run here)
vllm serve Qwen/Qwen2.5-0.5B-Instruct --max-model-len 32768 --gpu-memory-utilization 0.85 \
    --kv-cache-dtype fp8 --enable-prefix-caching --block-size 16 --max-num-seqs 64
```

## 4. Mathematics

### 4.1 One plan, three engines

Plan: Qwen2.5-0.5B, 4 concurrent users × 8K tokens, q8_0-class KV.

```
KV = 4 × 8192 × 12,288 B × (1.0625 / 2) = 204 MiB  (q8_0)       |  FP8: 4 × 8192 × 6,144 B = 192 MiB
```

| Engine | Settings |
|---|---|
| llama.cpp | `llama-server -m qwen2.5-0.5b-instruct-q8_0.gguf -c 32768 -np 4 -ctk q8_0 -ctv q8_0 -fa on` (KV buffer 204 MiB) |
| vLLM | `--max-model-len 8192 --max-num-seqs 4 --kv-cache-dtype fp8` and either `--kv-cache-memory-bytes 256M` or a small `--gpu-memory-utilization` |
| Transformers | batch of 4 with `QuantizedCache("fp8", config)` (grows dynamically up to 192 MiB) |

### 4.2 vLLM's pool

```
KV_pool = gpu_memory_utilization × total − weights − peak_activations − non-torch overhead
tokens  = KV_pool / bytes_per_token          concurrency(L) = tokens / L
```

On an 80 GiB H100 with Llama-3.1-8B BF16 (15 GiB) at 0.9: ≈ 72 − 15 − ~3 ≈ 54 GiB → 54 GiB / 128 KiB ≈ 442K tokens
→ ≈ 54 concurrent 8K requests (13.5 at 32K). With `fp8` KV, twice that.

## 5. Practical implementation

### 5.1 llama.cpp: what `-np`, `-kvu` and `-ctk/-ctv` really allocate

`code/llama_server_slots.py` starts `llama-server` with each argument set, waits for "listening", reads the
`/slots` endpoint and the start-up log, then stops the server:

```bash
python tools/gpu_lock_run.py python modules/07-kv-cache/code/llama_server_slots.py
```

Output on the reference machine (b12952, Qwen2.5-0.5B FP16 GGUF):

```
arguments                                  | kv_unified | n_ctx_seq |  KV MiB | slots n_ctx
-np 1 -c 8192                              |      false |      8192 |    96.0 | [8192]
-np 4 -c 8192                              |      false |      2048 |    96.0 | [2048, 2048, 2048, 2048]
-np 4 -c 8192 -kvu                         |       true |      8192 |    96.0 | [8192, 8192, 8192, 8192]
-np 4 -c 8192 -ctk q8_0 -ctv q8_0          |      false |      2048 |    51.0 | [2048, 2048, 2048, 2048]
```

- `-np` never changes the buffer (96 MiB = 8192 cells × 12 KiB): it divides it. Without `-kvu`, each of 4 slots gets
  `n_ctx_seq` = 2,048 tokens — a prompt longer than that fails in its slot even though the GPU holds 8K cells.
- With `-kvu` every slot reports `n_ctx` 8192: they share one pool; the sum of live tokens is still ≤ 8192.
- `-ctk q8_0 -ctv q8_0` → 51.0 MiB = 96 × 1.0625 / 2, exactly as the formula with block scales predicts.

The flash-attention requirement for a quantized V cache, verified on the same build:

```
$ llama-completion -m qwen2.5-0.5b-instruct-fp16.gguf -c 4096 -ctk q8_0 -ctv q4_0 -fa off ...
E llama_init_from_model: quantized V cache requires flash_attn to be enabled
E llama_completion: error: unable to create context
```

### 5.2 Transformers: the cache classes

`code/hf_cache_demo.py` builds each cache object explicitly and passes it to `generate(cache=...)` with the same
4,096-token wikitext prompt and 64 greedy tokens:

```bash
python tools/gpu_lock_run.py python modules/07-kv-cache/code/hf_cache_demo.py --prompt-tokens 4096
```

The same run as Lesson 7.3 §5.2 (Qwen2.5-0.5B, 4,096 + 64 tokens): `dynamic` and `static` hold 54.4 MiB, `offloaded` 3.0 MiB on the GPU (12% lower decode speed), `quantized-fp8` 24.4 MiB, quanto/HQQ int4 14.2 MiB at 39–59% lower decode speed. See that lesson for the full table and the FP8 NaN caveat.

### 5.3 Reading the engine's own numbers

- llama.cpp: `-lv 4` → `llama_kv_cache: size = … (N cells, L layers, S/S seqs), K (type): … MiB, V (type): … MiB`.
- vLLM: "GPU KV cache size: … tokens", "Maximum concurrency …".
- Transformers: sum `layer.keys.nbytes + layer.values.nbytes` over `cache.layers` (quantized layers keep their data
  in `_quantized_keys`/`_quantized_values`, in a backend-specific layout — measure with `torch.cuda.memory_allocated`).

## 6. Performance implications

| Setting | Memory | Speed | Accuracy |
|---|---|---|---|
| llama.cpp `-ctk q8_0 -ctv q8_0` | KV × 0.53 | ≈ same short; measured slower at 32K here (71 vs 93 tok/s, dequant cost > saved bandwidth for a 0.5B model) | negligible (Lesson 7.5) |
| llama.cpp `q4_0/q4_0` | × 0.28 | similar | q4_0 K: PPL 12.9 → 108 on Qwen2.5-0.5B; K q8_0 + V q4_0: +1.8% (7.5) |
| `-fa on` | removes the O(n²) score buffer from the compute graph | faster prefill at long context | identical math (different rounding) |
| `-np N` (non-unified) | same buffer, split N ways | aggregate throughput ↑ with N (7.5) | — |
| `-nkvo` | KV moves to host RAM | decode much slower (KV read over PCIe every step) | — |
| vLLM `fp8` KV | × 0.5 | more concurrency; FP8 tensor-core attention on Hopper/Ada+ | small; per-tensor scales (`--calculate-kv-scales`, version-dependent) improve it |
| HF `StaticCache` + compile | fixed max | large decode speedup (CUDA graphs) | identical |
| HF `offloaded` | GPU holds ~1–2 layers of KV | slower decode (PCIe transfers per layer), hidden partly by prefetch | identical |

## 7. Experiments

1. Start `llama-server -c 16384 -np 4` without `-kvu`, send a 5,000-token prompt to one slot. What happens? Repeat
   with `-kvu`. (Expect a context-exceeded error without `-kvu`: each slot has 4,096 cells.)
2. With `--cache-reuse 256`, send the same long prompt twice with one sentence changed near the start; compare the
   `prompt eval time` lines.
3. Run `hf_cache_demo.py --prompt-tokens 8192` and compare `offloaded` decode tok/s with `dynamic`.
4. (🔒 vLLM) Start vLLM with `--gpu-memory-utilization 0.5` and `0.9`; record the "GPU KV cache size" line for each.

## 8. Common mistakes

- `-ctv q4_0` with `-fa off`: b12952 refuses to create the context ("quantized V cache requires flash_attn"); `auto` works when FA is available — be explicit.
- Assuming `-np 4 -c 8192` gives each user 8,192 tokens. It gives 2,048 each unless unified.
- Leaving `--fit on` (default) while benchmarking: your `-c` may silently change.
- Reading vLLM's 90% GPU usage as a leak; or setting `--gpu-memory-utilization` low and then wondering why
  `--max-model-len` fails at start-up.
- Passing `past_key_values=` in new Transformers code (deprecated: use `cache=`) or expecting `QuantizedCache` to work
  on sliding-window/hybrid models (it raises a `ValueError`).
- Mixing K/V quant types not covered by the build's FA kernels and blaming "quantized KV" for the slowdown.

## 9. Best practices

- Always read back what the engine allocated (llama.cpp `-lv 4`, vLLM start-up log) and compare with your plan.
- llama.cpp: use `-kvu` for chat servers with uneven conversation lengths; set `-c` = users × typical context.
- Start with q8_0 (llama.cpp) / fp8 (vLLM) KV when memory-bound; validate with Lesson 7.5's accuracy tests before
  going lower.
- Keep prefix caching on for chat/agent workloads with shared system prompts.
- In Transformers, use `StaticCache` + `torch.compile` for latency-critical single-stream decode on Linux.

## 10. Knowledge checks

1. Which llama.cpp flag pair halves KV memory with negligible quality loss, and which other flag must be on?
2. `llama-server -c 32768 -np 8`: how many tokens can one conversation hold, with and without `-kvu`?
3. Why does vLLM need to know `--max-model-len` at start-up?
4. What does `cache_implementation="offloaded"` build in transformers 5.25, and what does it cost?
5. *Exercise:* extend `llama_server_slots.py` to send a request with `curl`/`urllib` to `/completion` and print the
   `timings` object of the response for a cached vs uncached prompt.
6. *Exercise:* write the three-engine settings for Llama-3.1-8B, 8 users × 16K tokens, on a 48 GiB GPU.

<details><summary>Answers</summary>

1. `-ctk q8_0 -ctv q8_0` with `-fa on` (required for the quantized V).
2. Without `-kvu`: 32768 / 8 = 4,096 tokens per slot. With `-kvu`: up to 32,768 if the other slots are idle; the
   pool is shared.
3. It must guarantee that at least one sequence of maximum length fits in the KV pool; otherwise a request could
   never complete. It also sizes RoPE/position buffers and scheduling limits.
4. A `DynamicCache(config, offloading=True)`: KV of non-current layers is kept in CPU RAM and prefetched one layer
   ahead. GPU memory for KV drops to about one or two layers' worth; decode slows down because every step moves the
   whole cache over PCIe (partly overlapped with compute).
5. POST `{"prompt": ..., "n_predict": 16, "cache_prompt": true}` and read `timings.prompt_n` / `prompt_ms`.
6. KV FP16 = 8 × 16,384 × 128 KiB = 16 GiB; weights Q4_K_M 4.5 GiB → llama.cpp `-c 131072 -np 8 -kvu -fa on`
   (optionally `-ctk q8_0 -ctv q8_0` → 8.5 GiB); vLLM `--max-model-len 16384 --max-num-seqs 8` (BF16 weights 15 GiB
   + 16 GiB KV fits 48 GiB at 0.9); Transformers batch 8, `StaticCache(max_cache_len=16384)`.
</details>

## References

- Hugging Face Transformers, *KV cache strategies*, https://huggingface.co/docs/transformers/en/kv_cache ; source:
  `transformers/cache_utils.py` (5.25.1)
- llama.cpp server README, https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- llama.cpp SWA cache discussion (linked from `--swa-full` help), https://github.com/ggml-org/llama.cpp/pull/13194
- vLLM engine arguments, https://docs.vllm.ai/en/latest/configuration/engine_args.html
- vLLM automatic prefix caching design, https://docs.vllm.ai/en/latest/design/prefix_caching.html
- Kwon et al., *PagedAttention* (2023), https://arxiv.org/abs/2309.06180

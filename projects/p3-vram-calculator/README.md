# Project 3 — VRAM calculator

> **After:** Module 6. **Builds on:** `llmlab.vram` (Lessons 6.1–6.4). **Runs on:** any machine (CPU only; `--hf`
> needs internet for a few KB of `config.json`). **Effort:** 4–6 hours including extensions.

## Goal

A command-line tool that answers, before you download anything: *"Will this model, at this quantization, with this
KV precision, context and number of users, fit on my GPU — and if not, what is the largest context that does?"* —
and a `compare` mode that prints a memory-budget table across configurations for a given GPU.

```
$ python vram_calc.py estimate --hf Qwen/Qwen2.5-7B-Instruct --weights q4_k_m --context 32768 --budget 8
Qwen/Qwen2.5-7B-Instruct: 7.62B params, 28 layers, 28 query heads, 4 KV heads x head_dim 128
  trained max context (max_position_embeddings): 32768
  weights q4_k_m, KV fp16, context 32768, sequences 1 (batch 1 x concurrent 1)
  weights         4.30 GiB
  KV cache        1.75 GiB   (56.0 KiB/token/sequence averaged over the context)
  additional      0.76 GiB   (activations + fragmentation + 0.6 GiB runtime)
  TOTAL           6.81 GiB   (estimate)
  budget 8.0 GiB -> fits: yes, headroom +1.19 GiB, max affordable context at these settings: 53760 tokens/sequence
  note: the model was trained for 32768 tokens; memory is not the only limit on context
```

## Background

Module 6 built the memory model:

```
total = weights + KV cache + activations + fragmentation + runtime overhead
        └ exact ┘  └ exact ┘  └──────────── heuristic, calibrated in Lesson 6.3 ────────────┘
```

All formulas live in `llmlab/vram.py`. **This project does not re-implement them**: it is the input/output layer —
argument parsing, config loading (including gated repositories), aliases for engine-specific dtype names, and table
formatting. Keeping the math in one place means a calibration fix in `llmlab` improves every tool at once.

## Architecture

```
                       ┌────────────────────── vram_calc.py ───────────────────────┐
 --hf repo ──► load_hf_config() ──┐                                                │
 --config file ──► json.load ─────┼─► spec_from_args() ──► ModelSpec               │
 --example name ──► vram.EXAMPLES ┤        │                   │                   │
 --params --layers ... (manual) ──┘        │                   ▼                   │
                                           │      estimate_row() / compare_rows()  │
                                           │         │  calls llmlab.vram:         │
                                           │         │  estimate(), max_context()  │
                                           ▼         ▼                             │
                                       describe()  to_markdown() / to_csv() ──► stdout / --out
                       └───────────────────────────────────────────────────────────┘
```

| Function | Pure? | Role |
|---|---|---|
| `kv_name`, `weight_name` | yes | validate and normalise names (`f16`→`fp16`, `fp8_e4m3`→`fp8`, …) |
| `load_hf_config` | network | fetch only `config.json`; turn gated/missing/offline into a `ConfigError` with a fix |
| `spec_from_args` | yes (except `--hf`) | exactly one model source → `vram.ModelSpec` |
| `estimate_row` | yes | one configuration → weights / KV / additional / total / fits / headroom / max context |
| `compare_rows` | yes | the cross product weights × KV dtypes × contexts |
| `to_markdown`, `to_csv` | yes | formatting |

## Step-by-step build

1. **Parser with shared options.** Both sub-commands accept the same model-source and runtime options, so they
   live in a parent parser (`argparse.ArgumentParser(add_help=False)`) passed via `parents=[common]`.
2. **Model sources.** `--hf` → `hf_hub_download(repo, "config.json")` → `vram.from_hf_config()`. It handles GQA,
   explicit `head_dim`, `text_config` nesting, sliding-window/hybrid layers and MLA (Lesson 6.1). For gated repos
   (Llama, Gemma) catch `huggingface_hub.errors.GatedRepoError` and tell the user exactly what to do: accept the
   license on the Hub, `hf auth login` (or `HF_TOKEN`), or pass `--config`/manual arguments. Never print a stack
   trace for an expected condition.
3. **Sequences.** `sequences = batch × concurrent`. Every sequence owns a KV cache; this is the multiplier in
   `vram.kv_cache_bytes(..., batch=sequences)`.
4. **Additional memory** = `activations + fragmentation + runtime overhead`. `--prefill-chunk` (default 512, the
   llama.cpp micro-batch) bounds activations; `0` means "whole prompt in one pass" (plain Transformers).
   `--overhead` defaults to 0.6 GiB; replace it with the value you calibrated in Lesson 6.3 (on the reference
   Windows laptop the measured PyTorch context alone was ≈0.9 GiB; llama.cpp's was smaller).
5. **Fit, headroom, max context.** `Estimate.fits`, `Estimate.headroom_gib`, and `vram.max_context()` (binary search
   in steps of 256 tokens). The tool also warns when a context exceeds the model's `max_position_embeddings`.
6. **Compare mode.** `compare_rows` + `to_markdown`/`to_csv`; `--only-fits` filters; `--out` writes a file.
7. **Tests.** `tests/test_vram_calculator.py`: aliases, manual spec ≡ built-in example, exact KV for a known case
   (4 × 8192 × 128 KiB = 4 GiB), max context really fits and +512 does not, CSV/Markdown shapes, error exit code.

## How to run

```bash
cd projects/p3-vram-calculator
python vram_calc.py estimate --example "Llama-3.1-8B" --weights q4_k_m --context 16384 --budget 8
python vram_calc.py estimate --hf openai/gpt-oss-20b --weights q4_k_m --context 131072 --budget 16
python vram_calc.py estimate --hf meta-llama/Llama-3.1-8B-Instruct --budget 8        # gated: clear message
python vram_calc.py compare --hf Qwen/Qwen2.5-14B-Instruct --budget 16 --weights q8_0 q4_k_m \
    --kv-dtypes fp16 q8_0 q4_0 --contexts 4096 16384 32768 --format md --out budget.md
python vram_calc.py estimate --example "Llama-3.1-8B" --weights q4_k_m --json
# tests (from the course root)
python -m pytest tests/test_vram_calculator.py -q
```

## Expected output (reference machine)

**Gated repository:**

```
error: meta-llama/Llama-3.1-8B-Instruct is gated. Accept its license at https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct with your account, then log in (`hf auth login`) or set HF_TOKEN. Alternatively download config.json yourself and pass --config, or describe the architecture manually (--params --layers ...).
```
(exit code 2)

**Manual architecture, 4 concurrent users:**

```
$ python vram_calc.py estimate --params 8.03e9 --layers 32 --hidden 4096 --heads 32 --kv-heads 8 --vocab 128256 \
    --intermediate 14336 --weights q4_k_m --context 8192 --concurrent 4 --budget 16
manual: 8.03B params, 32 layers, 32 query heads, 8 KV heads x head_dim 128
  weights q4_k_m, KV fp16, context 8192, sequences 4 (batch 1 x concurrent 4)
  weights         4.53 GiB
  KV cache        4.00 GiB   (128.0 KiB/token/sequence averaged over the context)
  additional      1.04 GiB   (activations + fragmentation + 0.6 GiB runtime)
  TOTAL           9.57 GiB   (estimate)
  budget 16.0 GiB -> fits: yes, headroom +6.43 GiB, max affordable context at these settings: 20480 tokens/sequence
```

**Sliding-window MoE (gpt-oss-20b) at 128K:**

```
openai/gpt-oss-20b: 20.91B params, 24 layers, 64 query heads, 8 KV heads x head_dim 64, 12 sliding-window layers (window 128), MoE active 4.2B
  trained max context (max_position_embeddings): 131072
  weights q4_k_m, KV fp16, context 131072, sequences 1 (batch 1 x concurrent 1)
  weights        11.80 GiB
  KV cache        3.00 GiB   (24.0 KiB/token/sequence averaged over the context)
  additional      0.77 GiB   (activations + fragmentation + 0.6 GiB runtime)
  TOTAL          15.58 GiB   (estimate)
  budget 16.0 GiB -> fits: yes, headroom +0.42 GiB, max affordable context at these settings: 148480 tokens/sequence
  note: the model was trained for 131072 tokens; memory is not the only limit on context
```

(gpt-oss ships its MoE weights in MXFP4, ≈4.25 bpw; `q4_k_m` here is a stand-in. Run `--weights iq4_xs` for a
closer 4.25-bit figure.)

**MLA (DeepSeek-V3, native FP8 weights) on 8 × 80 GiB:**

```
deepseek-ai/DeepSeek-V3: 671.00B params, 61 layers, 128 query heads, MLA latent 576/token/layer, MoE active 38.6B
  trained max context (max_position_embeddings): 163840
  weights fp8, KV fp16, context 131072, sequences 1 (batch 1 x concurrent 1)
  weights       626.64 GiB
  KV cache        8.58 GiB   (68.6 KiB/token/sequence averaged over the context)
  additional      1.11 GiB   (activations + fragmentation + 0.6 GiB runtime)
  TOTAL         636.34 GiB   (estimate)
  budget 640.0 GiB -> fits: yes, headroom +3.66 GiB, max affordable context at these settings: 184320 tokens/sequence
```

`--params 671e9` overrides the computed count: `from_hf_config` computes 704.9 B for DeepSeek-V3 because its generic
MoE formula does not model the 3 dense leading layers or MLA's projection shapes (documented as approximate).
Single-GPU numbers; a real 8-GPU deployment adds per-GPU runtime overhead and replicated buffers (Module 14).

**Compare mode (Qwen2.5-14B on 16 GiB):**

```
| weights | kv_dtype | context | sequences | weights_gib | kv_gib | additional_gib | total_gib | fits | headroom_gib | max_context |
|---|---|---|---|---|---|---|---|---|---|---|
| q8_0 | fp16 | 4096 | 1 | 14.62 | 0.75 | 0.70 | 16.07 | NO | -0.07 | 3584 |
| q8_0 | q8_0 | 4096 | 1 | 14.62 | 0.40 | 0.68 | 15.70 | yes | 0.30 | 6912 |
| q8_0 | q4_0 | 16384 | 1 | 14.62 | 0.84 | 0.70 | 16.16 | NO | -0.16 | 13312 |
| q4_k_m | fp16 | 32768 | 1 | 8.34 | 6.00 | 0.96 | 15.30 | yes | 0.70 | 36352 |
| q4_k_m | q8_0 | 32768 | 1 | 8.34 | 3.19 | 0.82 | 12.35 | yes | 3.65 | 68352 |
| q4_k_m | q4_0 | 32768 | 1 | 8.34 | 1.69 | 0.75 | 10.77 | yes | 5.23 | 129280 |
```
(6 of the 18 rows shown.) Reading it: Q8_0 weights fit 16 GiB only with a quantized KV cache and short contexts;
Q4_K_M weights leave room for the model's full 32K context even with an FP16 cache.

## How accurate is it?

On the reference machine (Lesson 6.3) the weight and KV terms matched llama.cpp's and PyTorch's own accounting to
within 1% whenever the bits-per-weight of the file was known (FP16/Q8_0 exactly; K-quant mixes are averages and can
be far off for small models with odd dimensions — Qwen2.5-0.5B's "Q4_K_M" is really 6.16 bpw). The heuristic terms
(activations, runtime) are the uncertain part: see Lesson 6.3 for the measured errors and how to calibrate
`--overhead` for your machine. Treat every output as an estimate with a ±10% band and keep headroom.

## Extension ideas

1. `--gguf path.gguf`: read the real tensor bytes (Lesson 6.2's `weight_breakdown.py`) instead of a bpw guess.
2. `--engine llamacpp|vllm|transformers` presets: llama.cpp's duplicated tied embedding, vLLM's
   `gpu_memory_utilization` pool and 16-token block rounding, Transformers' whole-prompt prefill.
3. `--tp N`: tensor-parallel split with per-GPU overhead (Module 14).
4. A `fit` sub-command that searches the cheapest (weights, KV dtype) pair meeting a context and user target.
5. Read `model.safetensors.index.json` (`metadata.total_size`) to get exact parameter bytes from the Hub.
6. Streamlit front end (P8 style) over the same pure functions.

## Evaluation rubric

| Criterion | Points |
|---|---|
| All three model sources work; gated/missing/offline repos give actionable errors, exit code ≠ 0 | 20 |
| No formula duplicated from `llmlab.vram`; outputs match `vram.estimate` exactly | 15 |
| `sequences = batch × concurrent` handled; max affordable context correct (+256 tokens does not fit) | 15 |
| Compare mode with Markdown and CSV, `--out`, `--only-fits` | 15 |
| Unit tests for the pure functions, < 1 s, no network | 15 |
| README explains which numbers are exact and which are heuristics, with a calibration note | 10 |
| One extension implemented and tested | 10 |

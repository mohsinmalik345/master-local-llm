# Project 2 — Quantization laboratory

> **After:** Module 5. **Builds on:** Modules 4–5. **Effort:** 6–10 hours. **Hardware:** an NVIDIA GPU for the
> Transformers half (bitsandbytes/HQQ/Quanto); the llama.cpp half also runs on CPU (`--ngl 0`) and Apple Metal.

## Goal

Take one real model — `Qwen/Qwen2.5-0.5B-Instruct` — and produce an honest, reproducible answer to *"what does
each quantization format cost me in memory and quality, and what does it buy me in speed, on my machine?"*:

1. load the BF16/FP16 baseline and measure its VRAM;
2. quantize it with **bitsandbytes** (LLM.int8(), NF4, NF4 + double quant, FP4), **HQQ**, **Quanto**, and with
   **llama.cpp** (`llama-quantize` from the F16 GGUF: Q2_K, Q3_K_M, Q4_0, Q4_K_S, Q4_K_M, Q5_K_M, Q6_K, Q8_0, plus
   importance-matrix variants of Q2_K, Q3_K_M, Q4_K_M and IQ4_XS);
3. load every variant and measure VRAM;
4. run identical prompts and compare the outputs;
5. measure quality: perplexity on a fixed text, **KL divergence** and **top-1 token agreement** against the
   baseline's next-token distributions;
6. measure speed: time to first token / prefill tok/s and decode tok/s;
7. write every result to `~/llm-lab/results/quant_lab.jsonl` (Project 8's dashboard reads it) and render one table.

GPTQ/AWQ checkpoints via GPTQModel / llm-compressor are part of the design but are hardware/OS-gated on the
reference machine (section "GPTQ and AWQ" below); lesson 5.3 implements both algorithms from scratch instead.

## Background

Read lessons 5.1–5.7 first. The key ideas this project exercises:

* **Effective bits ≠ nominal bits.** bitsandbytes keeps embeddings in 16-bit; GGUF stores Qwen's tied embedding
  twice and falls back from K-quants for 896-wide rows (lesson 5.5).
* **Perplexity is comparable only within one evaluation setup.** Transformers and llama.cpp tokenise the same text
  identically here, but they score different token positions (sliding window vs chunks), use different kernels
  and accumulation orders, and llama.cpp re-quantizes activations to 8 bits inside its matmuls. Compare each
  quantized model against **its own runtime's baseline** (Δppl, KL, top-1), not raw perplexities across runtimes.
* **KL divergence vs the baseline** measures how far the quantized model's whole next-token distribution moved;
  it is more sensitive than perplexity (which can even improve by luck) and needs fewer tokens.
* **Small models are hit harder** than 7B+ models by the same format (lesson 5.6 gives evidence).

## Architecture

```
 projects/p2-quantization-lab/
 ├── lab_config.py      shared settings: eval text, window/stride, prompts, result name "quant_lab", model revision
 ├── hf_quant_eval.py   Transformers: load variant ─► VRAM ─► ppl + KL + top-1 vs BF16 ─► time_generate ─► greedy outputs
 ├── gguf_quant_eval.py llama.cpp: llama-quantize / llama-imatrix ─► llama-perplexity (+KL vs F16 logits)
 │                                ─► llama-bench ─► llama-completion ─► parse VRAM buffers
 └── report.py          quant_lab.jsonl ─► latest record per (runtime, variant) ─► Markdown table

 modules/05-quantization/code/quantlib.py   perplexity(), compare_to_baseline(), windows(), eval_ids()  (shared)
 llmlab.measure                             cuda_memory(), time_generate(), save_result(), load_results()
```

Data flow for one Transformers variant:

```
BF16 baseline (kept on GPU) ──────────────┐
                                           ├─► same 512-token windows ─► log-softmax ─► KL(base‖q), top-1, NLL
variant (bnb / HQQ / Quanto) ─► VRAM delta ┘
        └─► time_generate(512-token prompt, 128 new tokens, greedy) ─► TTFT, prefill tok/s, decode tok/s
        └─► 3 chat prompts × 48 greedy tokens ─► text + "tokens identical to baseline before first divergence"
```

## Step-by-step build

1. **Fix the evaluation contract** (`lab_config.py`): WikiText-2 raw test, first 8,192 tokens; Transformers window
   512 / stride 256 (score the last 256 tokens of each window, so every scored token has 256–511 tokens of
   context); llama.cpp `-c 512 --chunks 16` (same 8,192 tokens; it scores the second half of each chunk). Fix the
   model revision. Write the prompts in ChatML so both runtimes get byte-identical input.
2. **Baseline first.** Load BF16, record weights VRAM (`llmlab.measure.cuda_memory`), keep it resident so every
   variant is compared on the same windows (`quantlib.compare_to_baseline`).
3. **Variants** (`hf_quant_eval.load`): `BitsAndBytesConfig(load_in_8bit=True)`,
   `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4"|"fp4", bnb_4bit_use_double_quant=…,
   bnb_4bit_compute_dtype=torch.bfloat16)`, `HqqConfig(nbits=4, group_size=64)`, `QuantoConfig(weights="int8"|"int4")`.
   Missing packages or unsupported platforms are caught and reported as SKIPPED.
4. **Speed:** warm up, then `llmlab.measure.time_generate` with `min_new_tokens=max_new_tokens` so every run
   decodes exactly 128 tokens.
5. **GGUF:** `llama-quantize F16 → type`; `llama-imatrix` on 40 × 512 calibration tokens taken far from the
   evaluation text; `llama-perplexity` on F16 with `--kl-divergence-base` (saves its logits), then each quant with
   `--kl-divergence`; `llama-bench -p 512 -n 128 -r 3`; `llama-completion --temp 0`.
6. **Save** each variant with `save_result("quant_lab", result, config)`: the config records runtime + version,
   variant, model + revision, evaluation setup, batch 1, KV dtype and generation parameters; `save_result` adds
   hardware and package versions.
7. **Report:** `report.py`.

## How to run

From the course root (each command is one short locked job):

```bash
P=~/llm-lab/venv/Scripts/python      # Linux/macOS: your venv's python
$P tools/gpu_lock_run.py $P projects/p2-quantization-lab/gguf_quant_eval.py --steps quantize          # CPU, ~2 min
$P tools/gpu_lock_run.py $P projects/p2-quantization-lab/gguf_quant_eval.py --steps eval --types F16 Q8_0 Q6_K Q5_K_M Q4_K_M Q4_K_S
$P tools/gpu_lock_run.py $P projects/p2-quantization-lab/gguf_quant_eval.py --steps eval --types Q4_0 Q3_K_M Q2_K Q4_K_M-imat IQ4_XS-imat Q3_K_M-imat Q2_K-imat
$P tools/gpu_lock_run.py $P projects/p2-quantization-lab/hf_quant_eval.py --variants bf16 fp16 bnb-int8
$P tools/gpu_lock_run.py $P projects/p2-quantization-lab/hf_quant_eval.py --variants bnb-nf4 bnb-nf4-dq bnb-fp4
$P tools/gpu_lock_run.py $P projects/p2-quantization-lab/hf_quant_eval.py --variants hqq-4bit quanto-int8 quanto-int4
$P projects/p2-quantization-lab/report.py
```

Prerequisites: `~/llm-lab/models/gguf/qwen2.5-0.5b-instruct-fp16.gguf` (from `Qwen/Qwen2.5-0.5B-Instruct-GGUF`),
llama.cpp binaries in `~/llm-lab/llama.cpp` (or `LLAMA_CPP_DIR`), and `pip install bitsandbytes hqq
optimum-quanto` (hqq 0.2.8.post1 and optimum-quanto 0.2.7 were added to the course venv for this project; both
install in seconds). On CPU-only or Apple machines run only the GGUF half with `--ngl 0` (CPU) or the default
(Metal).

## Expected output (reference machine)

RTX 1000 Ada Laptop 6 GiB, Windows 11, torch 2.8.0+cu128, transformers 5.25.1, bitsandbytes 0.50.2, llama.cpp
b12952 (CUDA 12.4 build).

**Quantize step (run):** see lesson 5.5 section 5 — 12 GGUF variants created in 3.5–10.5 s each (396–644 MiB).

**Eval steps (`gguf_quant_eval.py --steps eval`, `hf_quant_eval.py`, `report.py`): not yet run on the reference
machine** — the run was interrupted, so no `quant_lab.jsonl` records exist yet. Run the commands above; `report.py`
prints the table. Reference numbers from Module 5 that the lab should reproduce in direction:
simulated INT8 per-channel ≈ +0.2 % ppl; 4-bit RTN g128 +21 %, GPTQ g128 +13 % (lesson 5.3); NF4 layer error ≈ INT4
asym g64, FP4 ≈ 35–40 % worse (lesson 5.4); bitsandbytes NF4 GEMV no faster than FP16 at batch 1 (lesson 5.2).
Quanto int4 is expected to be SKIPPED on Windows without a C++ compiler (lesson 5.4).

## GPTQ and AWQ (🔒 on this machine)

* `pip install gptqmodel` (7.14.0) fails on Windows without Visual Studio Build Tools (its `pypcre` dependency
  must be compiled). 🔒 **Requires:** Linux/WSL2 + CUDA, or Windows + VS 2022 Build Tools.
* `pip install llmcompressor` (0.15.0) would replace torch 2.8.0 → 2.14.1 and transformers 5.25.1 → 5.21.0 in the
  course venv. 🔒 **Requires:** a separate venv (Linux recommended; its target runtime is vLLM).

Commands (from each project's README, December 2026, unverified here) are in lesson 5.3, section 5.3. To add the
results to this lab: quantize to `./qwen-gptq-4bit` / `./qwen-awq-w4a16`, then add a variant to
`hf_quant_eval.load` that calls `AutoModelForCausalLM.from_pretrained(path, device_map="cuda")` (Transformers
reads the `quantization_config` from the checkpoint) and rerun with `--variants`. The from-scratch GPTQ/AWQ
whole-model results (lesson 5.3, part B) are the stand-in: int4 g128 RTN +20.7 % ppl, AWQ +15.5 %, GPTQ +13.0 %.

## Extension ideas

1. Add **KV-cache quantization** (llama.cpp `-ctk q8_0 -ctv q8_0`, Module 7) and measure KL at 4K context.
2. Add a **task metric** (e.g. 200 GSM8K or ARC questions with `lm-eval`, Module 12) — does KL rank the variants
   the same way as accuracy?
3. Try **custom GGUF mixes**: `--token-embedding-type q8_0 --output-tensor-type q8_0` on Q3_K_M; or `--pure`.
4. Repeat with **Qwen2.5-1.5B** (fits the rules: ≤ 1.5B) and compare the degradation curve with 0.5B.
5. Sweep **context length** for speed: llama-bench `-p 512,2048,8192 -n 128` per type.
6. Plot Pareto fronts (file size vs KL) — the input for Project 8's dashboard.

## Evaluation rubric

| Criterion | Excellent (3) | Adequate (2) | Insufficient (1) |
|---|---|---|---|
| Reproducibility | fixed text, revision, settings in every record; one command per step | most settings recorded | numbers without settings |
| Memory | measured VRAM *and* explained the gap to nominal bits (embeddings, fallbacks, duplicates) | measured only | quoted nominal bits |
| Quality | Δppl + KL + top-1 vs own-runtime baseline; explains why cross-runtime ppl isn't comparable | perplexity only | eyeballed outputs |
| Speed | TTFT/prefill and decode separately, warm-up, repetitions | one tok/s number | no speed data |
| Analysis | recommends a format per use case with evidence; flags small-model effect | some conclusions | none |
| Engineering | missing packages handled, results appended to `quant_lab.jsonl`, report renders | runs with manual fixes | does not run |

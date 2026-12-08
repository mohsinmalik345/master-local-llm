# Module 5 — Quantization

**Objectives:** understand quantization from first principles (scales, zero points, granularity, error), PTQ vs
QAT, calibration, where dequantization happens, GPTQ/AWQ, bitsandbytes/HQQ/Quanto, GGUF byte layouts and mixes,
EXL2/EXL3 and FP8 — and choose a format with evidence. Everything is implemented from scratch on real
Qwen2.5-0.5B weights.

**Prerequisites:** Modules 3–4. **Effort:** 16–22 h. **Track notes:** CUDA for bitsandbytes parts; rest runs on
CPU/Apple too (see each lesson).

## Lessons

1. [Quantization from first principles](01-quantization-first-principles.md)
2. [PTQ, QAT, calibration & dequantization](02-ptq-qat-calibration-dequantization.md)
3. [GPTQ & AWQ](03-gptq-awq.md)
4. [bitsandbytes, HQQ, Quanto](04-bitsandbytes-hqq-quanto.md)
5. [GGUF & llama.cpp quant types](05-gguf-llamacpp-quant-types.md)
6. [EXL2/EXL3, FP8 & choosing a format](06-exl2-exl3-fp8-choosing.md)
7. [Lab: quantize, measure, compare](07-lab-quantize-measure-compare.md) → [Project 2](../../projects/p2-quantization-lab/)

## Code (`code/`)

| File | Lesson | Ran on reference machine |
|---|---|---|
| `quantlib.py` | all (shared primitives; tested by `tests/test_quantization.py`, 11 tests) | yes |
| `quant_error_sweep.py --ppl` | 5.1 | yes |
| `activation_quant.py` (`--kernels-only`) | 5.2 | yes |
| `gptq_awq_demo.py --full-model` | 5.3 | yes |
| `bnb_hqq_quanto.py` | 5.4 | yes (Quanto skipped: C++ extension build fails without a compiler) |
| `gguf_inspect.py` | 5.5 | yes (official files); quant_lab files not yet run |
| `fp8_and_formats.py` | 5.6 | yes |

Run any script from the course root through the lock:
`python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/05-quantization/code/<script>.py`.
Extra packages added to the venv: `hqq==0.2.8.post1`, `optimum-quanto==0.2.7` (+ `ninja`). GPTQModel and
llm-compressor are not installed (lesson 5.3 explains why).

## Checkpoint

Without notes: derive scale/zero point and quantize a vector; compute effective bits of Q4_K, NF4+DQ and GPTQ g128;
explain the OBS update; explain why Q4_K_M of Qwen2.5-0.5B is mostly Q5_0; pick a format for a 6 GiB GPU and justify
it with KL/perplexity numbers.

## References

See each lesson; key papers: GPTQ (2210.17323), AWQ (2306.00978), LLM.int8() (2208.07339), QLoRA (2305.14314),
SmoothQuant (2211.10438), QTIP (2406.11235), FP8 formats (2209.05433).

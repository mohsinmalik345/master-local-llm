# Module 4 — Numerical precision

Quantization (Module 5), VRAM planning (Module 6) and every "is this model still accurate?" question rest on one
skill: knowing exactly what a number format can and cannot represent, and how errors behave when billions of such
numbers are multiplied and summed. This module takes you from bits to a measured answer to "does BF16 change what
the model says?".

## Learning objectives

1. Decode IEEE 754 numbers (sign, exponent, mantissa, subnormals, inf, NaN) by hand; derive range, machine epsilon
   and ULP for FP32, FP16, BF16, TF32.
2. Explain FP8 (OCP E4M3/E5M2), microscaling formats (MXFP4, NVFP4), and integer formats (INT8/4/3/2) with scales,
   their granularity (per-tensor/channel/group) and effective bits per weight.
3. Measure quantization error on real LLM weights and explain why INT8 is near-lossless while INT4 needs small
   groups and outlier handling.
4. Explain swamping, FP32 accumulation, stochastic rounding, overflow/underflow in LLMs (RMSNorm, softmax, massive
   activations).
5. Distinguish numerical precision from model accuracy and measure logit/next-token agreement across dtypes.

## Lessons

| # | Lesson | Key measured result |
|---|---|---|
| 4.1 | [Binary & IEEE 754 floats](01-binary-and-ieee754.md) | Bit patterns of the same values in FP32/FP16/BF16/FP8; emulator matches PyTorch bit-for-bit |
| 4.2 | [Low-precision formats (FP8, INT8, INT4, INT3, INT2)](02-low-precision-formats.md) | Real Qwen2.5-0.5B weights: INT8 per-channel ~1% error (39 dB), INT4 g128 ~13% (18 dB), NVFP4 9.4%, MXFP4 11.7% |
| 4.3 | [Error, accumulation & precision vs accuracy](03-error-accumulation-precision-vs-accuracy.md) | 100k-value sum: FP16 accumulator stalls at 64 (true 999); BF16 vs FP32 on the lab model: 99.2% top-1 agreement, KL 6.0e-4; FP16: 100%, KL 1.6e-5 |

## Prerequisites

M03 (GPU data types and tensor cores; decode is bandwidth-bound).

## Track notes

| Track | What runs |
|---|---|
| Any OS, CPU only | `dtype_tour.py`, `accumulation_demo.py`, `quant_error.py` (reads 3 tensors from the safetensors file), the tests |
| NVIDIA GPU | `precision_agreement.py` on CUDA (the reference run) |
| Apple Silicon | `precision_agreement.py` auto-selects MPS |
| CPU only | `precision_agreement.py --device cpu` works (slow, a few minutes) |
| FP4 hardware | 🔒 Requires Blackwell for native FP4 math; MXFP4/NVFP4 are emulated here bit-exactly in software |

## How to run the code

From the course root:

```bash
python -m pytest tests/test_numerics.py -q                                                  # 13 tests, ~3 s
cd modules/04-numerical-precision/code
python dtype_tour.py                                                                        # 4.1, 4.2 (CPU)
python accumulation_demo.py                                                                 # 4.3 (CPU)
cd ../../..
python tools/gpu_lock_run.py python modules/04-numerical-precision/code/quant_error.py          # 4.2
python tools/gpu_lock_run.py python modules/04-numerical-precision/code/precision_agreement.py  # 4.3 (loads the model)
```

`code/numerics.py` is a small, readable emulator of any ExMy float format (round-to-nearest-even, subnormals,
OCP E4M3 NaN convention, saturation), integer quantizers, stochastic rounding, and MX/NVFP4 block quantization.
The other scripts import it; `tests/test_numerics.py` checks it against `torch.finfo` and PyTorch's own FP16, BF16,
FP8 E4M3 and E5M2 casts on 2,000+ random values. No extra packages are required.

Results of `quant_error.py` and `precision_agreement.py` are logged to `~/llm-lab/results/m04_*.jsonl`.

## Checkpoint

Without notes:

1. Write the bit pattern of −6.5 in FP16 and BF16, and derive FP16's max, min normal and epsilon.
2. Explain why FP8 E4M3's max is 448, why it must be used with a scale, and what MXFP4 and NVFP4 add.
3. For a weight row with one 20σ outlier, explain what happens to typical weights under per-row INT4 vs group-32
   INT4, with numbers.
4. Show why an FP16 accumulator cannot sum 100,000 values of ~0.01, and where it stalls.
5. Design a fair comparison of two inference dtypes (teacher-forced KL, top-1 agreement, divergence point).

## References

* IEEE 754-2019: https://standards.ieee.org/ieee/754/6210/
* D. Goldberg, *What Every Computer Scientist Should Know About Floating-Point Arithmetic*, 1991: https://doi.org/10.1145/103162.103163
* P. Micikevicius et al., *FP8 Formats for Deep Learning*, 2022: https://arxiv.org/abs/2209.05433
* OCP, *Microscaling Formats (MX) Specification v1.0*: https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
* NVIDIA, *Introducing NVFP4*: https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
* T. Dettmers et al., *LLM.int8()*, 2022: https://arxiv.org/abs/2208.07339
* M. Sun et al., *Massive Activations in Large Language Models*, 2024: https://arxiv.org/abs/2402.17762

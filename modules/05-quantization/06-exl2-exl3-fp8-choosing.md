# Lesson 5.6 — EXL2/EXL3, FP8 & choosing a format

> **Track notes:** FP8 simulation code runs anywhere PyTorch has `float8_e4m3fn` (CUDA, CPU). Native FP8 tensor-core
> math needs Ada (sm_89) / Hopper / Blackwell. ExLlamaV2/V3 are not installed on the reference machine (🔒 below).
> **Prerequisites:** Lessons 5.1–5.5. **Effort:** 2–3 hours.

## 1. Learning objectives

1. Explain EXL2's mixed-bitrate quantization and its measurement pass, and what EXL3 (QTIP-based) changes.
2. Explain FP8 E4M3/E5M2 weights with scales, and measure FP8 vs INT8 on real weights and activations.
3. Compare all common formats by effective bits, memory, accuracy, speed and use case, and pick one for a workload.
4. Explain, with evidence, why small models degrade more under quantization.

## 2. Conceptual explanation

**EXL2** (ExLlamaV2): GPTQ-style error-compensating quantization, but each layer may use a different bit width
(2, 3, 4, 5, 6, 8 bits, mixable within a layer). A **measurement pass** quantizes every matrix at several settings
and records the error on calibration data; an optimiser then picks the combination that meets a target *average*
bitrate (any value between ~2 and 8 bpw, e.g. 4.65) while minimising the worst error. **EXL3** (ExLlamaV3) replaces
the scalar grid with a streamlined variant of **QTIP** trellis (vector) quantization from Cornell RelaxML, giving
better quality at 2–4 bpw. Status as of December 2026 (verified on GitHub): the ExLlamaV2 README says the project is
"archived for now" and development continues in ExLlamaV3; ExLlamaV3 is active, supports Windows with Triton and
needs VS Build Tools for PyPI installs. Both are GPU-only, single-user-latency-oriented runtimes (TabbyAPI serves them).

**FP8** stores each weight as an 8-bit float: **E4M3** (4 exponent, 3 mantissa bits, max 448, used for weights and
activations) or **E5M2** (max 57,344, more range, less precision; mostly gradients). A scale (per tensor, per channel,
or per 128×128 block, "FP8_BLOCK") maps the tensor's range onto ±448. Being a float, FP8 has *relative* precision
(~6 % step) everywhere, so outliers hurt far less than with INT8's uniform grid. On Ada/Hopper/Blackwell, W8A8-FP8
runs matmuls on FP8 tensor cores (2× BF16 throughput: we measured ~33–38 TFLOP/s FP8 vs ~16–18 BF16 in Module 3).
vLLM, SGLang and TensorRT-LLM serve FP8 checkpoints (llm-compressor produces them, `compressed-tensors` format);
Transformers loads them via `FbgemmFp8Config`/fine-grained FP8 support.

## 3. Internal mechanics

```
EXL2:  measure ─► per-layer error table (bits × error) ─► knapsack-style pick for target bpw ─► GPTQ quantize each
       layer at its chosen bit mix ─► .safetensors with q_weight, q_scale, q_perm, q_groups per layer
EXL3:  incoherence processing (Hadamard rotation) ─► trellis-coded quantization of weight sequences (QTIP)
       ─► decoded by a small state machine inside the matmul kernel
FP8:   W_fp8 = cast_e4m3(W / s),  s = absmax / 448 ;  y = (s_x·s_w) · (x_fp8 @ W_fp8ᵀ)  on FP8 tensor cores
```

## 4. Mathematics

E4M3 represents ±(1 + m/8)·2^(e−7), so the gap between neighbours is 1/8 of the leading power of two: relative
rounding error ≤ 1/16 = 6.25 %, roughly constant across 2^−6…448. INT8 with absmax scale has *absolute* error
≤ s/2 = absmax/254: excellent for values near absmax, terrible (relative) for small values. Worked example: a tensor
with absmax 40 and a typical value 0.3. INT8: s = 0.315, so 0.3 → 1·0.315 (5 % error) but 0.1 → 0 (100 %). FP8: s =
40/448 = 0.0893; 0.1/0.0893 = 1.12 → nearest E4M3 value 1.125 → 0.1004 (0.4 % error). That is why FP8 per-tensor
static activations work where INT8 per-tensor collapses (section 5).

Effective bits: FP8 with per-channel fp32 scales: 8 + 32/K ≈ 8.0; EXL2 at 4.65 bpw includes its scales.

## 5. Practical implementation

[`code/fp8_and_formats.py`](code/fp8_and_formats.py):
`python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/05-quantization/code/fp8_and_formats.py`

**Output on the reference machine:**

```
== A. FP8 formats (torch.finfo) ==
E4M3 (float8_e4m3fn)   max=     448  min normal=0.0156  eps(1.0 spacing)=0.125  bits=8
E5M2 (float8_e5m2)     max=   57344  min normal=6.1e-05  eps(1.0 spacing)=0.25  bits=8

== B. Weight rel. error, all linear layers (8 bits each) ==
format        per-tensor  per-channel  block 128
INT8 sym          0.0528       0.0102     0.0074
FP8 E4M3          0.0266       0.0264     0.0255
FP8 E5M2          0.0527       0.0525     0.0509

== C. Perplexity, WikiText-2 first 4096 tokens ==
BF16                                     ppl=  16.347 (+0.0%)
FP8 E4M3 weights per-channel (W8A16)     ppl=  16.482 (+0.8%)
FP8 E4M3 weights per-tensor (W8A16)      ppl=  16.436 (+0.5%)
FP8 W8A8 dynamic per-token act.          ppl=  16.637 (+1.8%)
FP8 W8A8 static per-tensor act.          ppl=  16.711 (+2.2%)
INT8 W8A8 static per-tensor act.         ppl=  89.589 (+448.1%)
```

Reading it: for *weights*, INT8 per-channel beats FP8 (1.0 % vs 2.6 % error) because weights are bounded and
uniform grids are efficient there; FP8's error barely depends on granularity. For *activations*, FP8 per-tensor
static costs +2.2 % while INT8 per-tensor static costs +448 % — FP8's relative precision absorbs the outlier channels.
That is why FP8 W8A8 became the default "near-lossless and fast" server format on Hopper/Ada.

🔒 **EXL2/EXL3 — Requires:** ExLlamaV3 (Triton; on Windows VS Build Tools) and a CUDA GPU; not installed here.
Commands per the exllamav3 README (unverified here): `pip install exllamav3`, then its `convert.py -i <hf_model_dir>
-o <out_dir> -w <work_dir> -b 4.0`. Alternative on this machine: GGUF IQ4_XS/Q4_K_M (lesson 5.5).

## 6. Performance implications — the comparison table

Memory for an 8B model from `llmlab.vram.weight_bytes` (Llama-3.1-8B, weights only; our part D output). Accuracy is
typical for 7B–8B models (llama-quantize's Llama-3-8B Δppl where given), *not* for 0.5B.

| Format | Effective bits | 8B weights | Accuracy impact (7–8B) | Speed (single user) | Best use case |
|---|---|---|---|---|---|
| FP32 | 32 | 29.9 GiB | reference | slowest | training master weights only |
| FP16 / BF16 | 16 | 15.0 GiB | reference | baseline | fine-tuning, max-accuracy serving on big GPUs |
| FP8 E4M3 (W8A8) | ~8 (16-bit emb.) | 8.5 GiB | ≈ lossless (+0.5–2 % ppl measured on 0.5B) | ~2× decode, ~2× prefill on Ada/Hopper | vLLM/SGLang serving on FP8 GPUs |
| INT8 (LLM.int8 / W8A16) | ~8 | 8.5 GiB | ≈ lossless | decode ≤2×, kernel-dependent | memory saving in Transformers |
| GGUF Q8_0 | 8.5 | 7.95 GiB | +0.003 ppl | ~1.9× BF16 decode | reference-quality local |
| GGUF Q6_K | 6.56 | 6.1 GiB | +0.022 | ~2.4× | best-accuracy local when it fits |
| GGUF Q5_K_M | ~5.7 | 5.3 GiB | +0.057 | ~2.8× | quality/size sweet spot |
| GGUF Q4_K_M / IQ4_XS | ~4.85 / 4.25 | 4.5 / 4.0 GiB | +0.18 | ~3.3× | default for 8 GB GPUs, CPU/GPU hybrid |
| INT4 GPTQ/AWQ g128 | 4.16 (16-bit emb.) | 5.3 GiB | small (+1–3 % ppl) | ~3× with Marlin/ExLlama kernels | vLLM single/multi-user on small GPUs |
| NF4 (bnb) | 4.13 (16-bit emb.) | 5.3 GiB | small | ≈ FP16 (memory format) | QLoRA fine-tuning |
| EXL2/EXL3 ~4–5 bpw | chosen | ~4.5–5 GiB | at/above GPTQ for same bpw | fastest single-GPU decode | single-user NVIDIA, exact VRAM fit |
| GGUF Q3_K_M / Q2_K | 3.9 / 3.0 | 3.7 / 2.8 GiB | +0.66 / +3.5 | ~4× | only when nothing larger fits; prefer a smaller model at Q4 |

Nominal ≠ total memory: 16-bit embeddings/LM head (1.05 B params = 2 GiB for Llama-3.1-8B), scales, mixed tensor
types, and (lesson 5.5) duplicated tied embeddings and K-quant fallbacks all add up.

**Recommendations.** *Best accuracy:* BF16, else Q8_0/FP8. *Low VRAM:* Q4_K_M / IQ4_XS (imatrix); go below 4 bpw
only with imatrix/EXL3 and prefer a smaller model at Q4–Q5 instead. *Max speed:* EXL2/EXL3 or AWQ/GPTQ-Marlin
(single user), FP8 W8A8 on vLLM (many users). *Reasonable accuracy on a small GPU (6–8 GB):* 7–8B at Q4_K_M with
q8_0 KV cache, or 3–4B at Q6_K. *Long context:* spend VRAM on KV cache — Q4_K_M weights + quantized KV (Module 7)
beats Q6_K weights with a truncated context. *CPU/GPU hybrid:* GGUF with `-ngl`, K-quants (fast CPU kernels).

**Small models degrade more.** Evidence: Qwen's own benchmark (Qwen2 series docs): Qwen2-0.5B-Instruct loses 4.7
points average (34.4 → 29.7) at GPTQ-Int4 and even 1.8 at GPTQ-Int8, while Qwen2-72B-Instruct goes 81.3 → 81.2 at
GPTQ-Int4. Our 0.5B measurements: 4-bit RTN g128 +21 % ppl, GPTQ +13 %, vs llama.cpp's Llama-3-8B Q4_K_M +0.18 ppl
(~2–3 %). Reasons: fewer parameters means less redundancy (each weight carries more information); small models are
trained on many tokens per parameter, so weights are "denser" — Kumar et al./Ouyang et al. ("Low-bit quantization
favors undertrained LLMs") show degradation grows with training tokens per parameter; and in small models the
embedding/LM head is a larger share of all parameters.

## 7. Experiments

1. Rerun part C with FP8 per-128-block weights (`fake_fp8(w, "group", 128)`). 2. Static FP8 activations calibrated
on 512 vs 32k tokens. 3. With `llmlab.vram.estimate`, find the largest model+format+context that fits 6 GiB for
8k context. 4. If you have Linux + ExLlamaV3, convert Qwen2.5-0.5B at 4.0 and 6.0 bpw and add it to Project 2.

## 8. Common mistakes

FP8 on GPUs without FP8 tensor cores (Ampere) gives memory savings only (weight-only fallback). Treating EXL2 "4.0
bpw" and GGUF "Q4" as equal. Quoting accuracy from 70B evaluations for a 1B model. Forgetting embeddings in memory
estimates.

## 9. Best practices

Choose by workload first (single user vs many, GPU vs hybrid), then by the largest format that leaves room for the
KV cache; validate with KL vs a 16-bit reference; keep a Q8_0/BF16 reference around; date tool-status claims.

## 10. Knowledge checks

1. Why does FP8 per-tensor activation quantization survive outliers that break INT8? 2. What does EXL2's
measurement pass decide? 3. An 8B model at NF4 is 5.3 GiB, at Q4_K_M 4.5 GiB — why? 4. Give two reasons small
models lose more from 4-bit quantization.

<details><summary>Answers</summary>

1. FP8 has ~constant relative precision, so small values keep ~6 % accuracy even when the scale is set by a large
outlier; INT8's absolute step (absmax/254) rounds small values to zero. 2. The bit width (mix) of each layer that
meets the average-bpw target with the least error. 3. NF4 keeps embeddings and LM head (≈2 GiB) in 16-bit; GGUF
quantizes them. 4. Less redundancy per parameter (and more training tokens per parameter); embeddings are a larger
share; errors through few layers are less averaged out — see the Qwen2 benchmark numbers above.
</details>

## References

* ExLlamaV2 https://github.com/turboderp-org/exllamav2 · ExLlamaV3 https://github.com/turboderp-org/exllamav3
* Tseng et al., *QTIP: Quantization with Trellises and Incoherence Processing*, 2024. https://arxiv.org/abs/2406.11235
* Micikevicius et al., *FP8 Formats for Deep Learning*, 2022. https://arxiv.org/abs/2209.05433
* Qwen quantization benchmark (Qwen2). https://qwen.readthedocs.io/en/latest/getting_started/quantization_benchmark.html
* Ouyang et al., *Low-Bit Quantization Favors Undertrained LLMs*, 2024. https://arxiv.org/abs/2411.17691
* Dettmers & Zettlemoyer, *The case for 4-bit precision*, 2022. https://arxiv.org/abs/2212.09720
* llm-compressor https://github.com/vllm-project/llm-compressor

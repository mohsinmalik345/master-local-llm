# Lesson 5.7 — Lab: quantize, measure, compare

> **Track notes:** Transformers half needs CUDA (bitsandbytes/HQQ); llama.cpp half runs on CUDA, Metal or CPU
> (`--ngl 0`). The lab code is [Project 2](../../projects/p2-quantization-lab/). **Prerequisites:** 5.1–5.6.
> **Effort:** 3–4 hours. **Status: the quantize step ran on the reference machine; the evaluation steps are not yet
> run on the reference machine** (no `quant_lab.jsonl` results yet).

## 1. Learning objectives

Run a fair, reproducible comparison of BF16/FP16, bitsandbytes int8/NF4/FP4, HQQ, Quanto and llama.cpp GGUF
types (Q2_K…Q8_0, imatrix variants) on Qwen2.5-0.5B-Instruct: VRAM, perplexity, KL/top-1 vs baseline, identical-prompt
outputs, TTFT/decode speed; save JSONL for Project 8.

## 2. Conceptual explanation

A quantization comparison is only meaningful if inputs, scoring and settings are fixed. We fix: model revision,
WikiText-2 test first 8,192 tokens, 512-token windows, ChatML prompts, greedy decoding, batch 1.
**Why perplexities across runtimes aren't comparable:** Transformers (sliding window, stride 256) and
llama-perplexity (16 non-overlapping chunks, scores second half) score different token positions; kernels and
accumulation orders differ; llama.cpp re-quantizes activations to 8 bits inside matmuls; BOS/tokenizer handling can
differ. So compare each variant with **its own runtime's baseline** (Δppl, KL, top-1).

## 3. Internal mechanics

Transformers: load variant → `cuda_memory` delta → `quantlib.compare_to_baseline` (KL(base‖q), top-1, NLL on the
same windows, BF16 baseline resident) → `time_generate` (512-token prompt, 128 tokens) → 3 greedy answers.
llama.cpp: `llama-quantize` → `llama-imatrix` → `llama-perplexity --kl-divergence-base` (F16 logits) then
`--kl-divergence` → `llama-bench -p 512 -n 128 -r 3` → `llama-completion --temp 0`; VRAM from the
"CUDA0 model/KV/compute buffer size" log lines.

## 4. Mathematics

`ppl = exp(−(1/N) Σ log p(x_t | x_<t))`. `KL(P‖Q) = Σ_v P(v)(log P(v) − log Q(v))`, averaged over positions, P =
baseline. Top-1 agreement = fraction of positions where argmax matches. Worked example: base probs [0.6, 0.3, 0.1],
quantized [0.5, 0.35, 0.15]: KL = 0.6 ln(1.2) + 0.3 ln(0.857) + 0.1 ln(0.667) = 0.1094 − 0.0462 − 0.0405 = 0.0227 nats;
top-1 agrees. KL catches the shift even though the argmax (and maybe perplexity) didn't change.

## 5. Practical implementation

Commands: see the [Project 2 README](../../projects/p2-quantization-lab/README.md#how-to-run). Quantize step output
on the reference machine (12 GGUFs, 396–644 MiB, 3.5–10.5 s each) is in lesson 5.5, section 5. Evaluation output:
**not yet run on the reference machine** — run the commands and `report.py` and paste your table here.

## 6. Performance implications (what to expect, from Module 5 measurements)

Memory: bnb variants keep the 272 MB embedding in BF16 (NF4 model ≈ 0.46 GB vs 0.99 GB BF16); GGUF sizes are 396–644
MiB because of fallbacks and the duplicated embedding (5.5). Quality: INT8 ≈ lossless; 4-bit ≈ +13–21 % ppl on this
0.5B model; Q2_K/Q3_K large losses. Speed: bitsandbytes 4-bit is not faster than FP16 at batch 1 (5.2 part D);
llama.cpp decode should scale with file size up to the ~134 GB/s bandwidth bound but a 0.5B model is partly
launch-overhead bound.

## 7. Experiments

Add imatrix vs no-imatrix pairs to a plot of KL vs MiB; repeat with Qwen2.5-1.5B; add `-ctk q8_0 -ctv q8_0`; add a
task metric (Module 12).

## 8. Common mistakes

Comparing raw ppl across runtimes; evaluating on calibration text; no warm-up; letting EOS shorten decode runs (we
force `min_new_tokens`); measuring VRAM with other GPU jobs running (use the lock).

## 9. Best practices

One JSONL record per variant with full config + hardware (`save_result`); fixed revision; report Δppl, KL, top-1,
TTFT and decode tok/s together; keep the F16 logits file for KL.

## 10. Knowledge checks

1. Why keep the BF16 baseline resident while evaluating variants? 2. Why might a quant have *lower* ppl than
baseline yet nonzero KL? 3. Name three reasons llama.cpp and Transformers ppl differ.

<details><summary>Answers</summary>

1. So KL/top-1 compare identical windows without storing 151,936-way logits for every token. 2. Perplexity only
looks at the probability of the actual next token, which can rise by chance; KL measures the whole distribution's
shift. 3. Different scored positions/windowing, different kernels and activation re-quantization, possible
tokenization/BOS differences.
</details>

## References

* llama.cpp `tools/perplexity/README.md` (KL divergence mode). https://github.com/ggml-org/llama.cpp
* Dutta et al., *Accuracy is Not All You Need*, 2024 (flips; use KL). https://arxiv.org/abs/2407.09141
* Hugging Face, *Perplexity of fixed-length models*. https://huggingface.co/docs/transformers/perplexity

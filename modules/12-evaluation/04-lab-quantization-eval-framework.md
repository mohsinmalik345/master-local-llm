# Lesson 12.4 — Lab: quantization evaluation framework

> **Track notes:** HF configurations need an NVIDIA GPU (bitsandbytes int8/NF4 are CUDA-only). GGUF configurations
> run on any llama.cpp build (CPU: change `-ngl 99` to `-ngl 0` in `eval_framework.py`). **Prerequisites:** 12.1–12.3,
> M05, M09. **Effort:** 3 h.

## 1. Learning objectives

1. Compare precisions/quantizations (bf16, fp16, int8, NF4, GGUF k-quants, quantized KV caches) with **identical
   prompts, data and decoding**.
2. Track quality (accuracy + CI, perplexity, KL, flips) *and* cost (VRAM, load time, TTFT, tok/s, generation time)
   for every configuration, with its full config logged.
3. Decide whether a difference is real (McNemar vs the baseline) and explain why accuracy alone hides degradation.

## 2. Conceptual explanation

Quantization changes every logit slightly. Aggregate accuracy can stay flat while individual answers change in
both directions — Dutta et al. (2024, *Accuracy is Not All You Need*) call these **flips** (correct→incorrect or
incorrect→correct relative to the baseline) and recommend reporting flips and **KL divergence** alongside accuracy.
The framework therefore stores per-item answers and computes flips, the share of changed answers and an exact
McNemar test against `hf:bf16`.

## 3. Internal mechanics

One configuration per process (`--config`), so load time and memory are clean:

```
hf:<bf16|fp16|int8|nf4>     Transformers (+bitsandbytes)     gguf:<type>[:kv=<type>]   llama-server -ngl 99 -fa on
  quality : 200 MMLU test items (seed 1234), chat prompt "Reply with only the letter", greedy, 3 tokens
  ppl     : WikiText-2, ctx 512, score 2nd half of 40 chunks (HF reproduces llama-perplexity's convention)
  kl      : HF vs HF bf16 (10 chunks, in-process); GGUF vs GGUF fp16 (llama-perplexity --kl-divergence)
  speed   : ~400-token prompt + 128 forced tokens, median of 3 (HF: llmlab.measure.time_generate; GGUF: streamed)
  memory  : nvidia-smi used minus idle baseline (+ PyTorch peak for HF)
  -> save_result("eval_framework", ...) + eval_framework_items/<config>.json ; --report prints the table
```

## 4. Mathematics

`KL(P_base ‖ P_q) = Σ_v p_base(v)·(ln p_base(v) − ln p_q(v))`, averaged over scored positions; top-1 agreement is
the share of positions where both argmaxes match. Flip rate = discordant items / n; McNemar uses exactly those
discordant items (12.3). Example from the table: NF4 flips 49 of 200 items (24.5 %) with p = 0.01.

## 5. Practical implementation

```bash
python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/12-evaluation/code/eval_framework.py --config hf:bf16
#   ... hf:fp16 hf:int8 hf:nf4 gguf:fp16 gguf:q8_0 gguf:q6_k gguf:q5_k_m gguf:q4_k_m gguf:q4_0 gguf:q3_k_m gguf:q2_k
#       gguf:q4_k_m:kv=q8_0 gguf:q4_k_m:kv=q4_0
python modules/12-evaluation/code/eval_framework.py --prepare-gguf q6_k q5_k_m q4_0 q3_k_m q2_k   # llama-quantize from fp16, no imatrix
python modules/12-evaluation/code/eval_framework.py --report
```

Output on the reference machine (`--report`, the configurations that completed):

```
config                     MMLU acc [95% CI]  flips changed McNemar p     PPL       KL   top1   VRAM load s TTFT ms  tok/s  gen s
hf:bf16                      45.5% [39%,52%]      -       -         -  13.778        -      -   2.76    6.6      93     15   8.38
hf:fp16                      46.5% [40%,53%]   1.0%    2.5%      0.50  13.747   0.0009  0.976   2.76    5.9     113     15   8.49
hf:nf4                       36.0% [30%,43%]  24.5%   38.5%      0.01  15.106   0.1289  0.794   2.26    5.7     127     14   8.98
hf:int8                      42.0% [35%,49%]   4.5%    9.0%      0.04  13.785   0.0086  0.945   2.60    5.5     286      5  25.05
gguf:q8_0                    42.5% [36%,49%]  10.0%   22.0%      0.26  14.208        -      -   0.66    1.2     274    203   0.90
gguf:q4_k_m                  43.5% [37%,50%]  11.0%   18.5%      0.52  14.631        -      -   0.54    1.2     245    218   0.83
gguf:q4_k_m:kv=q8_0          40.0% [33%,47%]  19.5%   31.0%      0.11  14.848        -      -   0.52    1.3     233    217   0.83
gguf:q4_k_m:kv=q4_0           12.5% [9%,18%]  49.0%   90.5%      0.00 100.770        -      -   0.51    1.2     238    211   0.84
```

**Not yet run on the reference machine:** `gguf:fp16` (the first attempt used the wrong file suffix `f16`; the file is
`...-fp16.gguf`), therefore no GGUF KL column; `gguf:q6_k`, `q5_k_m`, `q4_0`, `q3_k_m`, `q2_k` (files were created).
**Caveat on the GGUF TTFT column:** these runs issued a new `httpx.post()` per request, which costs ~0.2 s of client
overhead on Windows; P5's benchmark measured llama.cpp TTFT ≈ 7 ms for this model. Use a persistent `httpx.Client`
(see `export_gguf.py`) before trusting GGUF TTFT; tok/s comes from the server's own timings and is unaffected.

## 6. Performance implications (from the table)

- **fp16 ≈ bf16** (KL 0.0009, 1 % flips): no quality reason to prefer one; same memory and speed.
- **bnb int8**: tiny KL (0.009) but **3× slower decode** (5 vs 15 tok/s) and only 0.16 GiB less VRAM — LLM.int8()'s
  outlier decomposition costs speed at batch 1.
- **bnb NF4** on a 0.5B model: −9.5 points MMLU (p = 0.01), KL 0.13, PPL +9.6 %. Small models degrade more under 4-bit.
- **GGUF Q4_K_M** keeps MMLU within noise of bf16 (p = 0.52) while using ~0.5 GiB and decoding ~14× faster than
  Transformers on this machine — but it still flips 11 % of answers: accuracy alone would hide that.
- **q4_0 KV cache** collapses this model (PPL 101, 122/200 unparseable answers); q8_0 KV is mild. Qwen2.5-0.5B has only
  2 KV heads of dimension 64, so KV-quantization error is concentrated; always evaluate KV precision per model.
- With 200 items, CIs are ±7 points: only NF4, KV q4_0 and (borderline, p = 0.04) bnb int8 are significantly different from bf16 at the 0.05 level here.

## 7. Experiments

1. Run the missing GGUF configurations and add the KL column (run `gguf:fp16` first).
2. Increase `--mmlu-n` to 1000; which McNemar p-values change category?
3. Add `gguf:q4_k_m:kv=q4_0` with only K or only V quantized (edit the `-ctk/-ctv` pair) to find which one breaks.
4. View all results in the P8 dashboard.

## 8. Common mistakes

- Different prompts/decoding per runtime; comparing PPL across tokenizers or conventions.
- Per-request client setup measured as model latency (seen here).
- Reporting accuracy without flips/KL, or differences without a paired test.

## 9. Best practices

Pin model revision (the framework pins the snapshot hash), fix seeds and greedy decoding, keep per-item outputs,
run each configuration in a fresh process under the GPU lock, and log hardware and versions with `save_result`.

## 10. Knowledge checks

1. Why can Q4_K_M have the same accuracy as bf16 but 11 % flips? 2. Why is int8 slower than bf16 here?
3. What sample size would detect NF4's 9.5-point drop with high power?

<details><summary>Answers</summary>

1. Flips in both directions cancel in the aggregate; per-item answers still changed. 2. LLM.int8() splits each matmul
into int8 and fp16 outlier parts and (de)quantizes activations per call — overhead dominates at batch 1 on a small model.
3. It was already significant at n = 200 (p = 0.01); for a 2-point drop you would need thousands (12.3).
</details>

## References

- Dutta et al., *Accuracy is Not All You Need*, 2024 — https://arxiv.org/abs/2407.09141
- Hendrycks et al., *MMLU*, 2020 — https://arxiv.org/abs/2009.03300
- Dettmers et al., *LLM.int8()*, 2022 — https://arxiv.org/abs/2208.07339
- llama.cpp `tools/perplexity` (KL divergence) — https://github.com/ggml-org/llama.cpp/tree/master/tools/perplexity

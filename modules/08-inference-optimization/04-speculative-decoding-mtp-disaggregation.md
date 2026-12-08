# Lesson 8.4 — Speculative decoding, multi-token prediction, disaggregation

> **Track notes:** The theory table runs anywhere. The Transformers experiment needs ~4 GiB of VRAM (Qwen2.5-1.5B +
> Qwen2.5-0.5B in bf16); on CPU it works but takes minutes (edit `device_map`). The llama.cpp experiment runs on any
> llama.cpp backend (CUDA, Metal, CPU). Multi-token-prediction models (DeepSeek-V3, Qwen3-Next) and disaggregated
> serving are 🔒 Requires: multi-GPU Linux servers — we give the commands from the official docs (marked
> *unverified-here*) and a small-scale analogue. **Prerequisites:** 1.4–1.5 (sampling), 3.4 (decode is
> bandwidth-bound), 8.2. **Effort:** 3 hours.

## 1. Learning objectives

1. Explain why verifying k tokens costs about the same as generating 1 token on a memory-bound GPU, and how
   speculative decoding exploits it.
2. Derive the expected tokens per target pass `(1 − α^(γ+1)) / (1 − α)` and the speed-up formula; compute the best
   draft length for a given acceptance rate and draft cost.
3. Explain the rejection-sampling rule that keeps sampled outputs distributed exactly like the target model.
4. Run assisted generation and prompt-lookup decoding in Transformers and speculative decoding in llama.cpp; measure
   acceptance and speed-up; explain when it *slows things down*.
5. Describe multi-token prediction (MTP) heads (DeepSeek-V3, Qwen3-Next), Medusa and EAGLE, and their status in
   engines as of December 2026.
6. Explain disaggregated prefill/decode: what it improves (latency isolation) and what it does not (throughput).

## 2. Conceptual explanation

### 2.1 The opportunity

At batch 1, a decode step reads every weight once and does ~2 FLOPs per weight. On the reference GPU, Qwen2.5-1.5B
in bf16 is 3.1 GB of weights → ≥ 19 ms per step at ~165 GB/s, while its compute for one token (3.1 GFLOP) would take
0.2 ms at 18 TFLOP/s. The GPU is ~99 % idle on arithmetic. Running the model on **5 tokens at once** costs almost
the same 19 ms: the weights are read once, the extra FLOPs are free. So if we could *guess* the next few tokens, the
target model could check all guesses in one pass.

### 2.2 Speculative decoding (Leviathan et al. 2023; Chen et al. 2023)

```
draft model (small, fast)   proposes  γ tokens:      d1  d2  d3  d4
target model (big)          one pass over prompt + d1..d4 → its own predictions at 5 positions
compare left to right:      d1 ✓  d2 ✓  d3 ✗ → keep d1 d2, replace d3 by the target's token t3
result: 3 tokens from ONE target pass (2 accepted + 1 "bonus" token the target produced anyway)
```

Under greedy decoding the check is "does the target's argmax equal the draft token?". The target always produces at
least one token per pass, so in the worst case (all rejected) you lose only the draft's time.

### 2.3 Where draft tokens come from

| Source | Example | Draft cost | Works when |
|---|---|---|---|
| Separate small model, same tokenizer | Qwen2.5-0.5B for Qwen2.5-1.5B/7B/72B | one small-model step per token | general text; the families must share a vocabulary |
| Prompt lookup / n-gram | Transformers `prompt_lookup_num_tokens`, llama.cpp `--spec-type ngram-*` | ~0 (a string search) | output copies the input: code edits, RAG answers, summaries with quotes |
| Extra heads on the target | Medusa (several LM heads), EAGLE/EAGLE-3 (a light layer on top of target features) | small | needs trained heads per model |
| Built-in MTP modules | DeepSeek-V3/R1, Qwen3-Next, MiMo, GLM-4.5, Gemma 4 assistant checkpoints | small | model was trained with MTP |

### 2.4 Multi-token prediction (MTP)

MTP trains a model to predict not only token t+1 but also t+2 (… t+k) from the same hidden state, through extra small
modules (Gloeckle et al. 2024; DeepSeek-V3 uses one sequential MTP module). During pre-training it is an auxiliary
loss that improves sample efficiency; at inference the MTP module becomes a built-in **draft**: no separate model, no
vocabulary mismatch, and high acceptance because it sees the target's own hidden state. The DeepSeek-V3 technical
report states an acceptance rate of 85–90 % for the second token and ~1.8× tokens per second when the MTP module is
used for speculative decoding.

Status (checked 2026-12-04): vLLM supports `--speculative-config '{"method": "mtp", "num_speculative_tokens": 1}'`
for model families that ship MTP weights (the docs' examples are MiMo-7B and Gemma 4 assistant checkpoints; the vLLM
model zoo includes `qwen3_next_mtp` and DeepSeek MTP implementations). llama.cpp b12952 lists `draft-mtp` among
`--spec-type` values (verified in `llama-server --help` on the reference machine). A September 2026 Red Hat write-up
notes that shipped MTP heads were trained to predict one step from ground-truth inputs, so acceptance drops for the
2nd/3rd recursive draft token — hence the conservative `num_speculative_tokens: 1` default. None of these models fit
the reference laptop (DeepSeek-V3 is 671B parameters; Qwen3-Next-80B-A3B is 80B), so MTP is 🔒 here.

### 2.5 Disaggregated prefill and decode

Prefill is compute-bound and bursty; decode is bandwidth-bound and steady (Module 13). On one GPU they interfere: a
long prefill delays everyone's next token (Lesson 8.2's ITL spikes); chunked prefill softens but does not remove it.
**Disaggregation** (DistServe, Splitwise, Mooncake) runs prefill on one pool of GPUs and decode on another, then
ships the KV cache from prefill to decode workers over NVLink/InfiniBand/RDMA:

```
            ┌──────────────┐  KV cache (blocks)   ┌──────────────┐
request ──► │ prefill pool │ ───────────────────► │ decode pool  │ ──► tokens stream
            │ (TP=8, big   │   NIXL / LMCache /   │ (more GPUs,  │
            │  batches)    │   Mooncake transfer  │  many seqs)  │
            └──────────────┘                      └──────────────┘
```

You can then size and parallelise each phase separately and tune TTFT and ITL independently. The vLLM docs state
plainly: *"Disaggregated prefill DOES NOT improve throughput"* — it is a latency/SLO tool, and the feature is marked
experimental (connectors listed: NixlConnector, LMCacheConnectorV1, MooncakeConnector, OffloadingConnector and
others; checked 2026-12-04). Cost: a KV transfer per request — for Llama-3.1-8B, 128 KiB per token, so a 4,000-token
prompt ships 500 MiB; over 50 GB/s RDMA that is 10 ms, over 10 GbE it would be 0.4 s. On a single laptop GPU
disaggregation makes no sense; the nearest local analogue is chunked prefill (8.2).

## 3. Internal mechanics

### 3.1 One speculative iteration in Transformers (assisted generation)

```
input: committed tokens x[0..n)
1. draft:   run the assistant γ times autoregressively → d1..dγ (and its own KV cache)
2. verify:  target forward on [x_n-1, d1..dγ] (γ+1 positions, using the target KV cache) → logits L0..Lγ
3. accept:  greedy: j = first i where argmax(L_i-1) ≠ d_i; keep d1..d_{j-1}, append argmax(L_{j-1})
            sampling: accept d_i with prob min(1, p_i(d_i)/q_i(d_i)); on reject, sample from norm(max(0, p_i − q_i))
4. roll back both KV caches to the accepted length (crop the cache)
5. optionally adapt γ (num_assistant_tokens_schedule="heuristic": +2 if all accepted, −1 otherwise)
```

`speculative.py` pins `num_assistant_tokens=γ`, `num_assistant_tokens_schedule="constant"` and
`assistant_confidence_threshold=0` (never stop drafting early) on the draft's `generation_config` — the attributes
the installed `candidate_generator.py` reads — so the measured tokens/pass can be compared with the formula.

### 3.2 Prompt lookup decoding

`PromptLookupCandidateGenerator` (Transformers) takes the last `n` generated tokens (n from `max_matching_ngram_size`
down to 1), searches the prompt+output for the same n-gram, and proposes the `prompt_lookup_num_tokens` tokens that
followed it. Zero model cost; acceptance depends entirely on how much the output repeats the input.

### 3.3 Why greedy speculative output can still differ from plain greedy

Mathematically, greedy speculative decoding returns the target's argmax sequence. Numerically, the target scores the
draft tokens in a γ+1-position forward pass, while plain decoding uses 1-position passes. Different shapes pick
different GEMM kernels and summation orders, so bf16 logits differ in the last bits; a near-tie flips and the rest of
the text diverges. Our runs show this (`identical False`). The outputs are equally "greedy"; they are not
bit-identical. Exact equality needs deterministic, shape-invariant kernels (fp32, or "batch-invariant" kernels some
engines now offer).

## 4. Mathematics

### 4.1 Expected tokens per target pass

Assume each draft token is accepted independently with probability `α` (the *acceptance rate*), the draft proposes
`γ` tokens, and the target adds one token after the first rejection (or after all γ accepted). The number of tokens
produced per target pass, `T`, is `j + 1` where `j` = number of leading accepted drafts:

```
P(j = i) = α^i (1 − α)  for i < γ,     P(j = γ) = α^γ
E[T] = Σ_{i=0}^{γ} P(j ≥ i) = 1 + α + α² + … + α^γ = (1 − α^(γ+1)) / (1 − α)
```

### 4.2 Speed-up

Let `c` = time of one draft step / time of one target step. One iteration costs `γ·c + 1` target-step-times (γ draft
steps + 1 verification pass, assumed ≈ one ordinary decode step because decode is memory-bound). Speed-up over plain
decoding:

```
S(α, γ, c) = E[T] / (γ·c + 1)
```

**Worked example 1 (separate draft, llama.cpp-like costs).** Qwen2.5-0.5B Q4_K_M (0.49 GB) drafting for
Qwen2.5-1.5B Q4_K_M (1.12 GB): bandwidth-bound costs give `c ≈ 0.49/1.12 ≈ 0.44`. With α = 0.8, γ = 4:
`E[T] = (1 − 0.8⁵)/(1 − 0.8) = (1 − 0.328)/0.2 = 3.36`; `S = 3.36 / (4 × 0.44 + 1) = 3.36 / 2.76 = 1.22`.

**Worked example 2 (Transformers eager, overhead-bound).** In eager PyTorch at batch 1 the per-step cost is dominated
by kernel launches, roughly proportional to the *number of layers*, not parameters: 24 layers (0.5B) vs 28 (1.5B)
→ `c ≈ 0.85`. Then even α = 0.93, γ = 4 gives `E[T] = 4.38`, `S = 4.38 / 4.4 = 0.99`: no speed-up. Our measurement
below found exactly this.

**Worked example 3 (prompt lookup).** `c ≈ 0`, so `S ≈ E[T]`. With α = 0.66, γ = 4: `E[T] = (1 − 0.66⁵)/0.34 =
(1 − 0.125)/0.34 = 2.57`.

### 4.3 The rejection-sampling rule is exact

For sampling with temperature, let `p` be the target distribution and `q` the draft distribution at a position.
Draft `x ~ q`; accept with probability `min(1, p(x)/q(x))`; on rejection sample from `r(x) = max(0, p(x) − q(x)) / Z`
with `Z = Σ max(0, p − q)`. Then

```
P(output = x) = q(x)·min(1, p(x)/q(x)) + (1 − Σ_y q(y) min(1, p(y)/q(y))) · r(x)
             = min(q(x), p(x)) + Z · max(0, p(x) − q(x)) / Z  = p(x)
```

because `1 − Σ min(q, p) = Σ max(0, p − q) = Z`. The output distribution is exactly the target's, whatever the draft:
a bad draft costs speed, never quality. The per-token acceptance rate is `α = Σ_x min(p(x), q(x)) = 1 − TV(p, q)`
(one minus the total-variation distance).

### 4.4 Choosing γ

`S(γ)` rises while the marginal expected gain `α^γ` exceeds the marginal cost `c·S`. From the table printed by
`speculative.py` (c = 0.4): at α = 0.6 the best is γ = 1 (1.14×) and γ ≥ 3 is *slower* than no speculation; at α = 0.9
the best is γ = 4 (1.58×). Rule of thumb (heuristic): low acceptance → short drafts; MTP heads with 85–90 % acceptance
on the first draft token → γ = 1–2.

## 5. Practical implementation

### 5.1 Theory table

```bash
python modules/08-inference-optimization/code/speculative.py --c 0.4
```

```text
Expected speed-up E[tokens]/(gamma*c+1) with draft cost c=0.4 (rows alpha, cols gamma):
alpha       1      2      3      4      5      8
  0.5    1.07   0.97   0.85   0.75   0.66   0.48
  0.6    1.14   1.09   0.99   0.89   0.79   0.59
  0.7    1.21   1.22   1.15   1.07   0.98   0.76
  0.8    1.29   1.36   1.34   1.29   1.23   1.03
  0.9    1.36   1.51   1.56   1.58   1.56   1.46
```

### 5.2 Transformers: assisted generation and prompt lookup

Two tasks: `rewrite-code` (rename identifiers in a 12-line function — the answer copies the prompt) and `free-text`
(a paragraph on bicycle history — nothing to copy). Target Qwen2.5-1.5B-Instruct, draft Qwen2.5-0.5B-Instruct, both
bf16 on the GPU, γ = 4, 160 new tokens, greedy (the models' default repetition penalty 1.1 applies to all modes).
A forward-pre-hook counts target forward passes so we can compute tokens per pass and back out α with §4.1.

```bash
python tools/gpu_lock_run.py python modules/08-inference-optimization/code/speculative.py --run
```

Output on the reference machine:

```text
target=Qwen/Qwen2.5-1.5B-Instruct draft=Qwen/Qwen2.5-0.5B-Instruct gamma=4 new_tokens=160 greedy
task          mode             tok/s speedup tokens/pass alpha~  identical
rewrite-code  baseline          18.2    1.00        1.00    nan  True
rewrite-code  assisted          17.4    0.96        4.38   0.93  False
rewrite-code  prompt-lookup     44.1    2.42        2.56   0.66  False
free-text     baseline          17.0    1.00        1.00    nan  True
free-text     assisted           9.8    0.57        2.84   0.71  False
free-text     prompt-lookup     15.7    0.92        1.01   0.01  False
```

Read it against the formulas:

- **Assisted, rewrite-code**: the draft is excellent (4.38 of a possible 5 tokens per pass, α ≈ 0.93) and yet the
  speed-up is 0.96×. Solving `0.96 = 4.38 / (4c + 1)` gives **c ≈ 0.89**: in eager Transformers the 0.5B draft step
  costs almost as much as the 1.5B target step (both are launch-overhead-bound; see Lesson 8.3), exactly worked
  example 2.
- **Assisted, free-text**: α ≈ 0.71 → 2.84 tokens/pass, but with c ≈ 0.89 the cost per iteration is ~4.6 target
  steps → ~0.62× predicted, 0.57× measured. Speculation can **halve** your speed.
- **Prompt lookup, rewrite-code**: 2.56 tokens/pass at near-zero draft cost → 2.42× measured vs 2.56× predicted (the
  gap is the n-gram search and cache cropping).
- **Prompt lookup, free-text**: nothing to copy (1.01 tokens/pass) → 0.92×: a small loss from failed lookups and
  verification passes over rejected candidates.
- **identical = False** for every speculative mode: see §3.3 — numerics, not a bug in the method.

### 5.3 llama.cpp: draft model and n-gram speculation

In llama.cpp the per-step overhead is small (Lesson 8.2 measured 226 tok/s for the 0.5B model), so the draft cost
ratio is closer to the bandwidth ratio. [`code/llamacpp_speculative.py`](code/llamacpp_speculative.py) starts
`llama-server` three times — no speculation, `--spec-type draft-simple -md qwen2.5-0.5b-instruct-q4_k_m.gguf --spec-draft-n-max 4`, and
`--spec-type ngram-simple` — sends the same two prompts with `temperature: 0`, and reads the server's `timings`
(`predicted_per_second`, `draft_n`, `draft_n_accepted`).

```bash
python tools/gpu_lock_run.py python modules/08-inference-optimization/code/llamacpp_speculative.py
```

```text
target=qwen2.5-1.5b-instruct-q4_k_m.gguf draft=qwen2.5-0.5b-instruct-q4_k_m.gguf n_max=4 n_predict=160 greedy
task          mode      tok/s  drafted accepted accept %
rewrite-code  none       86.7        0        0      nan
free-text     none       93.4        0        0      nan
rewrite-code  draft     103.4        0        0      nan
free-text     draft      88.0        0        0      nan
rewrite-code  ngram     349.8       96       67     69.8
free-text     ngram      86.7        0        0      nan
```

Note: in this run the `draft` rows drafted 0 tokens because the script did not yet pass `--spec-type draft-simple` (b12952 requires it). The fixed script has not yet been run on the reference machine; the draft-model numbers above therefore measure only run-to-run noise. Prompt-lookup (`ngram`) gives 4.0x on the rewrite task and nothing on free text.

Other speculative flags in b12952 (verified with `--help`): `--spec-draft-n-min`, `--spec-draft-p-min` (stop drafting
below a draft probability), `-ngld` (draft GPU layers), `-ctkd/-ctvd` (draft KV type), `--spec-type`
{`draft-simple`, `draft-eagle3`, `draft-mtp`, `ngram-simple`, `ngram-map-k`, `ngram-mod`, `ngram-cache`, …}. The older
`--draft`/`--draft-max` flags have been removed in this build (the help text says so) — many blog posts still use them.

### 5.4 Engines that support each method (December 2026, from official docs unless verified here)

| Method | Transformers 5.25 (verified) | llama.cpp b12952 (verified `--help`) | vLLM 0.34 (docs, unverified-here) |
|---|---|---|---|
| Draft model | `assistant_model=` | `-md`, `--spec-draft-n-max` | `speculative_config={"model": ..., "num_speculative_tokens": k}` |
| N-gram / prompt lookup | `prompt_lookup_num_tokens=` | `--spec-type ngram-*` | `{"method": "ngram", ...}` |
| EAGLE / EAGLE-3 | — | `--spec-type draft-eagle3` | `{"method": "eagle3", ...}` |
| MTP | — | `--spec-type draft-mtp` | `{"method": "mtp", ...}` |
| Disaggregated P/D | — | — | `--kv-transfer-config` (experimental) |

## 6. Performance implications

| Quantity | Effect of speculative decoding |
|---|---|
| Quality | identical distribution in theory (greedy: same argmax path up to numerics; sampling: exact via rejection rule) |
| Decode tok/s (batch 1) | 1.5–3× when α is high and `c` small; **< 1×** when the draft is slow (eager HF) or α low |
| TTFT | slightly worse: the draft must prefill the prompt too |
| VRAM | + draft weights + draft KV cache (0.5B bf16: ~1 GB); n-gram: nothing |
| Throughput at large batch | gains shrink or invert: at batch 64 the GPU is no longer idle on compute, so verifying rejected tokens wastes real FLOPs |
| Prefill speed | unchanged |

Speculation is a **batch-1 latency** technique. Servers enable it carefully (vLLM disables speculation above a batch
size threshold in some configurations); MTP heads with high acceptance and γ = 1 are the safest variant.

## 7. Experiments

1. **Sweep γ** in `speculative.py --run --gamma 1/2/4/8` for both tasks. Plot measured speed-up vs γ and overlay
   `S(α, γ, c)` with your measured α and c. Where do they disagree and why?
2. **Measure `c` per runtime**: compute the draft cost ratio for Transformers and for llama.cpp from the batch-1
   tok/s of each model run alone, then predict §5.2 and §5.3 speed-ups from §4.2 and compare.
3. **Sampling**: add `do_sample=True, temperature=0.7` to the HF runs. α should drop (the target's distribution is
   flatter than its argmax). By how much?
4. **RAG-like prompt**: paste a 1,000-token document and ask for a summary with quotes. Measure prompt lookup.
5. **Theory**: show that `E[T]` is maximised at γ → ∞ but `S` has a finite optimum; derive the condition
   `α^γ ≈ c·S`.

## 8. Common mistakes

- **Using a draft from another model family.** Different tokenizers → Transformers' universal assisted decoding
  re-tokenizes at extra cost; llama.cpp requires compatible vocabularies. Same family (Qwen2.5-0.5B for Qwen2.5-7B)
  is the easy path.
- **Measuring acceptance, not speed.** 4.38 tokens/pass looked great and gave 0.96×.
- **Benchmarking only copy-heavy prompts.** Prompt lookup's 2.4× on code edits becomes 0.9× on free text.
- **Expecting gains at high batch** or on CPU-bound/overhead-bound stacks.
- **Using removed llama.cpp flags** (`--draft`, `--draft-max`): check `--help` of your build.
- **Treating disaggregation as a throughput feature.** It trades hardware and transfer cost for latency isolation.

## 9. Best practices

- Measure `c` for your runtime first (draft tok/s vs target tok/s at batch 1); if `c > 0.5`, a model draft is unlikely
  to pay off.
- Prefer n-gram/prompt lookup for edit/RAG/extraction workloads; a miss costs only a few percent (0.92× above).
- Keep γ small (2–4) unless α > 0.85; let the engine adapt γ when it can.
- Use the same quantization family for draft and target in llama.cpp, and offload both fully to the GPU (`-ngl 99
  -ngld 99`); a draft on the CPU is usually too slow.
- Evaluate with your real prompt mix, and report tokens/pass, α, c and wall-clock speed-up together.

## 10. Knowledge checks

1. α = 0.75, γ = 3: compute E[T]. With c = 0.2, what is the speed-up?
2. Why does verifying 5 draft tokens cost about the same as decoding 1 token at batch 1, but not at batch 64?
3. Prove that the speculative sampling rule preserves the target distribution (sketch).
4. In our HF run assisted decoding accepted 93 % of draft tokens yet was slower than baseline. Explain with numbers.
5. Name two sources of draft tokens that need no separate model.
6. What does disaggregated prefill improve, and what does it cost?
7. *Implementation:* add a `--sample` flag to `speculative.py` that uses `do_sample=True, temperature=0.7, seed`
   and reports α for both tasks.

<details>
<summary>Answers</summary>

1. `E[T] = (1 − 0.75⁴)/(1 − 0.75) = (1 − 0.3164)/0.25 = 2.73`; `S = 2.73/(3 × 0.2 + 1) = 2.73/1.6 = 1.71`.
2. At batch 1 the step is memory-bound: the weights are read once whether 1 or 5 positions are processed, and the
   extra FLOPs fit in idle compute. At batch 64 the step is near or past the ridge point (Module 13): extra positions
   cost real compute time, and rejected positions are wasted work.
3. See §4.3: `P(x) = min(p, q) + Z·max(0, p − q)/Z = p`.
4. Tokens/pass 4.38, but one iteration costs γ·c + 1 = 4 × 0.89 + 1 = 4.56 target-step-times → 4.38/4.56 = 0.96×. The
   draft step is nearly as expensive as the target step because eager PyTorch at batch 1 is launch-overhead-bound.
5. Prompt lookup / n-gram matching; MTP modules or Medusa/EAGLE heads attached to the target.
6. It isolates prefill from decode so TTFT and ITL can be tuned separately and tail ITL stops spiking; costs extra
   GPUs, KV transfer bandwidth/latency per request, and operational complexity; it does not raise throughput.
7. Pass `do_sample=True, temperature=0.7` to all three `time_generate` calls and set `torch.manual_seed` before each;
   `identical` is no longer meaningful, compare α and tok/s.

</details>

## References

- Leviathan, Kalman, Matias. *Fast Inference from Transformers via Speculative Decoding* (ICML 2023).
  https://arxiv.org/abs/2211.17192
- Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling*, 2023. https://arxiv.org/abs/2302.01318
- Cai et al. *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*, 2024.
  https://arxiv.org/abs/2401.10774
- Li et al. *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*, 2024. https://arxiv.org/abs/2401.15077 ;
  *EAGLE-3*, 2025. https://arxiv.org/abs/2503.01840
- Gloeckle et al. *Better & Faster Large Language Models via Multi-token Prediction*, 2024. https://arxiv.org/abs/2404.19737
- DeepSeek-AI. *DeepSeek-V3 Technical Report* (MTP, §2.2 and §5.4.3), 2024. https://arxiv.org/abs/2412.19437
- Saxena. Prompt lookup decoding. https://github.com/apoorvumang/prompt-lookup-decoding
- Zhong et al. *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving* (OSDI 2024).
  https://arxiv.org/abs/2401.09670
- Patel et al. *Splitwise: Efficient Generative LLM Inference Using Phase Splitting*, 2023. https://arxiv.org/abs/2311.18677
- Qin et al. *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*, 2024. https://arxiv.org/abs/2407.00079
- vLLM docs: speculative decoding / MTP https://docs.vllm.ai/en/stable/features/speculative_decoding/mtp/ ;
  disaggregated prefill https://docs.vllm.ai/en/stable/features/disagg_prefill/
- Hugging Face Transformers: assisted generation https://huggingface.co/docs/transformers/main/en/generation_strategies
- Red Hat Developer, *Optimize vLLM speculative decoding with FastMTP heads* (Sep 2026).
  https://developers.redhat.com/articles/2026/09/08/optimize-vllm-speculative-decoding-fastmtp-heads

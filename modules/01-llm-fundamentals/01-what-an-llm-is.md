# Lesson 1.1 — What an LLM is

> **Track notes:** the script runs on every track. NVIDIA (Linux, Windows, WSL2): runs on the GPU in bf16
> (~1 GiB VRAM). Apple Silicon: `--device mps`. CPU-only: `--device cpu` (needs ~2.5 GiB free RAM; decode is
> 5–20× slower but the lesson is identical). **Prerequisites:** basic Python; `ENVIRONMENT_SETUP.md` done.
> **Effort:** 1.5–2 hours.

## 1. Learning objectives

After this lesson you can:

1. Define a *language model* and a *large* language model precisely: a function that assigns a probability to
   every possible next token, implemented by a neural network with hundreds of millions to trillions of
   *parameters*.
2. Draw the complete path from a text prompt to a generated reply, naming each stage (tokenizer, embedding,
   transformer blocks, output layer, softmax, sampling, detokenizer) and the lesson that opens it up.
3. Distinguish **training** from **inference**, and **pretraining** from **instruction tuning**, **preference
   tuning** and **fine-tuning**, including what each costs.
4. Estimate from the parameter count alone how much memory a model needs and how fast it can possibly generate
   on a given GPU — and compare the estimate with a real measurement on your machine.

## 2. Conceptual explanation

### 2.1 A language model is a next-token probability machine

A **language model** (LM) is a function that, given a sequence of text so far, returns a **probability
distribution over what comes next**. Not a single answer — a probability for *every* possible continuation unit:

```
P( next token | "The capital of France is" )

   " Paris"   0.293
   " ______"  0.122
   ":\n"      0.065
   ":\n\n"    0.058
   " __"      0.051
   ... 151,931 more entries, all > 0, summing to 1
```

(These are the real numbers Qwen2.5-0.5B-Instruct produced for this prompt in Lesson 1.3; the blank-line and
underscore options reflect fill-in-the-blank quizzes in its training data.)

The units are **tokens**: pieces of text such as `" Paris"`, `"ization"` or `"\n"` (Lesson 1.2). The fixed set
of all tokens the model knows is its **vocabulary** — 151,665 entries for Qwen2.5.

That is the *entire* interface. Everything an LLM does — chat, code, translation, reasoning — is produced by
calling this function repeatedly:

1. compute the distribution for the next token;
2. pick one token from it (most likely, or a random draw — **decoding**, Lesson 1.5);
3. append it to the text;
4. repeat until a special **end-of-sequence (EOS)** token is picked or a length limit is reached.

This loop is called **autoregressive generation** ("auto-regressive": each output is fed back as input).

### 2.2 What makes it "large"

A **large language model (LLM)** is a language model implemented as a very large neural network — today almost
always a **decoder-only transformer** (Module 2) — trained on trillions of tokens of text. "Large" refers to:

| Quantity | Qwen2.5-0.5B (our lab model) | Llama-3.1-8B | Llama-3.1-405B |
|---|---|---|---|
| Parameters | 0.49 billion | 8.0 billion | 405 billion |
| Weights in bf16 (2 bytes each) | 0.92 GiB | ~15 GiB | ~754 GiB |
| Pretraining tokens (reported) | 18 trillion | 15+ trillion | 15+ trillion |

**Parameters** (also called **weights**) are the numbers inside the network that training adjusts. A parameter
is just a floating-point number; the model is a few hundred million to a few hundred billion of them, arranged in
matrices. The network's *structure* (how matrices are multiplied together) is fixed and small — a few hundred
lines of code (you will write all of it in Lesson 2.6). All of the model's knowledge, skills and quirks live in
the parameter values.

### 2.3 How does predicting the next token produce intelligence-like behaviour?

To predict the next token of arbitrary internet text well, a model must implicitly learn grammar (to predict
`" of"` after `"The capital"`), facts (`" Paris"`), arithmetic (`"17 + 25 ="` → `" 42"`), code semantics, the
style of a speaker, and so on. Next-token prediction is a single, simple objective whose *optimal* solution
requires modelling everything that makes text predictable. That is why it scales: more parameters and more data
keep lowering the prediction error, and capabilities emerge as by-products. Keep two consequences in mind:

- The model outputs **plausible continuations**, not verified truths. A fluent wrong answer ("hallucination") is
  a high-probability continuation that happens to be false.
- The model has **no memory between calls**. A chat "remembers" earlier turns only because the whole conversation
  is sent again as the prompt every turn (bounded by the **context window**, Lesson 2.5).

### 2.4 Training vs inference

| | Training | Inference |
|---|---|---|
| Goal | find parameter values that make next-token predictions good | use fixed parameters to produce text |
| Parameters | change every step (gradient descent) | frozen, read-only |
| Passes | forward **and** backward (gradients) | forward only |
| Memory per parameter | weights + gradients + optimizer state: ~16 bytes (mixed-precision Adam) | weights only: 2 bytes (bf16), ~0.5 bytes (4-bit) |
| Compute per token | ≈ 6 × N FLOPs | ≈ 2 × N FLOPs |
| Where | clusters of thousands of GPUs, weeks to months | your laptop GPU, milliseconds per token |

(N = number of parameters; FLOP = one floating-point operation. The 2N and 6N rules are derived in §4.)

**This course is about inference** — making a *trained* model run well locally — plus the light-weight
fine-tuning of Module 11.

### 2.5 The training stages of a chat model

```mermaid
flowchart LR
    A["Random parameters"] -->|"Pretraining<br/>trillions of tokens of web, books, code<br/>objective: next-token prediction"| B["Base model<br/>(Qwen2.5-0.5B)<br/>continues text"]
    B -->|"Instruction tuning (SFT)<br/>~10^5–10^6 example conversations"| C["Instruction model"]
    C -->|"Preference tuning<br/>RLHF / DPO / GRPO: prefer better answers"| D["Chat model<br/>(Qwen2.5-0.5B-Instruct)"]
    D -->|"Your fine-tuning (Module 11)<br/>LoRA on your data"| E["Specialised model"]
```

- **Pretraining**: next-token prediction on a huge, mostly unlabelled corpus. Produces a **base model**, which
  *continues* text: ask it a question and it may produce more questions, because that is what follows questions
  on web pages. ~99 % of all training compute is spent here.
- **Instruction tuning** (supervised fine-tuning, **SFT**): continue training on conversations formatted with a
  **chat template** (`<|im_start|>user … <|im_end|>`, Lesson 1.2), so the model learns to answer in the
  assistant role and to stop with an end-of-turn token. The objective is still next-token prediction — only the
  data changes.
- **Preference tuning**: adjust the model so humans' (or a reward model's) preferred answers become more likely:
  RLHF (reinforcement learning from human feedback, Ouyang et al. 2022), DPO (direct preference optimisation,
  Rafailov et al. 2023) and, for reasoning models, RL on verifiable rewards (e.g. GRPO).
- **Fine-tuning** (general term): any further training of an existing model on narrower data — a domain, a
  format, a language. With LoRA (Module 11) it fits on a single consumer GPU.

The `-Instruct` suffix in `Qwen2.5-0.5B-Instruct` tells you it went through SFT and preference tuning. Use
instruct models for chat; use base models for raw text continuation, perplexity measurements (Module 12) and as
a starting point for your own fine-tunes.

## 3. Internal mechanics — the complete path from prompt to next token

This diagram is the map for the whole of Modules 1 and 2. Shapes are for Qwen2.5-0.5B with a 39-token prompt
(B = batch size 1, T = 39 positions, D = 896 hidden size, V = 151,936 vocabulary rows).

```
  "What is a token?"                                     text
        │  ① chat template + tokenizer            (Lesson 1.2)
        ▼
  [151644, 8948, 198, ..., 77091, 198]                   token IDs            [B, T]        integers
        │  ② embedding lookup: row i of a V×D matrix  (Lesson 1.3)
        ▼
  x₀                                                     hidden states       [B, T, D]     floats
        │  ③ 24 × transformer block                  (Module 2)
        │      x = x + Attention(RMSNorm(x))   ← mixes information ACROSS positions (Lesson 2.2)
        │      x = x + MLP(RMSNorm(x))         ← transforms EACH position (Lesson 2.4)
        ▼
  x₂₄                                                    hidden states       [B, T, D]
        │  ④ final RMSNorm, then output layer ("lm_head"): D → V    (Lesson 1.3)
        ▼
  logits                                                 one score per vocab [B, T, V]
        │  ⑤ keep the LAST position only; softmax → probabilities   (Lesson 1.4)
        ▼
  p(next token)                                          [V], sums to 1
        │  ⑥ decoding: greedy / temperature / top-k / top-p          (Lesson 1.5)
        ▼
  next ID 32 ("A")  ──► ⑦ detokenize & stream to the user; append ID; go to ② for the next token
```

Two facts already visible in the diagram drive the rest of this course:

- **Steps ②–④ use every parameter for every generated token.** Producing one token reads all 0.92 GiB of
  weights from memory. On a GPU that is far cheaper in arithmetic than in memory traffic, which is why decode
  speed is limited by memory **bandwidth** (Module 3).
- **The prompt is processed in one parallel pass (prefill), then tokens come out one at a time (decode).**
  The model computes logits for all T positions, but generation only needs the last. Real engines cache
  intermediate results (the **KV cache**, Module 7) so each new token costs one position's work, not T.

## 4. Mathematics

**The language-model factorisation.** For a token sequence `x_1 … x_n`, the chain rule of probability gives
exactly (no approximation):

```
P(x_1, …, x_n) = P(x_1) · P(x_2 | x_1) · P(x_3 | x_1, x_2) · … · P(x_n | x_1 … x_{n-1})
               = Π_{t=1..n} P(x_t | x_{<t})
```

An autoregressive LM models each factor `P(x_t | x_{<t})` with the same network `f_θ` (θ = all parameters).
Generating text is sampling from these factors one at a time.

**Training objective.** Training minimises the average **cross-entropy** (negative log-likelihood) of the true
next tokens in the corpus:

```
L(θ) = − (1/n) Σ_{t=1..n} log P_θ(x_t | x_{<t})          (units: nats per token when using ln)
```

If the model put probability 0.293 on the true next token `" Paris"`, that position contributes
`−ln 0.293 = 1.23` nats. Perfect prediction gives 0; uniform guessing over Qwen's vocabulary gives
`ln 151,936 = 11.93`. **Perplexity** = `exp(L)`: "the model is as uncertain as if choosing uniformly among
exp(L) tokens" (Module 12).

**Memory of the weights:** `bytes = N × bytes_per_parameter`.
Qwen2.5-0.5B: N = 494,032,768 (counted in Lesson 1.3).
bf16: 494,032,768 × 2 = 988 MB = **0.920 GiB**; fp32: 1.84 GiB; 4-bit: ≈ 0.25–0.3 GiB plus overhead (Module 5).

**Inference compute ≈ 2N FLOPs per token.** Almost all work is matrix–vector products: each parameter is used in
one multiply and one add per token. Qwen2.5-0.5B: 2 × 494 M ≈ **1.0 GFLOP per token** (attention over a long
context adds more, Lesson 2.2). The embedding lookup is free (a copy, not a multiply), but the tied output layer
re-uses that matrix as a real 896 × 151,936 matmul, so the 2N count is right for this model.

**Training compute ≈ 6N FLOPs per token** (2N forward, ~4N backward) — a widely used approximation from Kaplan et
al. (2020). Pretraining Qwen2.5-0.5B on 18 T tokens: `6 × 0.494e9 × 18e12 ≈ 5.3 × 10²² FLOPs`. At an optimistic
40 % utilisation of one H100's ~990 TFLOP/s dense bf16 peak, that is `5.3e22 / (0.4 × 9.9e14) ≈ 1.3e8 s ≈ 4 years`
on one GPU — weeks on a cluster. Inference of one token is ~10¹³ times cheaper.

**Upper bound on decode speed (worked example).** At batch size 1, every new token must stream all weights from
GPU memory once. With bandwidth `B` and weight bytes `W`:

```
max tokens/s ≈ B / W = 134 GB/s / 0.988 GB ≈ 136 tokens/s     (reference GPU, measured copy bandwidth)
```

This is a *ceiling* (it ignores the KV cache, kernel launch overhead and Python). Section 5 measures how close
plain Hugging Face `generate()` gets. Module 3 derives this bound properly; Module 13 shows how to approach it.

## 5. Practical implementation

[`code/hello_llm.py`](code/hello_llm.py) loads the model, formats a chat prompt, generates greedily and reports
load time, memory, time-to-first-token and decode speed using the course's `llmlab.measure` helpers.

```bash
# from the course root; the lock prevents two experiments sharing the GPU
python tools/gpu_lock_run.py python modules/01-llm-fundamentals/code/hello_llm.py
```

Output on the reference machine (RTX 1000 Ada 6 GiB, transformers 5.25.1, bf16):

```
loaded Qwen/Qwen2.5-0.5B-Instruct on cuda (torch.bfloat16) in 6.3 s: 494.0 M parameters, 0.92 GiB of weights
GPU memory after load: 0.93 GiB allocated by tensors, 2.00 GiB used on the device (includes CUDA context)
prompt -> 40 tokens

answer: A large language model refers to a machine learning algorithm that can generate human-like text based on input data, with the ability to understand and produce coherent responses in multiple languages.

new tokens 35, time to first token 51 ms, decode 20.0 tokens/s, total 1.76 s
```

How to read it:

- **Weights**: the measured tensor allocation matches `N × 2 bytes` from §4. The device-level number is
  larger because it includes the CUDA context (driver state, kernels: typically 0.3–0.5 GiB) and other
  processes. Module 6 turns this into a full VRAM model.
- **Time to first token (TTFT)** covers processing the whole prompt (prefill) plus the first sampled token.
- **Decode tokens/s** (20 here, i.e. 50 ms per token) is far below the 136 tokens/s bandwidth ceiling: we use
  about 15 % of what the memory system could deliver. For a model this small, plain
  `generate()` is limited by *per-token overhead* — Python, ~300 small kernel launches per token, the
  sampling logic — not by memory bandwidth. Bigger models get much closer to the ceiling, and optimised runtimes
  (llama.cpp, vLLM, CUDA graphs; Modules 8–9) remove most of the overhead. Keep this gap in mind: *the
  theoretical bound tells you what is possible; the measurement tells you what your software achieves.*

## 6. Performance implications

What the parameter count N alone predicts, with the numbers for our model and two larger ones on a 6 GiB GPU
(bandwidth 134 GB/s measured):

| Model | N | bf16 weights | Fits in 6 GiB at bf16? | 4-bit weights (≈4.5 bits/param) | Decode ceiling bf16 | Decode ceiling 4-bit |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 0.49 B | 0.92 GiB | yes, with room for long context | 0.26 GiB | ~136 tok/s | ~480 tok/s |
| Qwen2.5-1.5B | 1.54 B | 2.9 GiB | yes | 0.81 GiB | ~43 tok/s | ~155 tok/s |
| Llama-3.1-8B | 8.0 B | 15 GiB | **no** | 4.2 GiB | — | ~30 tok/s |

(Ceilings = 134 GB/s ÷ weight bytes; *exact arithmetic on the stated inputs*, ignoring KV cache and overhead.
The 4-bit column shows why quantization, Module 5, is the key to running 7–8 B models on small GPUs — and the
quality cost of doing so is measured in Modules 5 and 12.)

Further consequences:

- **Latency has two parts**: TTFT grows with prompt length (prefill is compute-bound, Lesson 2.5); per-token
  latency is roughly constant per model and hardware (decode is bandwidth-bound).
- **CPU inference works** but is slower: a laptop CPU's memory bandwidth is ~60–100 GB/s and its matrix
  throughput is far below the GPU's, and prefill suffers most. Try `--device cpu` (Experiment 2).
- **Training is out of reach for full models on this machine** (~16 bytes/param × 0.5 B = 8 GB just for weights,
  gradients and Adam state); fine-tuning with LoRA/QLoRA is not (Module 11).

## 7. Experiments

1. **Base vs instruct.** Run `hello_llm.py --model Qwen/Qwen2.5-0.5B` (base model; ~1 GB download). The script
   still applies a chat template (the base tokenizer ships one), but the base model was never tuned on it.
   *Record* the answer and whether generation stops before `--max-new-tokens`. *Expect* the base model to ramble,
   continue with new questions, or not stop, because it never learned that `<|im_end|>` ends an assistant turn.
2. **CPU vs GPU.** Run with `--device cpu`. *Record* TTFT and decode tokens/s. *Expect* both to drop, TTFT by a
   larger factor than decode: prefill is matrix-matrix work where the GPU's compute advantage is largest, while
   decode is memory-bound and the bandwidth gap (GPU ~134 GB/s vs laptop DDR5 ~60–80 GB/s *heuristic*) is smaller.
3. **Prompt length.** Paste a 1,500-word text into `--question`. *Expect* TTFT to grow (more prefill work) while
   decode tokens/s stays almost the same. Lesson 2.5 measures this systematically.
4. **Predict, then measure.** Before running `--model Qwen/Qwen2.5-1.5B-Instruct` (~3 GB download), write down
   your predicted weight memory and decode ceiling from §6. Then compare.

## 8. Common mistakes

- **Treating the model as a database.** It outputs probable text. Verify facts; ground it with retrieval if
  correctness matters.
- **Thinking the model "remembers" a conversation.** The application resends history every turn; long chats hit
  the context limit and cost more prefill each turn.
- **Using a base model for chat** (or an instruct model without its chat template, Lesson 1.2).
- **Confusing parameters with tokens.** "8B" is the parameter count; "128K" is the context length in tokens;
  "15T" is the training-set size in tokens.
- **Estimating memory as parameters × 4 bytes.** Inference is normally bf16/fp16 (2 bytes) or quantized
  (0.5–1 byte), and you must add KV cache and runtime overhead (Module 6).
- **Timing a GPU without synchronising** or including the first (warm-up) call. `llmlab.measure` handles both;
  Module 13 explains why they matter.

## 9. Best practices

- Always record **model name + revision, precision, runtime + version, prompt length, new tokens, decoding
  settings and hardware** with any number you report (`llmlab.measure.save_result` does it).
- Before running a model, estimate its weight memory and decode ceiling from N; afterwards, compare. The size of
  the gap tells you where to optimise.
- Prefer instruct models + chat templates for applications; base models for evaluation of raw LM quality and as
  fine-tuning starting points.
- Separate TTFT and decode speed in every latency discussion; they have different causes and different fixes.

## 10. Knowledge checks

1. In one sentence each: what is a token, a vocabulary, a parameter, and a logit?
2. Why can the same network both answer questions and write code, when it was trained only to predict the next
   token?
3. A model has 7.6 B parameters. Estimate its bf16 weight memory in GiB and its batch-1 decode ceiling on a
   GPU with 448 GB/s bandwidth.
4. What changes between the base model and the instruct model: the architecture, the objective, or the data?
5. Using the 6N rule, how many FLOPs does it take to train a 1 B-parameter model on 2 T tokens?
6. Why does a 4-bit model decode faster than a bf16 model on the same GPU (at batch 1), if both do the same
   number of multiplications?
7. *Implementation:* modify `hello_llm.py` to print the 5 most likely first tokens of the answer with their
   probabilities (hint: `model(input_ids).logits[0, -1]`, then `torch.softmax`, then `torch.topk`).

<details>
<summary>Answers</summary>

1. A token is one unit of text the model reads/writes as a single symbol (word, sub-word, byte); the vocabulary
   is the fixed list of all tokens it knows; a parameter is one learned number in the network's weight matrices;
   a logit is the unnormalised score the model outputs for one vocabulary entry before softmax.
2. Predicting arbitrary text well *requires* modelling grammar, facts, code semantics, reasoning patterns, etc.,
   because all of them make text more predictable; the single objective forces the network to learn them.
3. 7.6e9 × 2 B = 15.2e9 B = 14.2 GiB. Ceiling ≈ 448 GB/s ÷ 15.2 GB ≈ 29 tokens/s (before KV cache and overhead).
4. Only the data (and, for preference tuning, the optimisation method). The architecture is identical; SFT still
   uses next-token cross-entropy, on chat-formatted conversations.
5. 6 × 1e9 × 2e12 = 1.2 × 10²² FLOPs.
6. At batch 1, decode time is dominated by reading the weights from memory; 4-bit weights are ~3.5–4× fewer bytes
   than bf16, so each token needs ~3.5–4× less memory traffic. The arithmetic is not the bottleneck (and is done
   in 16-bit after dequantization anyway, Module 5).
7. After building `enc`: `p = torch.softmax(model(enc["input_ids"]).logits[0, -1].float(), -1)`;
   `v, i = torch.topk(p, 5)`; print `tok.decode([int(t)])` with `v`. Lesson 1.4's `logits_walkthrough.py` does
   this in full.
</details>

## References

- Vaswani et al. (2017). *Attention Is All You Need.* https://arxiv.org/abs/1706.03762
- Radford et al. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2). https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Brown et al. (2020). *Language Models are Few-Shot Learners* (GPT-3). https://arxiv.org/abs/2005.14165
- Kaplan et al. (2020). *Scaling Laws for Neural Language Models* (the 6N training-FLOPs approximation). https://arxiv.org/abs/2001.08361
- Hoffmann et al. (2022). *Training Compute-Optimal Large Language Models* (Chinchilla). https://arxiv.org/abs/2203.15556
- Ouyang et al. (2022). *Training language models to follow instructions with human feedback* (InstructGPT / RLHF). https://arxiv.org/abs/2203.02155
- Rafailov et al. (2023). *Direct Preference Optimization.* https://arxiv.org/abs/2305.18290
- Qwen Team (2024). *Qwen2.5 Technical Report* (18 T pretraining tokens, model family). https://arxiv.org/abs/2412.15115
- Hugging Face model card: Qwen/Qwen2.5-0.5B-Instruct. https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

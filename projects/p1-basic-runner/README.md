# Project P1 — Basic local LLM runner

## Goal

Build a command-line runner for a Hugging Face chat model. For every prompt it shows:

- the exact rendered chat-template prompt;
- the generated answer;
- **load time**, **memory** (GPU and process RAM), **TTFT**, **prefill and decode tok/s**;
- the **top-k next-token probabilities** for the first steps.

The runner is configured by a JSON file, and command-line flags override the file.

## Background

Modules 1, 4, 9.4 and 10.2 cover the background: tokenization and chat templates, sampling, `GenerationConfig`, and
revision pinning. The runner uses `llmlab.measure.time_generate` for timing and `llmlab.measure.save_result` for
logging.

## Architecture

```
config.json + CLI flags --load_config()--> cfg
cfg --> AutoTokenizer / AutoModelForCausalLM.from_pretrained(revision=..., dtype=...)  (timed: load s, GPU/RAM)
for each prompt:
   apply_chat_template(system + user, add_generation_prompt=True)   -> rendered prompt, token count
   pass 1 (timed):    time_generate(...)  -> TTFT, prefill tok/s, decode tok/s, peak GPU
   pass 2 (inspect):  generate(output_logits=True, return_dict_in_generate=True)
                      -> top_k_table() per step: chosen token, p, top-k alternatives
   save_result("basic_runner", {...})
```

The timed pass and the inspection pass are separate because returning logits adds overhead that would distort the
timings.

## Step-by-step build

1. **`load_config(argv)`** — argparse with `--config`. The JSON file is loaded first; only flags you actually pass
   override it.
2. **`sampling_kwargs(cfg)`** — `temperature 0` → `do_sample=False` (greedy). Otherwise `do_sample=True` with
   `temperature`/`top_p`, and the seed is set.
3. **Load** — pin `revision`, choose `dtype`, choose the device automatically (cuda → mps → cpu). Report load time,
   `torch.cuda.memory_allocated`, and process RSS from psutil.
4. **Render** — print the templated prompt so the user can see the system prompt and the generation prompt.
5. **Timed pass** — `time_generate` → TTFT, decode tok/s, total time.
6. **Inspection pass** — softmax over each step's logits; `top_k_table` returns `(token, p)` pairs.
7. **Log** — `save_result("basic_runner", ...)` appends to `~/llm-lab/results/basic_runner.jsonl`.

## How to run

```bash
python tools/gpu_lock_run.py python projects/p1-basic-runner/runner.py --config projects/p1-basic-runner/config.json
python tools/gpu_lock_run.py python projects/p1-basic-runner/runner.py --config projects/p1-basic-runner/config.json \
    --temperature 0.7 --top-p 0.9 --seed 1 --prompt "Write a haiku about VRAM."
```

## Expected output (reference machine, RTX-class 6 GiB laptop GPU, bf16)

```
model Qwen/Qwen2.5-0.5B-Instruct | 494.0 M params | bf16 on cuda
load 8.00 s | weights on GPU 0.928 GiB | process RAM 0.82 GiB

rendered prompt (30 tokens):
<|im_start|>system
You are a concise assistant.<|im_end|>
<|im_start|>user
What is a KV cache? Answer in one sentence.<|im_end|>
<|im_start|>assistant

output: 'A KV cache is a type of memory cache that stores key-value pairs, allowing for fast access to data by quickly retrieving the most recently used or frequently accessed data.'
metrics: TTFT 82.6 ms (prefill 363 tok/s) | decode 11.2 tok/s | 34 tokens in 3.04 s | peak GPU 0.938 GiB

step  chosen                p   top-5 alternatives
   0  'A'               0.991   'A':0.99  'KV':0.00  'K':0.00  'An':0.00  'Key':0.00
   1  ' KV'             0.496   ' KV':0.50  ' K':0.18  ' Key':0.09  ' key':0.06  ' cache':0.02
   2  ' cache'          0.704   ' cache':0.70  ' (':0.29  ' Cache':0.00  'Cache':0.00  ' store':0.00
   5  ' type'           0.177   ' type':0.18  ' specialized':0.09  ' memory':0.09  ' temporary':0.09  ' data':0.08
   ...
second prompt: 'The capital of France is Paris. One fact about Paris is that it is the largest city in France and the second-largest city in the European Union.'
metrics: TTFT 67.0 ms (prefill 448 tok/s) | decode 17.7 tok/s | 31 tokens in 1.76 s | peak GPU 0.943 GiB
```

**Notes on these numbers:**

- **Decode speed.** This run decoded at 11–18 tok/s, below the ~23 tok/s measured in Lessons 9.4 and 9.6. The first
  prompt also includes warm-up, and the machine was shared with other jobs. Treat single runs as noisy, and repeat
  runs as P5 does.
- **Top-k table.** It shows where greedy decoding was close to a coin flip. At step 1, " KV" won with p 0.50
  against " K" at 0.18. At step 5, " type" won with p 0.18. These near-ties are where other runtimes and precisions
  diverge (Lesson 9.6).
- **Factual error.** The second answer is wrong: Paris is not the EU's second-largest city. This is a 0.5B model's
  knowledge limit.

## Extension ideas

- Add `--stream` with `TextIteratorStreamer` and measure TTFT as the user sees it.
- Show the entropy per step and flag steps with entropy above a threshold.
- Add a `--backend llama.cpp` option that uses `/completion` with `n_probs` for the top-k table.
- Run a whole JSONL file of prompts and write a CSV of metrics.

## Evaluation rubric

| Criterion | Points |
|---|---|
| Loads a pinned revision; config file plus CLI overrides work | 15 |
| Prints the rendered chat-template prompt and its token count | 10 |
| Correct greedy vs sampling settings (no sampling-default leaks) | 15 |
| Load time, GPU and RAM memory, TTFT, prefill and decode tok/s, measured correctly (warm-up, sync) | 25 |
| Per-step top-k probabilities from real logits | 20 |
| Results logged with `save_result`; runs on CPU/MPS fallback | 10 |
| Code clarity and README | 5 |

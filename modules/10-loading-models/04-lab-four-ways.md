# Lesson 10.4 — Lab: four ways to load a model, and how to choose a stack

> **Track notes:** NVIDIA Windows (reference): Transformers, llama.cpp and Ollama run here; vLLM is 🔒 Linux/WSL2
> and is skipped when no server is reachable. Apple Silicon/CPU: the first three run, slower. **Prerequisites:**
> 9.1–9.4, 10.1–10.3. **Effort:** 1.5 h.

## 1. Learning objectives

1. Load the same model four ways (Transformers safetensors, llama.cpp GGUF, Ollama, vLLM) and compare load time,
   memory and TTFT.
2. Use a model/quant/engine selection guide grounded in Module 6's memory formulas.

## 2. Conceptual explanation

"Loading" means something different in each runtime:

| Runtime | What loading involves |
|---|---|
| Transformers | build the module, read the safetensors (mmap), cast and copy the weights to the GPU, warm up kernels on the first call |
| llama.cpp | spawn a process, mmap the GGUF, upload offloaded tensors, allocate the KV cache and compute buffers, capture CUDA graphs |
| Ollama | the same as llama.cpp, behind a daemon that loads on the first request and keeps the model warm for `keep_alive` (default 5 min) |
| vLLM | start the engine, load weights, profile memory, pre-allocate KV blocks up to `gpu_memory_utilization`, capture CUDA graphs; takes tens of seconds, once |

## 3. Internal mechanics

[`code/four_ways.py`](code/four_ways.py) reuses Lesson 9.6's `runtime_clients.py` and measures each runtime in turn:

1. `TransformersBackend` reports its own load time.
2. `llama_server()` measures the time from spawning the process until `/health` returns OK. It stops the server
   afterwards.
3. Ollama reports its own `load_duration`.
4. vLLM is probed at `--vllm-url`.

Each runtime gets the same greedy chat request (40 tokens), and the script records GPU memory with `nvidia-smi`.

## 4. Mathematics: the selection guide

[`code/choose_stack.py`](code/choose_stack.py) estimates the memory a model needs in each format:

```
weights(format) + KV cache + about 10% overhead
```

- **Weights** come from Lesson 10.1's bits-per-weight figures.
- **KV cache** is `llmlab.vram.kv_cache_bytes(spec, context, kv_dtype, users)`.

It then applies a rule:

| Situation | Recommendation |
|---|---|
| 1 user | llama.cpp/Ollama with the largest GGUF quant that fits |
| many users, Linux, capable GPU | vLLM/SGLang with FP8 or AWQ |
| Mac | MLX or llama.cpp |
| nothing fits | a smaller model or partial offload (`-ngl`), with a note when the KV cache dominates |

Output on the reference machine (pure arithmetic, no GPU):

```
Llama-3.1-8B | 6.0 GiB GPU, 32.0 GiB RAM, windows | 1 user(s) x 4096 tokens, KV fp16
format           est. GiB  fits
fp16                16.14  no
q8_0                 9.13  no
q6_k                 7.32  no
q5_k_m               6.51  no
q4_k_m               5.72  yes
q3_k_m               4.84  yes
q2_k                 3.95  yes
recommendation: llama.cpp / Ollama with q4_k_m

Llama-3.1-8B | 24.0 GiB GPU, 32.0 GiB RAM, linux | 8 user(s) x 8192 tokens, KV fp16
format           est. GiB  fits
bf16                24.44  no
fp8                 17.94  yes
awq-int4-g128       14.81  yes
recommendation: vLLM (or SGLang) with fp8
```

**Worked check of the 6 GiB case.** Q4_K_M weights are ≈ 8.03 × 10⁹ × 4.85 bit / 8 ≈ 4.87 GB = 4.53 GiB. The KV
cache is 32 layers × 2 × 8 KV heads × 128 × 2 B × 4096 = 0.5 GiB. Adding 10% overhead gives ≈ 5.6–5.7 GiB, which
fits just under the 6 GiB budget.

## 5. Practical implementation

```bash
python tools/gpu_lock_run.py python modules/10-loading-models/code/four_ways.py
python modules/10-loading-models/code/choose_stack.py --model Qwen2.5-7B --vram 6 --context 16384
```

Output on the reference machine:

```
skip vllm: nothing at http://127.0.0.1:8000 (🔒 start it in WSL2 -- Lesson 9.3)

way                                           load s  GPU MiB prompt tok  TTFT ms  answer
transformers (bf16 safetensors)                10.00     1116         30      724  'The capital of France is Paris. One fact about Paris is that'
llama.cpp (qwen2.5-0.5b-instruct-q8_0.gguf)     4.75      677         30       82  'The capital of France is Paris. One fact about Paris is that'
ollama (qwen2.5:0.5b)                           2.80      461         30     3054  'The capital of France is Paris. One fact about Paris is that'
```

**Reading the results:**

- **Prompts and answers.** All three runtimes rendered the same 30-token prompt and gave the same greedy answer
  prefix.
- **TTFT is first-request TTFT, not steady state.**
  - Transformers' 724 ms includes the first CUDA kernel launches.
  - Ollama's 3,054 ms is a cold request: the daemon loaded the model on demand, and its reported `load_duration` was
    2.8 s.
  - Lesson 9.6 measured warm TTFTs of 10–50 ms.
- **Load time.**
  - Transformers' 10 s is dominated by importing torch/transformers and initialising CUDA, not by reading 1 GB.
  - llama.cpp is ready in under 5 s.
- **Memory follows bytes per weight:** bf16 1,116 MiB, Q8_0 677 MiB, Q4_K_M 461 MiB.

**vLLM, the fourth way** (🔒 WSL2; commands from Lesson 9.3, not run on the reference machine):

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
    --gpu-memory-utilization 0.6 --max-model-len 4096
python modules/10-loading-models/code/four_ways.py --vllm-url http://localhost:8000
```

## 6. Performance implications

- **Interactive local use:** a daemon that keeps the model warm (Ollama, or a llama-server you leave running)
  removes load time from the user's path.
- **Scripts and evaluations:** Transformers' load cost is paid once per process, so batch your work into one
  process.
- **Servers:** vLLM's slow start buys pre-allocated KV memory and CUDA graphs, which pay off under concurrency
  (Project P5).

## 7. Experiments

1. Run `four_ways.py` twice in a row. Which load times shrink thanks to the OS file cache?
2. Pass `--gguf ...q4_k_m.gguf` and compare memory with the Ollama row.
3. Use `choose_stack.py` to find the largest Qwen2.5 model that fits your GPU at 8k context with 1 user and with
   4 users.

## 8. Common mistakes

- Comparing cold Ollama TTFT with warm llama.cpp TTFT.
- Choosing a quant by file size alone and forgetting the KV cache at your real context length and concurrency.
- Choosing vLLM for a single-user Windows laptop.

## 9. Best practices

- Report load time, cold TTFT and warm TTFT as separate numbers.
- Run the selection guide before downloading anything. Check its result against a real load
  (`nvidia-smi` or `/api/ps`).

## 10. Knowledge checks

1. Why was Ollama's TTFT 3 s here but 20 ms in Lesson 9.6?
2. Why does Transformers take 10 s to "load" a 1 GB model?
3. When does `choose_stack.py` recommend vLLM?

<details><summary>Answers</summary>

1. This request was cold: the model was not resident, so the daemon loaded it before answering. Lesson 9.6 measured
   warm requests after a warm-up.
2. Most of the time goes to Python imports, CUDA context creation and module construction. Reading 1 GB from an SSD
   takes well under a second.
3. When there are several concurrent users on Linux, the GPU supports the format, and the model fits.

</details>

## References

- Lesson 9.3 (vLLM serve flags); vLLM docs: https://docs.vllm.ai
- Ollama `keep_alive` and `load_duration`: https://github.com/ollama/ollama/blob/main/docs/api.md
- `llmlab.vram` (Module 6 formulas)

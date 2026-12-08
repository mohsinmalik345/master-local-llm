# Course roadmap

Sixteen modules, eight projects and a final project, in four levels. Each level ends with a checkpoint: do not
move on until you can do everything in it without notes.

## Dependency graph

```
            M01 Fundamentals
                  │
            M02 Transformer ─────────────────────────────┐
                  │                                       │
   M03 GPU ── M04 Numerics                                │
      │           │                                       │
      │       M05 Quantization ── P2 Quant lab            │
      │           │                                       │
      └──── M06 VRAM ── P3 VRAM calculator                │
                  │                                       │
            M07 KV cache ── P4 KV experiment ◄────────────┘
                  │
            M08 Attention & inference optimization
                  │
   M10 Loading ── M09 Runtimes ── P1 Runner, P5 Benchmark
                  │
      ┌───────────┼──────────────┬──────────────┐
  M11 Fine-tune  M12 Evaluation  M13 Perf eng.  M14 Multi-GPU
                  │ P8 Dashboard  │ P6 Limited GPU
                  └───────┬───────┘
                  M15 Deployment ── P7 API
                          │
                  M16 Selection ── FINAL: optimization platform
```

## Level 1 — Beginner (what is happening inside)

| Module | Lessons | Effort | Depends on |
|---|---|---|---|
| [M01 LLM fundamentals](modules/01-llm-fundamentals/) | 1.1 What an LLM is · 1.2 Tokenization · 1.3 Tensors, embeddings, layers, forward pass · 1.4 Logits, softmax, autoregressive generation · 1.5 Decoding strategies · 1.6 Lab: a language model from scratch | 10–14 h | — |
| [M02 Transformer architecture](modules/02-transformer-architecture/) | 2.1 Architecture families & the block · 2.2 Self-attention & causal masking · 2.3 MHA, MQA, GQA · 2.4 FFN & SwiGLU · 2.5 Positions, RoPE & context windows · 2.6 Lab: rebuild a real Qwen2 block and match Hugging Face | 12–16 h | M01 |

**Checkpoint 1:** Given a prompt, explain every tensor shape from token IDs to the sampled next token in a
GQA model, and write scaled dot-product attention with a causal mask from memory.

## Level 2 — Intermediate (memory, numbers, and bytes)

| Module | Lessons | Effort | Depends on |
|---|---|---|---|
| [M03 GPU architecture & memory](modules/03-gpu-architecture/) | 3.1 GPU architecture · 3.2 Memory hierarchy, VRAM, bandwidth, PCIe · 3.3 Compute, FLOPS, data types, kernels · 3.4 Why decode is bandwidth-bound · 3.5 Offloading & multi-GPU overview | 10–12 h | M02 |
| [M04 Numerical precision](modules/04-numerical-precision/) | 4.1 Binary & IEEE 754 floats · 4.2 Low-precision formats (FP8, INT8, INT4, INT3, INT2) · 4.3 Error, accumulation & precision vs accuracy | 6–8 h | M03 |
| [M05 Quantization](modules/05-quantization/) | 5.1 Quantization from first principles · 5.2 PTQ, QAT, calibration & dequantization · 5.3 GPTQ & AWQ · 5.4 bitsandbytes, HQQ, Quanto · 5.5 GGUF & llama.cpp quant types · 5.6 EXL2/EXL3, FP8 & choosing a format · 5.7 Lab: quantize, measure, compare | 16–22 h | M04 |
| [M06 VRAM calculation](modules/06-vram-calculation/) | 6.1 The VRAM memory model · 6.2 Weight memory · 6.3 Activations, overhead & calibration · 6.4 Worked examples 0.5B → 671B | 6–8 h | M05 |

**Checkpoint 2:** Without running anything, estimate the VRAM of Llama-3.1-8B at Q4_K_M with 16K context and say
whether it fits in 8 GiB; then explain the difference between NF4, GPTQ-int4 and Q4_K_M at the byte level.

## Level 3 — Advanced (making inference fast)

| Module | Lessons | Effort | Depends on |
|---|---|---|---|
| [M07 KV cache](modules/07-kv-cache/) | 7.1 Why the KV cache exists · 7.2 KV memory & attention variants · 7.3 Cache optimizations · 7.4 KV cache in real engines · 7.5 Lab: KV experiments | 10–12 h | M06 |
| [M08 Attention & inference optimization](modules/08-inference-optimization/) | 8.1 FlashAttention & SDPA backends · 8.2 PagedAttention, continuous batching, chunked prefill · 8.3 Fusion, CUDA graphs, torch.compile · 8.4 Speculative decoding, MTP, disaggregation · 8.5 What improves what | 12–14 h | M07 |
| [M09 Runtimes](modules/09-runtimes/) | 9.1 llama.cpp · 9.2 Ollama · 9.3 vLLM · 9.4 Hugging Face Transformers · 9.5 Other ecosystems · 9.6 Lab: one model, three runtimes | 12–16 h | M08 |
| [M10 Loading models](modules/10-loading-models/) | 10.1 Model repositories & file formats · 10.2 Downloading, caching, revisions · 10.3 Device maps, offloading, sharding · 10.4 Lab: four ways to load a model | 6–8 h | M09 |

**Checkpoint 3:** Explain why a 4-bit model can decode faster than FP16 yet prefill slower, and run the same
model in two runtimes with matched settings and a fair benchmark.

## Level 4 — Expert (engineering decisions)

| Module | Lessons | Effort | Depends on |
|---|---|---|---|
| [M11 Fine-tuning, LoRA & QLoRA](modules/11-fine-tuning/) | 11.1 Fine-tuning & training memory · 11.2 LoRA from scratch · 11.3 QLoRA & memory savers · 11.4 Lab: LoRA/QLoRA → merge → deploy | 10–12 h | M05, M10 |
| [M12 Evaluation](modules/12-evaluation/) | 12.1 Likelihood metrics · 12.2 Task benchmarks · 12.3 Judges, humans & statistics · 12.4 Lab: quantization evaluation framework | 10–12 h | M05, M09 |
| [M13 Performance engineering](modules/13-performance-engineering/) | 13.1 Roofline & arithmetic intensity · 13.2 Benchmark methodology · 13.3 Profiling labs · 13.4 Bottleneck diagnosis | 12–14 h | M08, M09 |
| [M14 Multi-GPU & distributed](modules/14-multi-gpu/) | 14.1 Parallelism strategies · 14.2 Interconnects, NCCL & topology · 14.3 Multi-GPU planning · 14.4 Lab: tensor parallelism | 6–8 h | M13 |
| [M15 Production deployment](modules/15-deployment/) | 15.1 Inference APIs & streaming · 15.2 Concurrency, queues, limits, auth · 15.3 Observability & health · 15.4 Docker, lifecycle & recovery · 15.5 Capacity planning | 10–12 h | M09, M13 |
| [M16 Hardware & model selection](modules/16-selection/) | 16.1 Decision framework · 16.2 Optimization profiles A–F | 4–6 h | all |

**Checkpoint 4:** Given a GPU, a user count and a quality bar, choose model size, quantization, KV precision,
context length and runtime — and design the benchmark and evaluation that would prove the choice.

## Projects

| Project | After | Builds on |
|---|---|---|
| [P1 Basic local LLM runner](projects/p1-basic-runner/) | M10 | M01, M09 |
| [P2 Quantization laboratory](projects/p2-quantization-lab/) | M05 | M04, M05 |
| [P3 VRAM calculator](projects/p3-vram-calculator/) | M06 | M06 |
| [P4 KV-cache experiment](projects/p4-kv-cache-experiment/) | M07 | M07 |
| [P5 Local inference benchmark](projects/p5-inference-benchmark/) | M09 | M09, M13 |
| [P6 Optimize a model for a limited GPU](projects/p6-limited-gpu-optimization/) | M13 | M05–M08 |
| [P7 Local LLM API](projects/p7-local-llm-api/) | M15 | M15 |
| [P8 Accuracy vs performance dashboard](projects/p8-dashboard/) | M12 | M12, P2, P5 |
| [Final: Local LLM optimization platform](projects/final-optimization-platform/) | M16 | everything |

## Suggested schedules

- **Part-time (8 h/week):** ~6 months. One module every 1–2 weeks, a project every ~3 weeks.
- **Full-time:** ~6 weeks.
- **Fast path for practitioners** (already comfortable with transformers): M03 → M04 → M05 → M06 → M07 → M09 →
  M13 → M16, plus P2, P3, P5, P6.

Effort estimates are for reading, running every lab and doing the exercises. Do not skip the experiments: most of
the understanding comes from predicting a number, measuring it, and explaining the gap.

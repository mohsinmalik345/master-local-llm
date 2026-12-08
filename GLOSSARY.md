# Glossary

Terms are grouped alphabetically. `→ Mxx` points to the module that teaches the term in depth.

## A

**Accumulation precision** — The data type used to add up partial products inside a matmul. Low-precision
inputs (FP16, INT8) are usually accumulated in FP32 (or INT32) to avoid rounding errors piling up. → M04

**Activation** — Any intermediate tensor produced during a forward pass (the outputs of layers), as opposed to
the learned weights. Also short for *activation function*. → M01, M06

**Activation function** — A non-linear function applied element-wise inside a network (ReLU, GELU, SiLU). Without
it, stacked layers would collapse into one linear map. → M01, M02

**Activation quantization** — Quantizing the activations (not just weights) so the matmul itself runs in low
precision (e.g. W8A8, FP8). Harder than weight-only quantization because activations have outliers. → M05

**Adapter** — A small set of trainable parameters added to a frozen model (LoRA is the most common kind). → M11

**ALiBi** — Attention with Linear Biases: a positional method that adds a distance penalty to attention scores
instead of using position embeddings. → M02

**Arithmetic intensity** — FLOPs performed per byte moved from memory. Low intensity → memory-bound;
high intensity → compute-bound. → M13

**Asymmetric quantization** — Quantization with a zero-point so the integer range covers [min, max] of the data
rather than [−max|x|, +max|x|]. → M05

**Attention** — The operation that lets each token mix in information from other tokens, weighted by
query–key similarity. → M02

**Attention sink** — The observation that models put large attention on the first tokens; keeping them makes
sliding-window KV eviction stable (StreamingLLM). → M07

**Autoregressive generation** — Producing text one token at a time, feeding each generated token back as input
for the next step. → M01

**AWQ (Activation-aware Weight Quantization)** — A weight-only PTQ method that scales salient weight channels
(chosen by activation magnitude) before quantization to protect them. → M05

## B

**Bandwidth (memory)** — Bytes per second the GPU can move between VRAM and its compute units. The main limit on
single-stream decode speed. → M03

**Batch size** — Number of sequences processed together in one forward pass. Raises throughput by reusing each
loaded weight for more tokens. → M03, M08, M13

**BF16 (bfloat16)** — 16-bit float with 8 exponent bits (same range as FP32) and 7 mantissa bits. Rarely
overflows, which makes it the default dtype for modern LLMs. → M04

**bitsandbytes** — Library providing LLM.int8() and 4-bit NF4/FP4 quantization for PyTorch/Transformers. → M05

**Block (quantization)** — A group of consecutive weights sharing one scale (and maybe a zero/min). Smaller blocks
→ less error, more metadata overhead. → M05

**BPE (Byte-Pair Encoding)** — Tokenizer training algorithm that repeatedly merges the most frequent adjacent
pair of symbols into a new token. → M01

**bpw (bits per weight)** — Effective storage per parameter *including* scales and metadata. Q4_K_M is ~4.85
bpw, not 4. → M05, M06

## C

**Cache (KV)** — See *KV cache*.

**Caching allocator** — PyTorch's GPU memory manager: it keeps freed blocks for reuse, so `memory_reserved` ≥
`memory_allocated`. → M03

**Calibration dataset** — Sample inputs used by a quantization method to observe activations or estimate the
Hessian (GPTQ, AWQ, imatrix, static activation quant). → M05

**Causal mask** — Mask that prevents a token from attending to later tokens; required for next-token prediction.
→ M02

**Chat template** — Model-specific format (special tokens, roles) that turns a list of messages into the exact
token sequence the model was trained on. Using the wrong one silently degrades quality. → M01, M10

**Chunked prefill** — Splitting a long prompt's prefill into chunks so it can be interleaved with other
requests' decode steps and its activation memory stays bounded. → M08

**Compute capability (CC)** — NVIDIA's version number for a GPU architecture (8.6 Ampere, 8.9 Ada, 9.0 Hopper,
12.0 consumer Blackwell). Determines supported data types and kernels. → M03

**Compute-bound** — Performance limited by arithmetic throughput rather than memory movement (e.g. prefill of
long prompts, large batches). → M13

**Context window** — Maximum number of tokens (prompt + generated) a model can attend to. → M02, M07

**Continuous batching** — Scheduling that adds and removes sequences from the running batch at every decode step
instead of waiting for the whole batch to finish. → M08

**Cross-entropy** — Average negative log-probability the model assigns to the correct next tokens; the training
loss and the basis of perplexity. → M12

**CUDA** — NVIDIA's GPU programming platform; the "CUDA version" of a build is the runtime it targets. → M03

**CUDA context** — Per-process GPU state (loaded kernels, runtime structures) costing ~300 MB–1 GB of VRAM before
any tensor is allocated. → M03, M06

**CUDA graph** — A recorded sequence of kernel launches replayed with one call, eliminating per-kernel CPU launch
overhead; most useful for small-batch decode. → M08

**CUDA core** — A scalar FP32/INT32 arithmetic unit inside an SM (as opposed to a tensor core). → M03

## D

**Data parallelism** — Running full model replicas on several GPUs, each serving different requests. → M14

**Decode** — The generation phase after prefill: one new token per sequence per step, reading all weights and the
KV cache each step. Usually memory-bandwidth-bound. → M02, M07

**Dequantization** — Converting quantized integers back to floating point (`x ≈ scale × (q − zero)`), typically
fused into the matmul kernel. → M05

**Device map** — Assignment of model layers to devices (GPU 0, GPU 1, CPU, disk) when loading with Transformers /
Accelerate. → M10

**Disaggregated serving** — Running prefill and decode on different GPU pools so each can be optimised separately.
→ M08

**Double quantization** — Quantizing the quantization scales themselves (QLoRA/NF4), saving ~0.37 bits per
weight. → M05

**Dynamic quantization** — Activation scales computed at runtime from the actual tensor, rather than fixed from a
calibration set. → M05

**Dynamic range** — Ratio between the largest and smallest representable magnitudes of a number format. → M04

## E

**E4M3 / E5M2** — The two FP8 formats: 4 exponent + 3 mantissa bits (more precision, used for weights/activations)
vs 5 + 2 (more range, used for gradients). → M04

**Embedding** — The learned vector for each token ID (a row of the embedding matrix), and more generally any vector
representation. → M01

**Encoder / decoder** — Encoder-only models (BERT) see the whole input bidirectionally; decoder-only models
(GPT, Llama, Qwen) are causal and generate text; encoder-decoder models (T5) do both. → M02

**EOS token** — End-of-sequence token; generating it stops generation. → M01

**Exact match (EM)** — Metric: 1 if the normalised answer equals the reference exactly, else 0. → M12

**EXL2 / EXL3** — ExLlama's quantization formats allowing mixed, fractional average bitrates chosen by measured
error. → M05

**Expert parallelism** — Placing different MoE experts on different GPUs. → M14

## F

**F1 score** — Harmonic mean of precision and recall over answer tokens; partial credit for QA. → M12

**Fine-tuning** — Further training a pretrained model on task-specific data. → M11

**FlashAttention** — An exact attention algorithm that tiles Q/K/V through on-chip SRAM with an online softmax,
never materialising the n×n score matrix. Saves memory and time. → M08

**FLOP / FLOPS / TFLOPS** — Floating-point operation(s); FLOPS = per second; TFLOPS = 10¹² per second. A forward
pass costs ≈ 2 × parameters FLOPs per token. → M03

**FP8 / FP16 / FP32** — 8-, 16-, 32-bit floating-point formats. → M04

**Fragmentation** — Free GPU memory split into pieces too small for a requested allocation, causing OOM despite
"enough" free memory in total. → M03, M06

**Fused kernel** — Several operations combined in one GPU kernel so intermediate results never round-trip through
VRAM. → M08

## G

**GEMM / GEMV** — General matrix-matrix / matrix-vector multiply. Prefill is GEMM-heavy (compute-bound);
single-stream decode is GEMV-like (bandwidth-bound). → M13

**GGUF** — The single-file model format of llama.cpp: metadata (architecture, tokenizer, chat template) plus
tensors in many quantization types. → M05, M09

**GPTQ** — Post-training weight quantization that quantizes columns one at a time and uses second-order (Hessian)
information to compensate the error in the remaining columns. → M05

**GQA (Grouped-Query Attention)** — Several query heads share one key/value head; shrinks the KV cache by
`heads / kv_heads`. → M02, M07

**Greedy decoding** — Always choosing the highest-probability token. Deterministic. → M01

**Group size** — Number of weights sharing a scale in per-group quantization (e.g. 128 in GPTQ, 32 in Q4_0). → M05

## H

**Head dimension (head_dim)** — Size of each attention head's Q/K/V vectors (commonly 64 or 128). → M02

**Hessian (in GPTQ)** — Matrix of second derivatives of the layer's reconstruction error, `H = 2XXᵀ` from
calibration activations (X is d×n, as in the paper; the lessons write `2XᵀX` with X as n×d, which is the same matrix); tells GPTQ which errors matter. → M05

**HQQ (Half-Quadratic Quantization)** — Calibration-free weight quantization that optimises scale/zero via a
half-quadratic solver. → M05

**Hybrid (CPU/GPU) inference** — Some layers on GPU, the rest on CPU (llama.cpp `-ngl`). → M09, M16

## I

**imatrix (importance matrix)** — llama.cpp's per-channel activation statistics from calibration text, used to
weight quantization error; essential for low-bit I-quants. → M05

**Inference** — Running a trained model to produce outputs (no weight updates). → M01

**Instruction tuning** — Fine-tuning on (instruction, response) pairs so a model follows requests. → M01, M11

**INT8 / INT4 / INT3 / INT2** — Signed integer formats with 256 / 16 / 8 / 4 levels. → M04

**Inter-token latency (ITL)** — Time between consecutive generated tokens for one request (≈ 1 / decode tok/s). → M08

**I-quants** — llama.cpp quant types (IQ2_XXS…IQ4_XS) using lattice/non-linear codebooks for better quality at low
bits. → M05

## K

**K-quants** — llama.cpp types (Q2_K…Q6_K) using 256-weight super-blocks with quantized per-sub-block scales;
`_S/_M/_L` suffixes mix types across tensors. → M05

**Kernel** — A function executed on the GPU by many threads in parallel. → M03

**Kernel launch overhead** — CPU-side cost (~5–20 µs) of launching a kernel; dominates when kernels are tiny
(small-batch decode). → M03, M08

**KL divergence** — Measure of how one probability distribution differs from another; used to compare a quantized
model's next-token distribution with the baseline. → M12

**KV cache** — Stored keys and values of all previous tokens for every layer, so each decode step computes K/V
only for the new token. Size: `2 × layers × tokens × kv_heads × head_dim × bytes × batch`. → M07

**KV heads (num_key_value_heads)** — Number of distinct key/value heads; equals attention heads for MHA, 1 for
MQA, in between for GQA. → M02

## L

**Latency** — Time to complete one request (or to the first token: TTFT). → M08, M13

**LayerNorm** — Normalisation subtracting the mean and dividing by the standard deviation of each token's vector,
with learned scale and bias. → M02

**llama.cpp** — C/C++ inference engine for GGUF models on CPU, CUDA, Metal, Vulkan, ROCm and more. → M09

**LLM.int8()** — bitsandbytes 8-bit method that keeps outlier feature columns in FP16 and the rest in INT8. → M05

**Logits** — Raw, unnormalised scores the model outputs for every vocabulary token; softmax turns them into
probabilities. → M01

**LoRA (Low-Rank Adaptation)** — Fine-tuning by learning a low-rank update `ΔW = B·A` (rank r) for frozen weight
matrices. → M11

## M

**Mantissa (significand)** — The fraction bits of a float; determines precision. → M04

**Memory-bound** — Performance limited by memory bandwidth rather than arithmetic. → M13

**MHA / MQA** — Multi-Head Attention (every head has its own K/V) / Multi-Query Attention (all heads share one K/V).
→ M02

**MLA (Multi-head Latent Attention)** — DeepSeek's attention that caches one compressed latent vector per token
instead of full K/V, cutting KV memory dramatically. → M07

**MLX** — Apple's array framework for Apple Silicon, with `mlx-lm` for LLM inference and quantization. → M09

**MoE (Mixture of Experts)** — Layers with many expert MLPs of which only a few run per token: total parameters
(memory) ≫ active parameters (compute). → M06, M14

**MTP (Multi-Token Prediction)** — Training extra heads to predict several future tokens; can serve as a built-in
draft for speculative decoding. → M08

## N

**NCCL** — NVIDIA's collective communication library (all-reduce, all-gather) used for multi-GPU inference. → M14

**NF4 (4-bit NormalFloat)** — 4-bit data type whose 16 levels are quantiles of a normal distribution, matching the
typical distribution of weights. → M05

**Nsight Systems / Nsight Compute** — NVIDIA profilers: whole-application timeline / single-kernel deep analysis.
→ M13

**NVLink** — High-bandwidth GPU-to-GPU interconnect (hundreds of GB/s), far faster than PCIe. → M14

## O

**Offloading** — Keeping part of the model (or KV cache) in CPU RAM or on disk and moving it as needed. Saves VRAM
at a large speed cost. → M03, M10

**Ollama** — Local model manager and server built around llama.cpp-derived inference, with a simple REST API. → M09

**Online softmax** — Computing softmax incrementally over tiles with a running max and sum; the trick behind
FlashAttention. → M08

**OOM** — Out-of-memory error. → M06

**Outlier** — A weight or activation value much larger than its neighbours; outliers stretch quantization ranges and
cause most quantization error. → M05

## P

**PagedAttention** — vLLM's KV-cache management storing each sequence's cache in fixed-size blocks (like OS pages)
with a block table, nearly eliminating fragmentation. → M07, M08

**Parameters (weights)** — The learned numbers of the model. "7B" = 7 billion parameters. → M01

**PCIe** — The bus connecting GPU and CPU (Gen4 x16 ≈ 32 GB/s per direction). → M03

**Per-tensor / per-channel / per-group** — Granularity of quantization scales: one per tensor, per output row,
or per block of `g` weights. → M05

**Perplexity (PPL)** — `exp(cross-entropy)`; "how many tokens the model is choosing between" on average. Lower is
better; only comparable with the same tokenizer and text. → M12

**Pinned memory** — Page-locked host memory enabling faster, asynchronous CPU↔GPU transfers. → M03

**Pipeline parallelism** — Splitting layers across GPUs in sequence. → M14

**Prefill** — Processing the whole prompt in one forward pass to build the KV cache and produce the first token.
Compute-bound for long prompts. → M02, M07

**Prefix caching** — Reusing the KV cache of a shared prompt prefix (system prompt, documents) across requests.
→ M07, M08

**Pretraining** — Training on huge unlabeled text with next-token prediction. → M01

**PTQ (Post-Training Quantization)** — Quantizing a trained model without further training. → M05

## Q

**Q / K / V** — Query, Key, Value projections of each token in attention. → M02

**Q4_0, Q4_K_M, Q8_0 …** — llama.cpp quantization types; see *K-quants*. → M05

**QAT (Quantization-Aware Training)** — Training with simulated quantization so the model learns to tolerate it.
→ M05

**QLoRA** — LoRA training on top of a frozen NF4-quantized base model. → M11

**Quantization** — Representing values with fewer bits by mapping them onto a small set of levels via a scale (and
zero-point). → M05

**Quantization error** — Difference between original and dequantized values. → M04, M05

## R

**Rank (LoRA)** — Inner dimension r of the low-rank update; controls adapter capacity and size. → M11

**Repetition penalty** — Sampling adjustment that lowers logits of tokens already generated. → M01

**Residual connection** — Adding a sub-layer's input to its output (`x + f(x)`), letting signals and gradients pass
through deep networks. → M02

**RMSNorm** — Normalisation dividing by the root-mean-square of the vector (no mean subtraction, no bias); cheaper
than LayerNorm. Used by Llama/Qwen/Mistral. → M02

**Roofline model** — Plot of attainable FLOPS vs arithmetic intensity, bounded by peak compute and peak bandwidth.
→ M13

**RoPE (Rotary Position Embedding)** — Encodes position by rotating pairs of Q/K dimensions by position-dependent
angles, so attention scores depend on relative distance. → M02

**Rounding** — Mapping a value to a representable one: round-to-nearest-even (default), stochastic rounding. → M04

## S

**Safetensors** — Safe, memory-mappable tensor file format (no arbitrary code execution, unlike pickle `.bin`).
→ M10

**Sampling** — Choosing the next token randomly from the (adjusted) probability distribution. → M01

**Scale / zero-point** — Quantization parameters: `x ≈ scale × (q − zero_point)`. → M05

**SDPA** — PyTorch's `scaled_dot_product_attention`, which dispatches to FlashAttention, memory-efficient or math
kernels. → M08

**SentencePiece** — Tokenizer library that treats text as raw Unicode (spaces included), implementing BPE and
Unigram. → M01

**Sharding** — Splitting a checkpoint or model across files or devices. → M10, M14

**SM (Streaming Multiprocessor)** — The GPU's building block containing CUDA cores, tensor cores, registers and
shared memory. → M03

**Sliding-window attention** — Each token attends only to the last W tokens, capping KV cache at W per layer. → M07

**Softmax** — `softmax(z)_i = e^{z_i} / Σ_j e^{z_j}`; converts logits to probabilities. → M01

**Speculative decoding** — A cheap draft proposes several tokens; the big model verifies them in one pass,
accepting the longest correct prefix. Output distribution is unchanged. → M08

**Static / dynamic cache** — Pre-allocated fixed-size KV cache (enables CUDA graphs / torch.compile) vs one that
grows each step. → M07

**Static quantization** — Activation scales fixed in advance from calibration data. → M05

**Stop token / stop sequence** — Token or string that ends generation. → M01

**SwiGLU** — Gated MLP: `down(SiLU(gate(x)) ⊙ up(x))`. Used by Llama/Qwen/Mistral. → M02

**Symmetric quantization** — Zero-point fixed at 0; range `[−α, α]`. → M05

## T

**Temperature** — Divides logits before softmax: <1 sharpens, >1 flattens the distribution. → M01

**Tensor** — Multi-dimensional array (scalar, vector, matrix, …). → M01

**Tensor core** — Specialised matrix-multiply unit in NVIDIA GPUs (FP16/BF16/TF32/INT8/FP8/FP4 depending on
generation); provides most of the GPU's FLOPS. → M03

**Tensor parallelism** — Splitting individual weight matrices across GPUs, with all-reduce communication each
layer. → M14

**TF32** — NVIDIA tensor-core format with FP32 range and 10-bit mantissa, used for FP32 matmuls on Ampere+. → M04

**Throughput** — Total tokens per second across all requests. → M08, M13

**Token / token ID** — A unit of text from the tokenizer's vocabulary, and its integer index. → M01

**Tokenizer** — Converts text ↔ token IDs. → M01

**Top-k / top-p (nucleus) sampling** — Restrict sampling to the k most likely tokens / to the smallest set whose
probabilities sum to p. → M01

**torch.compile** — PyTorch's JIT compiler that fuses operations into optimised kernels (Triton). → M08

**Transformer** — Architecture of stacked attention + MLP blocks with residual connections and normalisation. → M02

**trust_remote_code** — Transformers flag allowing a repo's Python code to run on your machine; review it and pin
the revision first. → M10

**TTFT (Time To First Token)** — Latency from request to first generated token (≈ queueing + prefill). → M08

## U–Z

**Unified memory** — CPU and GPU share one physical memory pool (Apple Silicon); also CUDA "managed memory". → M03

**VRAM** — The GPU's dedicated memory. → M03, M06

**vLLM** — High-throughput serving engine (PagedAttention, continuous batching, OpenAI-compatible API). → M09

**Vocabulary** — Set of all tokens a tokenizer can produce (e.g. 151,936 for Qwen2.5). → M01

**Warp** — Group of 32 GPU threads executing in lockstep. → M03

**WDDM / TCC** — Windows GPU driver modes: WDDM shares the GPU with the display (and can spill VRAM to system
RAM); TCC is compute-only (datacenter/workstation cards). → M03

**Weight-only quantization** — Only weights are quantized; activations stay in 16-bit and weights are dequantized
inside the matmul kernel (GPTQ, AWQ, GGUF, NF4). → M05

**WordPiece** — Tokenizer algorithm (BERT) choosing merges by likelihood gain instead of raw frequency. → M01

**Zero-point** — Integer offset in asymmetric quantization that represents real zero. → M05

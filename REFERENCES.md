# Core references

The papers and official documentation the course relies on most. Each lesson has its own References section with
lesson-specific sources.

## Foundations (M01–M02)
- Vaswani et al., *Attention Is All You Need* (2017) — https://arxiv.org/abs/1706.03762
- Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units* (BPE) — https://arxiv.org/abs/1508.07909
- Kudo & Richardson, *SentencePiece* — https://arxiv.org/abs/1808.06226
- Brown et al., *Language Models are Few-Shot Learners* (GPT-3) — https://arxiv.org/abs/2005.14165
- Touvron et al., *LLaMA* — https://arxiv.org/abs/2302.13971
- Su et al., *RoFormer: Rotary Position Embedding* — https://arxiv.org/abs/2104.09864
- Peng et al., *YaRN: Efficient Context Window Extension* — https://arxiv.org/abs/2309.00071
- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA) — https://arxiv.org/abs/1911.02150
- Ainslie et al., *GQA* — https://arxiv.org/abs/2305.13245
- Shazeer, *GLU Variants Improve Transformer* (SwiGLU) — https://arxiv.org/abs/2002.05202
- Zhang & Sennrich, *Root Mean Square Layer Normalization* — https://arxiv.org/abs/1910.07467

## Hardware and numerics (M03–M04, M13)
- NVIDIA, *CUDA C++ Programming Guide* — https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- PyTorch, *CUDA semantics* (allocator, streams) — https://pytorch.org/docs/stable/notes/cuda.html
- Williams, Waterman & Patterson, *Roofline* (CACM 2009) — https://doi.org/10.1145/1498765.1498785
- Micikevicius et al., *Mixed Precision Training* — https://arxiv.org/abs/1710.03740
- Micikevicius et al., *FP8 Formats for Deep Learning* — https://arxiv.org/abs/2209.05433

## Quantization (M05)
- Dettmers et al., *LLM.int8()* — https://arxiv.org/abs/2208.07339
- Frantar et al., *GPTQ* — https://arxiv.org/abs/2210.17323
- Lin et al., *AWQ* — https://arxiv.org/abs/2306.00978
- Xiao et al., *SmoothQuant* — https://arxiv.org/abs/2211.10438
- Dettmers et al., *QLoRA* (NF4, double quantization) — https://arxiv.org/abs/2305.14314
- Dutta et al., *Accuracy is Not All You Need* (flips / KL under quantization) — https://arxiv.org/abs/2407.09141
- llama.cpp quantization tool and type descriptions — https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize

## KV cache and attention optimisation (M07–M08)
- Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention* (vLLM) — https://arxiv.org/abs/2309.06180
- Dao et al., *FlashAttention* — https://arxiv.org/abs/2205.14135
- Dao, *FlashAttention-2* — https://arxiv.org/abs/2307.08691
- Shah et al., *FlashAttention-3* — https://arxiv.org/abs/2407.08608
- Xiao et al., *Efficient Streaming Language Models with Attention Sinks* — https://arxiv.org/abs/2309.17453
- Zhang et al., *H2O: Heavy-Hitter Oracle* — https://arxiv.org/abs/2306.14048
- DeepSeek-AI, *DeepSeek-V2* (Multi-head Latent Attention) — https://arxiv.org/abs/2405.04434
- DeepSeek-AI, *DeepSeek-V3 Technical Report* (MTP) — https://arxiv.org/abs/2412.19437
- Yu et al., *Orca* (iteration-level scheduling, OSDI '22) — https://www.usenix.org/conference/osdi22/presentation/yu
- Agrawal et al., *SARATHI* (chunked prefill) — https://arxiv.org/abs/2308.16369
- Zhong et al., *DistServe* (disaggregated prefill/decode) — https://arxiv.org/abs/2401.09670
- Leviathan et al., *Fast Inference via Speculative Decoding* — https://arxiv.org/abs/2211.17192
- Chen et al., *Accelerating LLM Decoding with Speculative Sampling* — https://arxiv.org/abs/2302.01318

## Distributed inference (M14)
- Shoeybi et al., *Megatron-LM* (tensor parallelism) — https://arxiv.org/abs/1909.08053

## Fine-tuning (M11)
- Hu et al., *LoRA* — https://arxiv.org/abs/2106.09685
- Hugging Face PEFT docs — https://huggingface.co/docs/peft

## Evaluation (M12)
- Hendrycks et al., *MMLU* — https://arxiv.org/abs/2009.03300
- Cobbe et al., *GSM8K* — https://arxiv.org/abs/2110.14168
- Zhou et al., *IFEval* — https://arxiv.org/abs/2311.07911
- Zheng et al., *Judging LLM-as-a-Judge* — https://arxiv.org/abs/2306.05685
- EleutherAI lm-evaluation-harness — https://github.com/EleutherAI/lm-evaluation-harness

## Runtimes (M09–M10, M15)
- Hugging Face Transformers — https://huggingface.co/docs/transformers
- llama.cpp — https://github.com/ggml-org/llama.cpp
- Ollama — https://github.com/ollama/ollama
- vLLM — https://docs.vllm.ai
- SGLang — https://github.com/sgl-project/sglang
- MLX / mlx-lm — https://github.com/ml-explore/mlx , https://github.com/ml-explore/mlx-lm
- Safetensors — https://huggingface.co/docs/safetensors

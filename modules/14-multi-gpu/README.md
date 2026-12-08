# Module 14 — Multi-GPU & distributed inference

Effort: 6–8 h · Level 4 (Expert) · Depends on: M13 (and M03, M06, M07)

When does a second GPU make a local LLM faster, when does it only make it *fit*, and when does it make it
*slower*? This module answers with arithmetic, a simulation you can run on any laptop, and the exact commands for
llama.cpp, vLLM and Transformers on real multi-GPU machines.

## Learning objectives

- Explain data, tensor, pipeline, expert and context parallelism, and which problem (capacity, latency,
  throughput) each one solves.
- Derive Megatron's column/row split and its two all-reduces per layer; compute the bytes per token per layer.
- Describe PCIe, P2P, NVLink/NVSwitch and network fabrics; read `nvidia-smi topo -m`; know what NCCL does.
- Use the α–β (latency–bandwidth) model to predict collective cost and explain why decode-time TP is latency-bound.
- Plan per-GPU VRAM (split vs replicated terms, per-GPU overhead, KV-head replication) and max context.
- Implement tensor parallelism by hand and prove it numerically equal to the single-device block.

## Lessons

| # | Lesson | What you run |
|---|---|---|
| 14.1 | [Parallelism strategies](01-parallelism-strategies.md) | `multi_gpu_plan.py` scenarios |
| 14.2 | [Interconnects, NCCL & topology](02-interconnects-nccl-topology.md) | collective latency/bandwidth fit from `tp_sim.py` |
| 14.3 | [Multi-GPU planning](03-multi-gpu-planning.md) | `multi_gpu_plan.py` + context sweep |
| 14.4 | [Lab: tensor parallelism](04-lab-tensor-parallelism.md) | `tp_sim.py` at TP=2 and TP=4 |

## Prerequisites

Lessons 3.2–3.5 (memory bandwidth, PCIe, why decode is bandwidth-bound), 6.1–6.4 (VRAM model), 7.2 (KV memory), 13.1
(roofline). Comfort with matrix multiplication shapes.

## Track notes

| Track | What works |
|---|---|
| NVIDIA Linux / WSL2, 2+ GPUs | everything, including the 🔒 commands (vLLM TP/PP/DP/EP, NCCL, nccl-tests, `nvidia-smi topo`) |
| NVIDIA Windows (native) | the simulation and planner; llama.cpp `-sm layer/row/tensor` with real GPUs (no NCCL needed). NCCL is unavailable, `nvidia-smi topo` is not in the Windows `nvidia-smi`, and in torch 2.8.0+cu128 for Windows the `gloo` backend cannot create a device (observed on the reference machine), so `tp_sim.py` falls back to its own ring all-reduce |
| Apple Silicon / CPU-only | simulation and planner; for "more memory" the analogue is a second machine via llama.cpp's RPC backend |

## How to run the code

All scripts run on CPU in seconds, need no model download, and do not need the GPU lock:

```bash
# from the course root, with the course venv
python modules/14-multi-gpu/code/tp_sim.py                              # TP=2, Qwen2.5-0.5B block shapes
python modules/14-multi-gpu/code/tp_sim.py --tp 4 --config llama-toy
python modules/14-multi-gpu/code/tp_sim.py --tp 4 --config gqa-replicate-toy --no-save
python modules/14-multi-gpu/code/multi_gpu_plan.py                      # worked scenarios
python modules/14-multi-gpu/code/multi_gpu_plan.py --model Llama-3.1-70B --format q4_k_m --gpus 2 --vram 24 \
       --mem-bw 936 --link pcie4x16 --context 32768 --kv-dtype q8_0
```

| File | Purpose |
|---|---|
| `code/tp_sim.py` | Megatron TP of one GQA + SwiGLU block over CPU processes; gloo or hand-written ring all-reduce; checks numerical equality, counts bytes, times collectives; logs to `results/m14_tp_sim.jsonl` |
| `code/multi_gpu_plan.py` | per-GPU VRAM for TP/PP and a decode-speed model with interconnect presets (assumptions, overridable with `--alpha-us`) built on `llmlab.vram` |

No extra packages beyond the course venv.

## Key results on the reference machine

- TP=2 block vs single device: max |error| **2.4e-6 (FP32)**, **3.8e-15 (FP64)**; 2 all-reduces per block; bytes sent
  per rank equal the ring formula exactly (917,504 B for a 128-token prefill, 7,168 B for one decode token).
- Hand-written ring all-reduce between processes: ~0.8–1.1 ms fixed cost at TP=2, ~2.9 ms at TP=4 — latency-bound
  below ~1 MiB, the same regime as decode-time TP on real GPUs.
- Planner: Llama-3.1-70B Q4_K_M on 2 × 24 GiB fits at ~22 GiB per GPU (8K context); TP bound ≈ 36 tok/s vs ≈ 21 tok/s
  for layer split; Qwen2.5-0.5B over a slow link gets *slower* with TP (118 vs 185 tok/s, theoretical).

## Checkpoint

Without notes, you can:

1. Given a model's `config.json`, list valid TP degrees and say when KV heads get replicated.
2. Compute the TP all-reduce bytes per token per layer and the total communication time per token for a given link.
3. Explain why llama.cpp's default `-sm layer` lets a 70B model fit on two GPUs but does not double a single chat's
   speed, and why `--tensor-parallel-size 2` in vLLM can.
4. Plan per-GPU VRAM and max context for a 2-GPU deployment with FP16 and q8_0 KV, including per-GPU overhead.
5. Decide whether a second GPU should be a TP partner or a data-parallel replica for a given workload.

## References

- Shoeybi et al., *Megatron-LM*, 2019. https://arxiv.org/abs/1909.08053
- Narayanan et al., *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*, 2021. https://arxiv.org/abs/2104.04473
- Huang et al., *GPipe*, 2019. https://arxiv.org/abs/1811.06965
- Pope et al., *Efficiently Scaling Transformer Inference*, 2022. https://arxiv.org/abs/2211.05102
- NVIDIA NCCL User Guide. https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html
- NVIDIA nccl-tests. https://github.com/NVIDIA/nccl-tests
- vLLM docs, *Parallelism and Scaling*. https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html
- llama.cpp server README. https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md

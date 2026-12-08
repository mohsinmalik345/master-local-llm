#!/usr/bin/env bash
# Lesson 9.3 -- 🔒 Requires: Linux or WSL2 Ubuntu, NVIDIA GPU with compute capability >= 7.5, Python 3.11-3.14.
# NOT executed on the reference machine (vLLM does not support native Windows). Written from the vLLM
# installation and engine-args docs (docs.vllm.ai, stable = v0.34.x, read 2026-12-04). Run line by line.
set -euo pipefail

# 0. Inside WSL2: the Windows NVIDIA driver provides CUDA to WSL; do NOT install a Linux display driver.
nvidia-smi                                   # must list your GPU

# 1. Isolated environment (uv is the installer the vLLM docs recommend)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 --seed ~/vllm-env
source ~/vllm-env/bin/activate
uv pip install vllm --torch-backend=auto     # picks the torch wheel matching your driver's CUDA
python -c "import vllm; print(vllm.__version__)"

# 2. Serve the course model with an OpenAI-compatible API on :8000.
#    6 GiB laptop GPU settings: cap the context and the memory fraction so the CUDA context, the Windows
#    desktop (WDDM) and vLLM's activation/CUDA-graph buffers still fit.
vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.70 \
  --max-num-seqs 32 \
  --generation-config vllm \
  --port 8000 &
# --generation-config vllm : ignore the model's generation_config.json sampling defaults (Qwen ships
#                            temperature 0.7 / top_p 0.8 / top_k 20 / repetition_penalty 1.1) and use vLLM's.

# 3. Wait for readiness, then talk to it
until curl -sf http://localhost:8000/health; do sleep 2; done
curl -s http://localhost:8000/v1/models
curl -s http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "Qwen/Qwen2.5-0.5B-Instruct",
  "messages": [{"role":"system","content":"You are a concise assistant."},
               {"role":"user","content":"Explain in two sentences what a KV cache is."}],
  "max_tokens": 64, "temperature": 0}'
curl -s http://localhost:8000/metrics | grep -E "^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc)"

# 4. From Windows, WSL2 forwards localhost: run the course benchmark against it
#    ~/llm-lab/venv/Scripts/python projects/p5-inference-benchmark/bench.py --backends vllm --vllm-url http://localhost:8000

# 5. Built-in load generator (vLLM's own benchmark client)
vllm bench serve --model Qwen/Qwen2.5-0.5B-Instruct --dataset-name random \
  --random-input-len 256 --random-output-len 128 --num-prompts 200 --request-rate 8

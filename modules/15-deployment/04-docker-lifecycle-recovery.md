# Lesson 15.4 — Docker, lifecycle & recovery

> **Track notes:** Docker with GPUs needs Linux + NVIDIA Container Toolkit, or Windows Docker Desktop with the WSL2
> backend (GPU support via WSL2). Apple: Docker containers cannot use the Metal GPU — run llama-server natively.
> 🔒 Nothing in this lesson was run on the reference machine (Docker Desktop is stopped). **Prerequisites:** 15.1–15.3.
> **Effort:** 2 h.

## 1. Learning objectives

1. Containerise an LLM service with GPU access, model volumes and pinned versions.
2. Manage the model lifecycle: load, warm-up, readiness, unload, versioning.
3. Shut down gracefully (drain streams) and recover from failures (restart policies, CUDA OOM).

## 2. Conceptual explanation

A container packages the runtime (Python, CUDA user-space libraries, server binary) so the same image runs anywhere.
The **NVIDIA Container Toolkit** injects the host driver and devices into containers (`--gpus all` or a Compose
`deploy.resources.reservations.devices` entry). The container brings CUDA *runtime* libraries; the host supplies the
*driver*, which must be new enough for that CUDA version.

**Model weights do not belong in the image.** They are GBs, change independently, and would make every rebuild slow.
Mount them as a **volume** (read-only), and identify them by file hash or Hugging Face revision.

**Lifecycle.** Start → load weights → warm-up (first kernels, CUDA graphs, allocator) → ready → serve → drain → unload.
Readiness turns on only after warm-up (P7's Transformers backend runs a 2-token `generate()` before `/ready` returns 200).

## 3. Internal mechanics

P7's `docker-compose.yml`: `llama` (llama.cpp CUDA server image, model volume, healthcheck on `/health`, GPU
reservation), `api` (the gateway, `depends_on: service_healthy`, `stop_grace_period: 40s`), `prometheus`.

**Graceful shutdown.** Docker sends SIGTERM, waits `stop_grace_period`, then SIGKILL. Uvicorn stops accepting
connections (new clients get connection refused) and waits up to `timeout_graceful_shutdown` (P7 sets it to
`P7_DRAIN_TIMEOUT_S`) for open responses; P7's lifespan then sets `draining` (a safety net: `/ready` and any request
that still arrives get 503), waits for anything left, and closes the backend. Grace period must exceed the drain
timeout, or streams are cut.

**Failure recovery.** `restart: unless-stopped` restarts crashed containers. CUDA out-of-memory inside a request should
not crash the process: P7 catches `torch.cuda.OutOfMemoryError`, calls `torch.cuda.empty_cache()`, and returns 503 so
the client retries (often onto a replica). Persistent OOM means the configuration is wrong (context × slots too large):
fix it with Module 6 arithmetic, not retries. A *stuck* process (driver hang) is caught by liveness probes.

**Reproducibility.** Pin image tags *and* digests (`image@sha256:…`), Python dependencies (`requirements.txt` with
`==`), llama.cpp build number, model revision/hash, and record them in metrics/logs.

## 4. Mathematics

Restart cost = container start + weight load + warm-up. **Worked example:** 4.9 GB GGUF from NVMe at ~2 GB/s ≈ 2.5 s;
from a network volume at 200 MB/s ≈ 25 s; plus warm-up ~1–5 s. Rolling restarts of N replicas with one down at a time
lose 1/N of capacity for that window — size headroom accordingly.

Drain budget: longest expected stream = `max_tokens / decode_rate`; 1,024 tokens at 30 tok/s ≈ 34 s → drain timeout
≥ 35 s, grace period ≥ 40 s (P7's compose values).

## 5. Practical implementation

```bash
# 🔒 not yet run on the reference machine
cd projects/p7-local-llm-api
mkdir models && cp ~/llm-lab/models/gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf models/
P7_API_KEYS=change-me docker compose up -d --build
curl localhost:8000/ready
docker compose stop api        # SIGTERM → drain → exit
```

Test the GPU path first: `docker run --rm --gpus all nvidia/cuda:<tag>-base nvidia-smi` (pick a current tag).
On Windows: enable the WSL2 backend in Docker Desktop and install a current NVIDIA Windows driver (it provides WSL2
GPU support).

## 6. Performance implications

Containers add negligible runtime overhead on GPU inference (same driver, direct device access). Cold start is
dominated by weight loading — keep models on fast local disks; llama.cpp memory-maps GGUF files, so the OS page cache
makes a second start much faster.

## 7. Experiments

1. Measure cold vs warm start time (container start → `/ready` 200) twice in a row.
2. Start a 500-token stream, run `docker compose stop api`, and confirm the stream finishes and new requests get 503
   or connection refused.

## 8. Common mistakes

- Baking weights into images; using `:latest` tags.
- Readiness before warm-up; grace period shorter than drain timeout.
- Restart loops hiding a deterministic OOM.
- Container CUDA version newer than the host driver supports.

## 9. Best practices

- One model version per deployment name; roll out new versions side by side, shift traffic, keep the old one for rollback.
- Read-only model volumes, non-root user (P7's Dockerfile uses `USER nobody`).
- Record image digest, llama.cpp build, model hash in logs/metrics.

## 10. Knowledge checks

1. Why mount weights as a volume?
2. Drain timeout for `max_tokens` 2,048 at 40 tok/s?
3. What should happen on CUDA OOM during a request?

<details><summary>Answers</summary>

1. Images stay small and rebuildable; weights are versioned and cached independently.
2. ≈ 51 s → drain ~55 s, grace ~60 s.
3. Free cached memory, return 503 (retryable), log it; fix configuration if it repeats.

</details>

## References

- NVIDIA Container Toolkit. https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html
- Docker Compose GPU support. https://docs.docker.com/compose/how-tos/gpu-support/
- Docker Desktop GPU support (WSL2). https://docs.docker.com/desktop/features/gpu/
- Uvicorn settings (`timeout_graceful_shutdown`). https://www.uvicorn.org/settings/
- llama.cpp Docker docs. https://github.com/ggml-org/llama.cpp/blob/master/docs/docker.md

# Lesson 14.3 — Multi-GPU planning

> **Track notes:** All calculations run on CPU anywhere (`code/multi_gpu_plan.py`, `llmlab.vram`). Launch commands for
> two or more GPUs are marked 🔒 (Linux/WSL2 for vLLM and Transformers TP; llama.cpp layer/row split also works on
> native Windows). Apple Silicon and CPU-only learners: the same arithmetic tells you when a model needs a *second
> machine* (llama.cpp RPC) instead of a second GPU. **Prerequisites:** 14.1, 14.2, 6.1–6.4, 7.2. **Effort:** 2 h.

## 1. Learning objectives

1. Write the per-GPU VRAM equation for tensor-parallel (TP), pipeline/layer-split (PP) and data-parallel (DP)
   deployments, including what is **split**, what is **replicated**, and what overhead appears **per GPU**.
2. Compute the maximum context a multi-GPU configuration can hold, with FP16 and quantized KV cache.
3. Plan uneven splits for mismatched GPUs with llama.cpp `--tensor-split`, and pick `--main-gpu`.
4. Decide, with numbers, when splitting **helps** and when it makes inference **slower** — and when a smaller
   quantization on one GPU beats a bigger one on two.
5. Translate a plan into exact commands for llama.cpp, vLLM and Transformers.

## 2. Conceptual explanation

### 2.1 What gets split, what gets copied

Every multi-GPU plan starts with an inventory of the memory terms from Module 6 and a decision for each: split it,
or replicate it.

| Memory term | DP (replicas) | TP (degree t) | PP / layer split (p stages) |
|---|---|---|---|
| Linear-layer weights | full copy per replica | 1/t each | the layers of that stage |
| Embedding + LM head | full copy | vocab-parallel: 1/t each (vLLM) | input embedding on first stage (llama.cpp keeps it in host RAM), LM head on the last |
| Norm weights, small biases | copy | copy (negligible) | per stage |
| KV cache | per replica, for its own requests | split by KV head; **replicated** once t > `kv_heads` | the layers of that stage |
| Activations / scratch buffers | per replica | per GPU, roughly full-size (each GPU sees all tokens) | per stage |
| CUDA context + libraries | per GPU | per GPU | per GPU |
| Communication buffers (NCCL) | none | per GPU (tens to hundreds of MiB) | small |

Two consequences are easy to forget:

1. **Overhead does not split.** Each GPU pays its own CUDA context, cuBLAS workspace and allocator slack — around
   0.3–1.0 GiB (Module 6 calibrates it). Two 24 GiB cards are not 48 GiB of model space; they are about 46.
2. **Activations do not shrink much under TP.** Every GPU processes every token, so the residual-stream buffers and
   the prefill scratch space are about the same size on each GPU. Only the split dimensions (heads, intermediate
   columns) shrink.

### 2.2 When splitting helps

Splitting helps when **at least one** of these is true:

- **The model does not fit** in one GPU at the quality you need (the most common reason locally).
- **The model is large and the link is fast**, so TP cuts per-token latency substantially (14.1 §4.3).
- **You need more concurrent users** and the model fits: use DP replicas (no communication at all).
- **You need a longer context** than one GPU's leftover VRAM can hold: splitting the KV cache across GPUs (TP or
  layer split) gives each sequence more room.

### 2.3 When splitting hurts

Splitting makes inference slower when:

- **The model already fits** and the link is PCIe without P2P: TP's per-layer latency (hundreds of µs per token)
  can exceed the bandwidth time it saves. The planner showed Qwen2.5-0.5B dropping from 185 to 118 tok/s.
- **The GPUs are mismatched** and you use TP: each all-reduce waits for the slowest GPU.
- **You split onto system RAM**, not another GPU. Offloading layers to CPU makes every token pay the CPU's memory
  bandwidth (~50–100 GB/s on desktops) for those layers. That is a different trade-off (lesson 10.3, profile F in
  16.2), not multi-GPU.
- **Single-stream with layer split:** never faster than one GPU of the same kind (stages run in turn), slightly
  slower in practice because of the extra hop and launch overheads.

### 2.4 The alternative you should always price

Before buying or using a second GPU, price the **one-GPU alternative**: a smaller quantization (Q3_K_M instead of
Q4_K_M), a quantized KV cache (q8_0 halves KV memory with small quality cost), a shorter context, or a smaller model.
Module 16 shows the evidence that, at matched memory, a larger model at ~4-bit usually beats a smaller model at
16-bit — but below ~3 bits quality falls quickly. The planner gives you the numbers to compare both options honestly.

## 3. Internal mechanics

### 3.1 How llama.cpp distributes a model

From `llama-server --help` (build b12952, reference machine):

```
-sm,   --split-mode {none,layer,row,tensor}
         - none: use one GPU only
         - layer (default): split layers and KV across GPUs (pipelined)
         - row: split weight across GPUs by rows (parallelized)
         - tensor: split weights and KV across GPUs (parallelized, EXPERIMENTAL)
-ts,   --tensor-split N0,N1,N2,...   fraction of the model to offload to each GPU, e.g. 3,1
-mg,   --main-gpu INDEX              the GPU to use for the model (with split-mode = none), or for
                                     intermediate results and KV (with split-mode = row) (default: 0)
-ngl,  --gpu-layers N                max. number of layers to store in VRAM: a number, 'auto', or 'all' (default: auto)
-fit,  --fit [on|off]                adjust unset arguments to fit in device memory (default: on)
-dev,  --device <dev1,dev2,..>       devices to use for offloading; --list-devices to see them
```

- **`layer`** assigns whole layers (and the KV cache of those layers) to GPUs in proportion to `-ts`. Without `-ts`
  llama.cpp splits in proportion to each GPU's free memory. Traffic: one hidden-state vector per GPU boundary per
  token. Works on Windows, needs no NCCL, tolerates mismatched GPUs well.
- **`row`** splits each weight matrix's rows across GPUs (a form of tensor parallelism); the **main GPU** (`-mg`)
  holds the KV cache and intermediate results, so it needs more memory than the others. Historically useful mainly
  with fast links; on PCIe consumer setups it is frequently *slower* than `layer` — benchmark it.
- **`tensor`** (new, experimental in this build) splits both weights and KV across GPUs — closer to vLLM-style TP.
- **`--fit on`** (default in this build) adjusts unset options such as `-ngl` and context so the model fits; set
  them explicitly when you plan.
- The **input embedding** lookup is kept in host memory by llama.cpp (a lookup reads only one row per token, so
  offloading it buys almost nothing); the output layer goes to the last GPU.

### 3.2 How vLLM distributes a model

vLLM's `--tensor-parallel-size t` shards every linear layer Megatron-style plus vocab-parallel embeddings, and
allocates the KV cache *after* loading weights: on each GPU it reserves `--gpu-memory-utilization` (default 0.9) of
total memory, subtracts weights and a profiled activation peak, and turns the rest into PagedAttention KV blocks.
So in vLLM "max context" is not a single number but a **token pool** shared by all running sequences:

```
KV pool tokens ≈ Σ_gpus (0.9·VRAM − weights/t − activation peak − overhead) / (KV bytes per token per GPU)
```

vLLM logs the result at startup (a line reporting the GPU KV cache size in tokens and the maximum concurrency for
the configured `--max-model-len`). `--pipeline-parallel-size` splits layers instead and requires concurrent requests
to keep stages busy.

### 3.3 How Transformers distributes a model

- `device_map="auto" | "balanced" | "balanced_low_0" | "sequential"` (the four strings accepted by the installed
  transformers 5.25.1 `from_pretrained`) places whole modules on devices, optionally capped by
  `max_memory={0: "20GiB", 1: "20GiB", "cpu": "30GiB"}`. Sequential execution: capacity only.
- `tp_plan="auto"` with `torchrun` uses the model's `base_model_tp_plan` (colwise/rowwise per projection) for real
  tensor parallelism over NCCL.

## 4. Mathematics

### 4.1 Per-GPU VRAM

Variables: `W` total weight bytes; `E` one embedding matrix's bytes (`vocab × hidden × bytes per weight`);
`KV(c)` KV bytes for context `c` across all layers; `A` activation/scratch peak; `O` per-GPU overhead;
`t`, `p` degrees; `H_kv` number of KV heads.

```
TP:   M_gpu = W/t + KV(c) · max(1/t, 1/H_kv) + A + O
PP:   M_last = (W − 2E)/p + E + KV(c)/p + A + O        (untied embeddings; heavier last stage holds the LM head)
DP:   M_gpu = W + KV(c_replica) + A + O
```

`multi_gpu_plan.py` implements exactly these (with A from `llmlab.vram.activation_bytes` at a 512-token prefill
chunk, O = 0.8 GiB by default).

### 4.2 Max context per configuration

Solve `M_gpu(c) ≤ VRAM` for `c`. KV per token for Llama-3.1-70B (80 layers, 8 KV heads, head_dim 128, FP16):

```
2 (K and V) × 80 × 8 × 128 × 2 B = 327,680 B = 320 KiB per token
```

With TP=2, each GPU holds 4 KV heads: 160 KiB per token per GPU.

**Worked example — Llama-3.1-70B Q4_K_M on 2 × 24 GiB.** Weights 39.83 GiB → 19.92 GiB per GPU. The planner at 8K
context gives 22.08 GiB per GPU. Each extra 8,192 tokens adds 8,192 × 160 KiB = 1.25 GiB per GPU. Output of a sweep
(computed with `plan()` on the reference machine):

```
kv     context  TP GiB/GPU  PP worst GiB  fits(TP, 24 GiB)
fp16    8192    22.08       22.08         True
fp16   16384    23.33       23.33         True
fp16   24576    24.58       24.58         False
q8_0   16384    22.16       22.16         True
q8_0   32768    23.49       23.49         True
q8_0   49152    24.81       24.81         False
```

So the plan is **~16K context with FP16 KV, ~32K with q8_0 KV**, on two 24 GiB cards. Interpolating: FP16 KV runs out
around 20K, q8_0 around 40K. (For untied-embedding models the TP and PP per-GPU numbers coincide: TP holds half of
both embedding matrices, PP's last stage holds one whole LM head.)

### 4.3 Uneven splits

For GPUs with different memory, choose `-ts` proportional to the memory *available for the model*, not the raw
VRAM, because each GPU loses its own overhead first:

```
share_i = (VRAM_i − O_i) / Σ_j (VRAM_j − O_j)
```

**Worked example — Qwen2.5-32B Q4_K_M, 16K context, on a 24 GiB + 12 GiB pair.** Weights 18.50 GiB, FP16 KV at 16K =
4.00 GiB (64 layers × 8 KV heads × 128 × 2 × 2 B × 16,384). Total model state 22.5 GiB. Available: (24 − 0.8) +
(12 − 0.8) = 34.4 GiB → shares 0.674 / 0.326, i.e. `-ts 2,1` is close (0.667/0.333): GPU0 gets 15.0 + 0.8 = 15.8 GiB,
GPU1 gets 7.5 + 0.8 = 8.3 GiB. Both fit with headroom; with `-ts 1,1` GPU1 would need 12.05 GiB and run out.

### 4.4 Speed: helps or hurts?

Use the time model from 14.1 §4.3. TP helps when

```
(1 − 1/t) · (W_active + KV) / BW_mem   >   2L · [2(t−1)·α + 2(t−1)/t · B·h·b / BW_link]
         (bandwidth time saved)                         (communication added)
```

**Worked example — Llama-3.1-8B BF16 on two RTX 3090-class GPUs over PCIe 4.0 x8 without P2P** (α = 25 µs, β = 10
GB/s): saved = 0.5 × 16.0 GB / 936 GB/s = 8.5 ms; added = 64 × (50 µs + 0.8 µs) = 3.3 ms. TP still helps on paper
(80.6 vs 54.6 tok/s in the planner) — but the model fits one 24 GiB card, so the second card would serve more users
as a **DP replica** (2 × 54.6 = 109 tok/s aggregate) than make one user faster. For Qwen2.5-0.5B with α = 60 µs:
saved 2.6 ms, added 5.8 ms → TP is a net loss.

## 5. Practical implementation

### 5.1 Run the planner

```bash
python modules/14-multi-gpu/code/multi_gpu_plan.py          # built-in scenarios
python modules/14-multi-gpu/code/multi_gpu_plan.py --model Llama-3.1-70B --format q4_k_m \
       --context 32768 --kv-dtype q8_0 --gpus 2 --vram 24 --mem-bw 936 --link pcie4x16
```

Full output of the built-in scenarios on the reference machine:

```
Interconnect presets (GB/s per direction, per-step latency us) -- assumptions: {'pcie3x16': (12.0, 15.0), 'pcie4x8-no-p2p': (10.0, 25.0), 'pcie4x16': (22.0, 10.0), 'pcie5x16': (45.0, 8.0), 'nvlink-3090': (50.0, 5.0), 'nvlink3-a100': (240.0, 3.0), 'nvlink4-h100': (360.0, 3.0)}

## Llama-3.1-70B q4_k_m, context 8192, batch 1, 2 x 24 GiB @ 936 GB/s, link pcie4x16
  weights 39.83 GiB, KV 2.50 GiB (fp16)
  one GPU          :   43.25 GiB  DOES NOT FIT
  TP=2 per GPU     :   22.08 GiB  fits
  PP=2 worst stage :   22.08 GiB  fits
  all-reduce payload 32,768 B per token per layer (2 x 16,384); TP comm 3.319 ms/token
  decode upper bounds (tok/s, aggregate): one GPU    20.6 (if it fit) | TP    36.2 | PP    20.6

## Llama-3.1-70B q4_k_m, context 8192, batch 1, 2 x 24 GiB @ 936 GB/s, link nvlink-3090
  ...
  all-reduce payload 32,768 B per token per layer (2 x 16,384); TP comm 1.652 ms/token
  decode upper bounds (tok/s, aggregate): one GPU    20.6 (if it fit) | TP    38.6 | PP    20.6

## Llama-3.1-8B bf16, context 8192, batch 1, 2 x 24 GiB @ 936 GB/s, link pcie4x8-no-p2p
  weights 14.96 GiB, KV 1.00 GiB (fp16)
  one GPU          :   16.81 GiB  fits
  TP=2 per GPU     :    8.84 GiB  fits
  PP=2 worst stage :    8.84 GiB  fits
  all-reduce payload 16,384 B per token per layer (2 x 8,192); TP comm 3.252 ms/token
  decode upper bounds (tok/s, aggregate): one GPU    54.6 (if it fit) | TP    80.6 | PP    54.6

## Llama-3.1-8B bf16, context 8192, batch 1, 2 x 24 GiB @ 3350 GB/s, link nvlink4-h100
  ...
  all-reduce payload 16,384 B per token per layer (2 x 8,192); TP comm 0.385 ms/token
  decode upper bounds (tok/s, aggregate): one GPU   195.5 (if it fit) | TP   339.8 | PP   195.4

## Qwen2.5-0.5B bf16, context 4096, batch 1, 2 x 6 GiB @ 192 GB/s, link pcie4x8-no-p2p
  weights 0.92 GiB, KV 0.05 GiB (fp16)
  one GPU          :    1.78 GiB  fits
  TP=2 per GPU     :    1.30 GiB  fits
  PP=2 worst stage :    1.43 GiB  fits
  all-reduce payload 3,584 B per token per layer (2 x 1,792); TP comm 2.409 ms/token
  decode upper bounds (tok/s, aggregate): one GPU   184.9 (if it fit) | TP   195.6 | PP   184.0

## Llama-3.1-70B bf16, context 8192, batch 16, 4 x 80 GiB @ 3350 GB/s, link nvlink4-h100
  weights 131.41 GiB, KV 40.00 GiB (fp16)
  one GPU          :  174.03 GiB  DOES NOT FIT
  TP=4 per GPU     :   45.47 GiB  fits
  PP=4 worst stage :   46.45 GiB  fits
  all-reduce payload 524,288 B per token per layer (2 x 262,144); TP comm 3.055 ms/token
  decode upper bounds (tok/s, aggregate): one GPU   291.2 (if it fit) | TP   953.0 | PP   291.2
```

(`...` marks lines identical to the scenario above.) How to read it: memory columns are estimates with calibrated
heuristics for activations and overhead; tok/s columns are **theoretical upper bounds** from the bandwidth-plus-
communication model with *assumed* link parameters. Real engines reach roughly 50–85% of the bandwidth bound
(Module 13). Note the PP number for batch 16 does not include pipelining across sequences: with 16 sequences in
flight a real PP=4 deployment would overlap stages (bubble = 3/19, lesson 14.1) and approach the TP throughput,
minus the bubble.

### 5.2 Turn the plan into commands

🔒 **Requires: two NVIDIA GPUs.** llama.cpp flags verified in b12952 `--help`; vLLM flags from vLLM docs
(unverified-here, vLLM not installed); Transformers kwargs verified in the installed 5.25.1 source.

```bash
# Plan A: 70B Q4_K_M, 2 x 24 GiB, 32K context with q8_0 KV, layer split (works on Windows too)
llama-server -m Llama-3.1-70B-Instruct-Q4_K_M.gguf -ngl all -sm layer -ts 1,1 \
             -c 32768 -ctk q8_0 -ctv q8_0 -fa on --fit off
# Plan B: same model, row split, KV on GPU 0 -- benchmark against plan A before keeping it
llama-server -m Llama-3.1-70B-Instruct-Q4_K_M.gguf -ngl all -sm row -mg 0 -c 16384 -fa on --fit off
# Plan C: mismatched cards (24 GiB + 12 GiB): uneven layer split
llama-server -m Qwen2.5-32B-Instruct-Q4_K_M.gguf -ngl all -sm layer -ts 2,1 -c 16384 -fa on
# Plan D: compare the split choices with llama-bench (-sm and -ts are llama-bench options too)
llama-bench -m Llama-3.1-70B-Instruct-Q4_K_M.gguf -ngl 99 -sm layer,row -p 512 -n 128 -r 3

# vLLM: TP=2 with an AWQ/GPTQ 4-bit 70B, 16K max length, FP8 KV cache
vllm serve <an-int4-70B-repo> --tensor-parallel-size 2 --max-model-len 16384 --kv-cache-dtype fp8
# vLLM: the model fits one GPU -> two replicas instead of TP
vllm serve Qwen/Qwen2.5-7B-Instruct --data-parallel-size 2
```

```python
# Transformers: capacity-only placement with explicit caps (works on Windows; sequential, slow)
from transformers import AutoModelForCausalLM
import torch
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-14B-Instruct", dtype=torch.bfloat16,
                                             device_map="auto", max_memory={0: "22GiB", 1: "22GiB", "cpu": "24GiB"})
print(model.hf_device_map)    # which module landed where
```

### 5.3 What you can verify on one GPU

On the reference machine, `llama-server --list-devices` prints a single device, so every split mode degenerates to
`none`:

```
Available devices:
  CUDA0: NVIDIA RTX 1000 Ada Generation Laptop GPU (6140 MiB, 5083 MiB free)
```

What you *can* rehearse on one GPU is the layer-split bookkeeping, using system RAM as the "second device":
`-ngl 12` puts 12 of Qwen2.5-0.5B's 24 layers (and their KV cache) on the GPU and the rest on the CPU. On the
reference machine this ran (`llama-completion -m qwen2.5-0.5b-instruct-q4_k_m.gguf -ngl 12 -c 4096 -n 4 -p "Hi"
-no-cnv --fit off`, through the GPU lock) and generated at 80.6 tok/s for 4 tokens. This build does not print
per-device buffer sizes at the default log level; add `-v` (or `-lv N`) to see the per-device allocation lines.

## 6. Performance implications

| Configuration (planner, theoretical) | Per-GPU VRAM | Decode bound | Verdict |
|---|---|---|---|
| 70B Q4_K_M, 1 × 24 GiB | 43.3 (doesn't fit) | — | needs Q2_K-class or split |
| 70B Q4_K_M, TP=2 PCIe 4 x16 | 22.1 | 36.2 tok/s | best single-user option |
| 70B Q4_K_M, layer split 2 GPUs | 22.1 | 20.6 tok/s | fits, no speed-up |
| 8B BF16, 1 × 24 GiB | 16.8 | 54.6 tok/s | fits — use a second card as a replica |
| 0.5B BF16, TP=2 slow link | 1.3 | 118 vs 185 tok/s | splitting hurts |

Accuracy: the split itself is numerically neutral (lesson 14.4 measures ~2e-6 max error in FP32). The accuracy
question is the *quantization you chose to make the model fit*: compare "70B at Q4 on two GPUs" against "70B at
Q2_K on one GPU" against "32B at Q4 on one GPU" with the evaluation framework of Module 12.

## 7. Experiments

1. **Context sweep.** For Llama-3.1-70B Q4_K_M on 2 × 24 GiB, sweep context from 8K to 64K with `--kv-dtype fp16`,
   `q8_0`, `q4_0`. Plot per-GPU GiB vs context. *Expect*: straight lines whose slope halves each time KV bytes halve.
2. **TP beyond KV heads.** Model Llama-3.1-70B on 16 GPUs: modify `plan()`'s call with `gpus=16`. Observe that KV per
   GPU stops shrinking (8 KV heads → replication) while weights keep shrinking.
3. **Uneven split.** Compute `-ts` for 24 + 16 + 8 GiB GPUs for Qwen2.5-32B Q4_K_M at 32K. Verify every GPU fits.
4. **One-GPU alternative.** For a single 24 GiB card, find the largest-quality quant of Llama-3.1-70B that fits at 8K
   (try `q3_k_m`, `q2_k`, `iq2_xxs` with `llmlab.vram.estimate`). Write down the trade-off against plan A.

## 8. Common mistakes

- **Adding VRAM sizes.** Two 24 GiB cards ≠ 48 GiB: subtract per-GPU overhead and the non-shrinking activations.
- **Forgetting the main GPU in row mode.** With `-sm row`, GPU `-mg` holds KV and intermediates and fills first.
- **Letting auto-fit hide the plan.** `--fit on` (default) silently changes unset `-ngl`/context to make things fit;
  set them explicitly when comparing configurations.
- **Planning max context without the batch.** In vLLM the KV pool is shared by all concurrent sequences; 8 users at
  16K need the same KV memory as one user at 128K.
- **Splitting onto CPU and calling it multi-GPU.** `device_map="auto"` will happily place layers in RAM; every token
  then pays PCIe or RAM bandwidth for them.

## 9. Best practices

- Plan on paper first (planner), then confirm with the engine's own startup log (llama.cpp buffer sizes, vLLM's KV
  cache token count), then benchmark against a single-GPU baseline.
- Reserve ~10% per GPU for fragmentation and spikes; vLLM's default `--gpu-memory-utilization 0.9` encodes this.
- For mismatched GPUs use layer split with `-ts` computed from available memory, not TP.
- Use quantized KV (q8_0 / FP8) before adding GPUs purely for context length.
- Record the split mode, `-ts`, link type and P2P status in every benchmark result (`llmlab.measure.save_result`
  config dict).

## 10. Knowledge checks

1. Why does activation memory not halve with TP=2?
2. Compute KV bytes per token per GPU for Qwen2.5-32B (64 layers, 8 KV heads, head_dim 128) at TP=4, FP16.
3. Two GPUs, 24 GiB and 16 GiB, each with 0.8 GiB overhead. What `-ts` would you start with?
4. A 7B model fits on one 24 GiB card. You have two cards and 20 users. TP=2 or two replicas? Why?
5. Which GPU fills first with `-sm row -mg 1`?
6. *Exercise:* add a `--max-context` mode to `multi_gpu_plan.py` that binary-searches the largest context that fits
   for TP and PP (reuse the pattern of `llmlab.vram.max_context`).

<details>
<summary>Answers</summary>

1. Every GPU processes every token: the residual stream, norm outputs and per-token buffers are full-size on each
   GPU. Only the head-split and intermediate-split tensors shrink.
2. Per token, all GPUs together: 2 × 64 × 8 × 128 × 2 B = 262,144 B (256 KiB). With TP=4 each GPU holds 2 KV heads:
   64 KiB per token per GPU.
3. Available 23.2 and 15.2 GiB → 0.604 / 0.396 → `-ts 3,2` (0.6/0.4).
4. Two DP replicas. The model fits, so TP only cuts per-user latency (with communication overhead), while 20 users
   are a throughput problem; replicas double aggregate throughput with zero communication.
5. GPU 1: in row mode the main GPU holds the KV cache and intermediate results in addition to its row share.
6. Loop `ctx` in 256-token steps (or binary search) calling `plan(...)` and test `fits_tp`/`fits_pp`; return the
   largest passing context for each.

</details>

## References

- llama.cpp `llama-server --help` (build b12952) and server README. https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- vLLM docs, *Parallelism and Scaling*. https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html
- vLLM docs, *Engine arguments* (`--gpu-memory-utilization`, `--max-model-len`, `--kv-cache-dtype`). https://docs.vllm.ai/en/latest/configuration/engine_args.html
- Hugging Face Accelerate, *Big model inference* (device_map, max_memory). https://huggingface.co/docs/accelerate/usage_guides/big_modeling
- Hugging Face Transformers, *Distributed inference / tensor parallelism*. https://huggingface.co/docs/transformers/perf_infer_gpu_multi
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, 2023. https://arxiv.org/abs/2309.06180
- Pope et al., *Efficiently Scaling Transformer Inference*, 2022. https://arxiv.org/abs/2211.05102

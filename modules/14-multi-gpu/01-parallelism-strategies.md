# Lesson 14.1 — Parallelism strategies

> **Track notes:** Theory lesson. The worked numbers come from `code/multi_gpu_plan.py`, which runs on CPU anywhere
> (no GPU needed). The commands that really split a model across GPUs need two or more GPUs and are marked
> 🔒. **Prerequisites:** 3.4 (why decode is bandwidth-bound), 3.5 (offloading & multi-GPU overview), 6.1–6.4 (VRAM
> model), 7.2 (KV memory), 13.1 (roofline). **Effort:** 2 h.

## 1. Learning objectives

By the end of this lesson you can:

1. Say exactly why people use more than one GPU for inference: either the model **does not fit** in one GPU, or one GPU
   **does not deliver enough tokens per second** for the traffic. These are two different problems with different fixes.
2. Explain the five ways to split inference work: **data parallelism** (whole copies), **tensor parallelism** (split
   each matrix), **pipeline parallelism** (split the layers), **expert parallelism** (split the experts of a
   mixture-of-experts model) and **sequence/context parallelism** (split the tokens of one long sequence).
3. Derive the Megatron-LM column/row split of a transformer MLP and attention block, and show why it needs exactly
   **two all-reduce operations per layer**.
4. Compute the pipeline **bubble** fraction and explain why plain layer splitting does not make a single chat faster.
5. Pick a strategy for a given model, GPU count and workload, and say which runtime flag implements it.

## 2. Conceptual explanation

### 2.1 Two reasons to add a GPU

Module 6 gave you the VRAM equation: weights + KV cache + activations + runtime overhead. Module 3 showed that
generating one token (decode) has to read every weight once, so its speed is capped by memory bandwidth:

```
decode tokens/s  <=  memory bandwidth / bytes read per token
```

A second GPU can help with either side:

| Problem | Symptom | What a second GPU buys |
|---|---|---|
| **Capacity** | the estimate says 43 GiB, the card has 24 GiB | room: each GPU stores part of the model |
| **Latency** (one user) | one chat streams at 15 tok/s and you want 30 | parallel bandwidth: each GPU reads only its part of every token's weights |
| **Throughput** (many users) | 50 users queue up | more sequences in flight at once |

Splitting a model always adds **communication**: GPUs must exchange intermediate results. Whether the split is a
win depends on whether the time saved by sharing the work is larger than the time spent talking. Keep that one
sentence in mind for the whole module.

### 2.2 The five strategies in one picture

```
                    one transformer layer = [attention] -> [MLP]
                    a model = L layers stacked

DATA PARALLEL (DP)        each GPU holds the WHOLE model, serves different requests
  GPU0: L0 L1 ... L79     <- requests 1, 3, 5 ...
  GPU1: L0 L1 ... L79     <- requests 2, 4, 6 ...

TENSOR PARALLEL (TP)      each GPU holds a SLICE of EVERY layer; all GPUs work on every token
  GPU0: L0[:, half A] L1[:, half A] ...      \
  GPU1: L0[:, half B] L1[:, half B] ...      /  all-reduce twice per layer

PIPELINE PARALLEL (PP)    each GPU holds a CONTIGUOUS RANGE of layers; a token flows GPU0 -> GPU1
  GPU0: L0 ... L39   --hidden state-->   GPU1: L40 ... L79

EXPERT PARALLEL (EP)      MoE only: each GPU holds DIFFERENT EXPERTS; tokens are routed to the GPU with their expert
  GPU0: experts 0-127     <-- all-to-all -->     GPU1: experts 128-255   (attention usually TP or DP)

SEQUENCE / CONTEXT PARALLEL (SP/CP)   one very long prompt is split by token position across GPUs
  GPU0: tokens 0..64K     GPU1: tokens 64K..128K   (ring attention exchanges K/V blocks)
```

Real deployments combine them: "TP=8 inside each 8-GPU server, PP=2 across two servers, DP=4 copies of that"
is a normal sentence in a vLLM or SGLang deployment guide.

### 2.3 Data parallelism: the easy one

**Data parallelism (DP)** for inference means running *N independent copies* of the model, one per GPU (or per
group of GPUs), with a load balancer in front. No GPU talks to another during a forward pass, so there is zero
communication overhead and throughput scales almost perfectly with N. The price is memory: every replica needs the
full weights. DP is the right answer when the model already fits in one GPU and you need more requests per second.
It does nothing for a single user's latency and nothing for capacity.

In training, DP also needs a gradient all-reduce after each step; in inference there are no gradients, so DP is
just "run several servers".

### 2.4 Tensor parallelism: split every matrix

**Tensor parallelism (TP)**, as popularised by Megatron-LM (Shoeybi et al., 2019), splits each weight matrix across
GPUs so that every GPU does a fraction of the multiply for *every* token. With TP=2, each GPU stores half of each
layer, reads half of the weights per token, and in an ideal world finishes each token in half the time. That makes
TP the only strategy that cuts **single-stream decode latency** by adding GPUs. The cost is that the GPUs must
combine partial results twice per layer — an **all-reduce** (every GPU ends up with the element-wise sum of
everyone's tensors). On fast links (NVLink) this is cheap; on consumer PCIe it can eat most of the gain (lesson 14.2).

### 2.5 Pipeline parallelism: split the layers

**Pipeline parallelism (PP)** gives GPU0 layers 0–39 and GPU1 layers 40–79. A token's hidden state (a vector of
`hidden` numbers) is passed from GPU0 to GPU1 once per stage boundary. That is very little traffic, so PP works
even over slow links and across servers. But for a *single sequence*, GPU1 waits while GPU0 computes and vice versa:
only one GPU is busy at any moment. PP therefore solves **capacity** without improving single-stream speed. It
improves **throughput** only when several requests (or micro-batches) are in flight so that each stage works on a
different one. The idle time is called the **pipeline bubble**.

llama.cpp's default multi-GPU mode, `--split-mode layer`, is pipeline-style splitting: it places contiguous layers
(and their KV cache) on each GPU. That is why adding a second GPU to llama.cpp lets you load a bigger model but does
not double the speed of one chat.

### 2.6 Expert parallelism: split a mixture of experts

A **mixture-of-experts (MoE)** model replaces the single MLP in each layer with many "expert" MLPs plus a small
**router** that picks the top-k experts per token (DeepSeek-V3: 256 routed experts + 1 shared, top-8; Mixtral-8x7B:
8 experts, top-2). Total parameters are large (671 B for DeepSeek-V3) but each token only touches the active ones
(~37 B). **Expert parallelism (EP)** places different experts on different GPUs. Each MoE layer then needs an
**all-to-all**: every GPU sends each of its tokens' hidden states to the GPUs that own the chosen experts
(*dispatch*), and the results come back (*combine*). EP keeps every expert's weights whole (no matrix splitting), so
the per-expert matmuls stay large and efficient; the risk is **load imbalance** when the router sends many tokens to
the same GPU.

### 2.7 Sequence / context parallelism

For very long prompts (hundreds of thousands of tokens) the KV cache and the attention computation of one sequence
can outgrow a GPU. **Context parallelism** splits the sequence by position; **ring attention** (Liu et al., 2023)
passes K/V blocks around a ring of GPUs so each GPU's queries eventually see all keys. This is mostly a training and
extreme-long-context serving technique; you will rarely need it locally. We mention it so the term is not a mystery
when you see `--context-parallel-size`-style options in serving engines.

### 2.8 Model sharding vs parallelism

"Sharding" just means storing pieces of the model in different places. Hugging Face's `device_map="auto"` (via
Accelerate) shards a model layer-by-layer across GPUs, CPU RAM and even disk. It is pipeline-style *placement*
without pipelining: layers run one after another, data hops between devices, and only one device works at a time.
It is the easiest way to *run* a model too big for one GPU and the slowest way to serve it. Lesson 10.3 covered it;
lesson 14.3 puts numbers on it.

## 3. Internal mechanics

### 3.1 Megatron column and row splits for the MLP

A SwiGLU MLP (Module 2.4) computes, for an input row vector `x` of size `h` (hidden size):

```
g = x · W_gate          (h -> I)     I = intermediate size
u = x · W_up            (h -> I)
a = silu(g) ⊙ u         elementwise
y = a · W_down          (I -> h)
```

Split `W_gate` and `W_up` **by columns** (the output dimension) into `t` slices. GPU *r* computes `g_r = x · W_gate[:, r-th slice]`
and `u_r` the same way. Because `silu` and `⊙` are elementwise, GPU *r* can compute `a_r = silu(g_r) ⊙ u_r` **without
talking to anyone**: it owns a complete, correct slice of `a`. This is a **column-parallel** linear layer.

Now split `W_down` **by rows** (the input dimension) to match: GPU *r* holds rows `r-th slice` of `W_down` and
computes `y_r = a_r · W_down[r-th slice, :]`. Each `y_r` has the full output size `h`, but is only a *partial sum*:

```
y = a · W_down = Σ_r a_r · W_down[slice_r, :] = Σ_r y_r
```

One **all-reduce (sum)** of `y_r` across GPUs gives every GPU the full `y`. This is a **row-parallel** linear
layer. The trick is to put the row-parallel layer right after the column-parallel one so that the activation in
between never has to be gathered.

```
               x (replicated on all GPUs)
          ┌────────────┴────────────┐
   GPU0:  x·Wg[:,0:I/2], x·Wu[:,0:I/2]      GPU1: x·Wg[:,I/2:I], x·Wu[:,I/2:I]      column-parallel
          a0 = silu(g0)*u0                         a1 = silu(g1)*u1                    no communication
          y0 = a0 · Wd[0:I/2, :]                   y1 = a1 · Wd[I/2:I, :]              row-parallel (partial)
          └──────────── all-reduce: y = y0 + y1 ────────────┘                          1 communication
```

### 3.2 The same trick for attention

Attention heads are independent until the output projection. So split `W_q`, `W_k`, `W_v` by columns **along head
boundaries**: with 32 query heads and TP=4, each GPU owns 8 query heads (and the matching KV heads under GQA). Each
GPU runs attention for its heads entirely locally — including its own share of the **KV cache**, which is therefore
split across GPUs too. The output projection `W_o` is split by rows, giving partial sums, and a second all-reduce
rebuilds the hidden state. Per layer: **2 all-reduces** (one after attention, one after the MLP). Nothing else.

Constraints that fall out of this:

- **TP degree must divide the number of query heads** (and the intermediate size). Qwen2.5-0.5B has 14 heads, so TP=4
  is impossible; TP=7 divides the heads but not the intermediate size (4864) or the 2 KV heads, so only TP=2 works. Lesson 14.4's script refuses TP=4 for exactly this reason.
- **KV heads.** With GQA, if `kv_heads` is divisible by TP, each GPU gets `kv_heads/TP` KV heads. If TP is *larger*
  than `kv_heads` (e.g. Llama-3.1-70B has 8 KV heads; TP=16), engines such as vLLM **replicate** KV heads so each GPU
  still has one. Replication wastes memory: KV per GPU stops shrinking past TP = kv_heads.
- **Embeddings and the LM head** are usually split along the vocabulary ("vocab-parallel embedding"), so they shrink
  with TP too. Small tensors (RMSNorm weights, biases of row-parallel layers) are replicated; they are negligible.

### 3.3 Pipeline mechanics and the bubble

With PP over `p` stages and one request, the timeline of a single decode step looks like:

```
time →     t0      t1      t2      t3
GPU0     [L0-39]   idle    [L0-39]  idle        <- token n, then token n+1
GPU1      idle   [L40-79]   idle   [L40-79]
```

Each GPU is busy half the time. With `m` independent micro-batches in flight (different users' requests), stages
overlap:

```
GPU0   [m1][m2][m3][m4]
GPU1       [m1][m2][m3][m4]
```

The bubble shrinks as `m` grows. Inference engines with continuous batching (vLLM) keep the pipeline fed with many
sequences; llama.cpp's layer split with one chat does not.

### 3.4 Expert parallelism mechanics

```
     tokens on GPU0                tokens on GPU1
         │ router: top-k experts per token
         ▼                            ▼
    ┌────────── all-to-all DISPATCH (send hidden states to expert owners) ──────────┐
    GPU0 runs experts 0..E/2-1 on the tokens it received   GPU1 runs experts E/2..E-1
    └────────── all-to-all COMBINE (send results back, weighted sum)  ──────────────┘
```

In vLLM, `--enable-expert-parallel` switches the expert layers from tensor-parallel (every expert split across all
GPUs) to expert-parallel (whole experts per GPU); attention can run data-parallel at the same time
(`--data-parallel-size N --enable-expert-parallel`), which is the recommended layout for DeepSeek-style models in
the vLLM docs.

## 4. Mathematics

**Variables.** `h` hidden size; `I` intermediate size; `L` layers; `t` TP degree; `p` PP stages; `b` bytes per
activation element (2 for FP16/BF16); `B` sequences in the batch; `T` tokens processed per step per sequence
(1 in decode, the prompt length or chunk in prefill); `W` weight bytes; `KV` KV-cache bytes; `BW_mem` GPU memory
bandwidth; `BW_link` interconnect bandwidth per direction; `α` per-message latency.

### 4.1 Memory per GPU

```
DP :  W + KV_replica + overhead                       (per replica; nothing shrinks)
TP :  W/t + KV · max(1/t, 1/kv_heads) + act + overhead
PP :  ≈ W/p + KV/p + act + overhead                   (stage holding the embedding/LM head is heavier)
EP :  W_attn(/t if TP) + W_experts/e + KV_share + overhead
```

### 4.2 All-reduce payload in TP

Per layer, two all-reduces of a `[B·T, h]` tensor:

```
payload per layer = 2 · B · T · h · b   bytes
```

**Worked example — Llama-3.1-70B, decode, batch 1, FP16 activations:** `h = 8192`, `b = 2`, `T = 1`.
Per all-reduce: 8192 × 2 = 16,384 B (16 KiB). Per layer: 32 KiB. Per token over 80 layers: 2.5 MiB of payload, in
160 separate all-reduce calls. `multi_gpu_plan.py` prints exactly this: "all-reduce payload 32,768 B per token per
layer (2 x 16,384)".

A ring all-reduce over `t` GPUs makes each GPU send `2(t−1)/t` times the payload (lesson 14.2 derives it), so with
t = 2 each GPU sends 2.5 MiB per token. At 22 GB/s (realistic PCIe 4.0 x16) that is 0.12 ms of pure transfer —
small. The killer is the *count*: 160 all-reduces × 2 ring steps × α. With α = 10 µs that is 3.2 ms per token — 27× more than
the transfer itself. **Decode-time TP communication is latency-bound, not bandwidth-bound.** Compare it with the
work it saves: an RTX 3090 (936 GB/s) reads its half of the 39.83 GiB Q4 model (21.4 GB) in 22.8 ms. So for a 70B
model the 3.2 ms of communication is ~14% overhead, and TP=2 is a clear win (36 tok/s vs 21 tok/s in the planner output below). For a 0.5B model, reading half the weights
takes 0.92 GiB/2 / 192 GB/s ≈ 2.6 ms, the same order as the communication — and TP stops helping.

### 4.3 Decode time model

```
one GPU:   t_tok = (W_active + KV) / BW_mem
TP over t: t_tok = (W_active/t + KV_per_gpu) / BW_mem + 2L · [ 2(t−1)·α + 2(t−1)/t · B·h·b / BW_link ]
PP over p: t_tok = (W_active + KV) / BW_mem + (p−1) · hop       (stages run sequentially for one sequence)
```

TP wins when the communication term is smaller than the bandwidth time it saves, `(1 − 1/t)·(W+KV)/BW_mem`.
For a fixed link, bigger models make TP more attractive (more bytes saved per all-reduce); tiny models make it a loss.

### 4.4 Pipeline bubble

With `p` stages and `m` equal micro-batches (GPipe schedule, Huang et al., 2019):

```
bubble fraction = (p − 1) / (m + p − 1)
```

**Worked example:** p = 4 stages. One request (m = 1): bubble = 3/4 — each GPU idles 75% of the time. m = 16
concurrent sequences: bubble = 3/19 ≈ 16%. This is why PP is a throughput tool for busy servers and a capacity tool
for single users.

### 4.5 Expert-parallel traffic

Per MoE layer, each token's hidden state goes to `k` experts and comes back:

```
all-to-all bytes per token per MoE layer ≈ 2 · k · h · b · (fraction of experts on other GPUs)
```

**Worked example — DeepSeek-V3 (h = 7168, k = 8 routed experts), FP16 activations, 8 GPUs:** with experts spread
evenly, ~7/8 of the chosen experts are remote: 2 × 8 × 7168 × 2 × 7/8 ≈ 200 KB per token per MoE layer, versus 2 ×
7168 × 2 = 28 KB for a TP all-reduce pair. EP moves more bytes per token than TP but in fewer, larger messages, and
it never splits an expert's matmul. (DeepSeek's own deployment dispatches in FP8 to halve this.)

### 4.6 Planner output (worked scenarios)

Command (CPU only): `python modules/14-multi-gpu/code/multi_gpu_plan.py`. Output on the reference machine
(excerpt; the full output is in lesson 14.3):

```
## Llama-3.1-70B q4_k_m, context 8192, batch 1, 2 x 24 GiB @ 936 GB/s, link pcie4x16
  weights 39.83 GiB, KV 2.50 GiB (fp16)
  one GPU          :   43.25 GiB  DOES NOT FIT
  TP=2 per GPU     :   22.08 GiB  fits
  PP=2 worst stage :   22.08 GiB  fits
  all-reduce payload 32,768 B per token per layer (2 x 16,384); TP comm 3.319 ms/token
  decode upper bounds (tok/s, aggregate): one GPU    20.6 (if it fit) | TP    36.2 | PP    20.6

## Qwen2.5-0.5B bf16, context 4096, batch 1, 2 x 6.0 GiB @ 192.0 GB/s, link pcie4x8-no-p2p   (--alpha-us 60)
  TP comm 5.769 ms/token
  decode upper bounds (tok/s, aggregate): one GPU   184.9 (if it fit) | TP   118.0 | PP   182.9
```

The first case is the textbook reason for multi-GPU: the model does not fit; both TP and PP make it fit; only TP
makes it faster. The second case is the textbook trap: a model that fits in one GPU gets *slower* with TP over a
slow, high-latency link. These are model estimates (upper bounds with assumed link latencies), not measurements;
lesson 14.2 explains the assumptions and how to measure them.

## 5. Practical implementation

You have one GPU, so this lesson's practical part is (a) the planner above and (b) knowing the exact commands. The
hands-on numerical proof of the Megatron split is lesson 14.4.

### 5.1 Commands per strategy

🔒 **Requires: 2+ NVIDIA GPUs.** llama.cpp flags verified against `llama-server --help` of build b12952 on the
reference machine; vLLM flags from the vLLM "Parallelism and Scaling" and "Data Parallel Deployment" docs (latest
docs, Oct 2026; vLLM is not installed here, so **unverified-here**).

| Strategy | llama.cpp (b12952) | vLLM (docs) | Transformers 5.25 |
|---|---|---|---|
| PP / layer split | `-sm layer` (default) `-ts 1,1` | `--pipeline-parallel-size 2` | `device_map="auto"` (placement only, no pipelining) |
| TP | `-sm row` (row split, `-mg` = main GPU for KV/intermediates); `-sm tensor` (splits weights **and** KV, marked EXPERIMENTAL in the help text) | `--tensor-parallel-size 2` | `tp_plan="auto"` launched with `torchrun --nproc-per-node 2` |
| DP | run N `llama-server` processes with `CUDA_VISIBLE_DEVICES` + a load balancer | `--data-parallel-size N` | N processes |
| EP (MoE) | — (CPU-offload of experts instead: `--cpu-moe`, `--n-cpu-moe N`) | `--enable-expert-parallel` (with `--data-parallel-size`) | — |

Examples:

```bash
# llama.cpp: 70B Q4_K_M over two 24 GiB GPUs, layer split, equal shares
llama-server -m Llama-3.1-70B-Instruct-Q4_K_M.gguf -ngl all -sm layer -ts 1,1 -c 8192
# llama.cpp: row split, GPU 0 holds KV + intermediate results
llama-server -m Llama-3.1-70B-Instruct-Q4_K_M.gguf -ngl all -sm row -mg 0 -c 8192

# vLLM: tensor parallel inside one box; TP + PP across two 8-GPU boxes
vllm serve meta-llama/Llama-3.1-70B-Instruct --tensor-parallel-size 2
vllm serve meta-llama/Llama-3.1-405B-Instruct-FP8 --tensor-parallel-size 8 --pipeline-parallel-size 2
# vLLM: 8 GPUs = 4 data-parallel replicas x TP 2; MoE with expert parallelism
vllm serve $MODEL --data-parallel-size 4 --tensor-parallel-size 2
vllm serve deepseek-ai/DeepSeek-V3 --data-parallel-size 8 --enable-expert-parallel
```

Transformers 5.x tensor parallelism (the `tp_plan` keyword of `from_pretrained` exists in the installed 5.25.1
source; Qwen2's config ships `base_model_tp_plan` = q/k/v/gate/up **colwise**, o/down **rowwise** — exactly the
Megatron layout above; printed on the reference machine):

```python
# tp_demo.py -- run with: torchrun --nproc-per-node 2 tp_demo.py     🔒 2 GPUs, Linux (NCCL)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
mid = "Qwen/Qwen2.5-7B-Instruct"
model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, tp_plan="auto")
tok = AutoTokenizer.from_pretrained(mid)
ids = tok("Tensor parallelism splits", return_tensors="pt").input_ids.to(model.device)
print(tok.decode(model.generate(ids, max_new_tokens=20)[0]))
```

```
>>> AutoConfig.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct').base_model_tp_plan     # reference machine
{'layers.*.self_attn.q_proj': 'colwise', 'layers.*.self_attn.k_proj': 'colwise', 'layers.*.self_attn.v_proj': 'colwise',
 'layers.*.self_attn.o_proj': 'rowwise', 'layers.*.mlp.gate_proj': 'colwise', 'layers.*.mlp.up_proj': 'colwise',
 'layers.*.mlp.down_proj': 'rowwise'}
```

## 6. Performance implications

| Strategy | Capacity per GPU | Single-stream latency | Throughput | Communication | Link needed |
|---|---|---|---|---|---|
| DP | none (full copy each) | unchanged | ≈ N× | none | none |
| TP | ≈ 1/t | improves (ideal 1/t, real 1.3–1.8× for t=2 on decent links, *heuristic*) | improves | 2 all-reduces/layer, latency-bound in decode | NVLink ideal; PCIe OK for big models |
| PP | ≈ 1/p | unchanged or slightly worse | improves only with many concurrent sequences | 1 small send per stage per token | anything, even Ethernet |
| EP | experts/e | depends on balance | best for big MoE at high batch | all-to-all per MoE layer | NVLink / InfiniBand |
| device_map offload | ≈ unbounded | much worse (PCIe or RAM bound) | poor | weights cross PCIe every token if on CPU | — |

Accuracy: none of these strategies change the math. They change the *order of floating-point additions* (partial
sums added by an all-reduce), so outputs differ in the last bits — around 1e-6 relative in FP32, larger in BF16 —
exactly as you will measure in lesson 14.4. Greedy outputs can occasionally diverge after many tokens for that
reason; that is not a bug.

## 7. Experiments

1. **Planner sweeps.** Run `multi_gpu_plan.py --model Llama-3.1-70B --format q4_k_m --gpus 2 --link X` for every link
   preset. Record the TP tok/s. *Expect*: the TP advantage grows from PCIe 3.0 to NVLink, but even PCIe 4.0 beats PP
   for a 70B model, because the model is big enough that the bandwidth saved dwarfs the latency cost.
2. **Find the break-even model size.** Hold the link at `pcie4x8-no-p2p` with `--alpha-us 40` and step through
   `Qwen2.5-0.5B`, `Qwen2.5-7B`, `Llama-3.1-8B`, `Qwen2.5-14B`. Record the size where TP tok/s first exceeds the
   one-GPU number. *Expect*: somewhere in the low billions of parameters at FP16 on such a link.
3. **Bubble arithmetic.** For p = 2, 4, 8 compute the bubble with m = 1, 4, 32. Then explain in two sentences why
   vLLM's PP is useful for a busy server but llama.cpp's layer split does not speed up one chat.
4. **Batch effect on TP.** Run the planner with `--batch 1`, `16`, `64` for Llama-3.1-70B bf16 on 4 × H100. The
   payload grows linearly with batch, but the latency term does not: TP's relative overhead *falls* as batch rises.

## 8. Common mistakes

- **Expecting llama.cpp's default multi-GPU mode to double speed.** `-sm layer` is pipeline placement; a single
  stream runs the GPUs one after another.
- **Splitting a model that already fits.** For a 7–8B model on one 24 GiB card, a second consumer GPU over PCIe
  usually buys capacity you do not need and costs latency. Use it as a second **replica** (DP) instead.
- **Choosing a TP degree that does not divide the heads.** vLLM will refuse; some tools silently pad or replicate.
  Check `num_attention_heads` and `num_key_value_heads` in `config.json` first.
- **Forgetting KV replication.** Past TP = `kv_heads`, KV memory per GPU stops shrinking.
- **Mixing very different GPUs in TP.** Every all-reduce waits for the slowest GPU; a 3090 + 3060 TP pair runs at
  roughly twice the 3060's per-half speed at best. Layer split with uneven `-ts` handles mismatched cards better.
- **Assuming `device_map="auto"` is parallel.** It is sequential placement. Only one device works at a time.

## 9. Best practices

- Decide the *problem* first: capacity (→ PP or TP), single-user latency (→ TP on a fast link), many users (→ DP
  replicas, then TP inside each replica if needed).
- Prefer the smallest TP degree that fits the model with enough KV room, then add DP replicas for throughput.
- On GPUs without NVLink, follow the vLLM docs' advice and consider PP instead of TP for throughput.
- Keep TP inside one machine (NVLink/PCIe switch); use PP or DP across machines.
- Always benchmark the split against a single-GPU baseline with a smaller quant — a 70B at Q3 on one card vs a 70B
  at Q4 on two is a real trade-off (Module 16).

## 10. Knowledge checks

1. Why does TP reduce single-stream decode latency while PP does not?
2. A model has 40 query heads and 8 KV heads. Which TP degrees are valid, and at which degree does KV memory per GPU
   stop shrinking?
3. Compute the TP all-reduce payload per token for Qwen2.5-32B (`h = 5120`, 64 layers) in decode at batch 1, BF16.
4. Four pipeline stages, 8 concurrent micro-batches: what fraction of GPU time is bubble?
5. Why must the row-parallel layer come *after* the column-parallel one in Megatron's MLP?
6. *Exercise:* extend `multi_gpu_plan.py` with an `ep` column for MoE models using the formula in 4.5.

<details>
<summary>Answers</summary>

1. With TP every GPU reads only 1/t of each layer's weights for every token, so the bandwidth-bound decode time per
   token shrinks (minus communication). With PP the stages run one after another for a single sequence; total bytes
   read per token are the same as on one GPU.
2. TP must divide 40 query heads: 2, 4, 5, 8, 10, 20, 40. For the KV heads it must either divide 8 (split) or be
   a multiple of 8 (replicate, as vLLM does): that leaves 2, 4, 8 and 40. 5, 10 and 20 divide 40 but fit neither KV
   rule, so engines reject them (lesson 14.4's `shard()` does the same). KV per GPU stops shrinking at TP = 8; at
   TP = 40 every GPU holds one replicated KV head, the same KV memory as TP = 8.
3. 2 × 5120 × 2 B = 20,480 B per layer; × 64 = 1,310,720 B ≈ 1.25 MiB per token, in 128 all-reduce calls.
4. (4 − 1) / (8 + 4 − 1) = 3/11 ≈ 27%.
5. The column-parallel layer leaves each GPU with a complete slice of the intermediate activation, which is exactly
   the input slice the row-parallel layer needs. Gathering is skipped, and the only communication is one all-reduce
   of the row-parallel partial sums. Reversed, you would need an all-gather in the middle as well.
6. Add `k` (experts per token) and `e` (EP degree) parameters; payload = `2 * k * spec.hidden * 2 * (e-1)/e` per MoE
   layer per token; memory per GPU = attention weights + expert weights / e. Use the DeepSeek-V3 spec from
   `llmlab.vram.EXAMPLES` and `active_params` for the bandwidth term.

</details>

## References

- Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*, 2019.
  https://arxiv.org/abs/1909.08053
- Narayanan et al., *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*, 2021.
  https://arxiv.org/abs/2104.04473
- Huang et al., *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism*, 2019.
  https://arxiv.org/abs/1811.06965
- Pope et al., *Efficiently Scaling Transformer Inference*, 2022. https://arxiv.org/abs/2211.05102
- Lepikhin et al., *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding*, 2020.
  https://arxiv.org/abs/2006.16668
- DeepSeek-AI, *DeepSeek-V3 Technical Report*, 2024. https://arxiv.org/abs/2412.19437
- Liu et al., *Ring Attention with Blockwise Transformers for Near-Infinite Context*, 2023. https://arxiv.org/abs/2310.01889
- vLLM docs, *Parallelism and Scaling*. https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html
- vLLM docs, *Data Parallel Deployment*. https://docs.vllm.ai/en/latest/serving/data_parallel_deployment.html
- Hugging Face Transformers docs, *Tensor parallelism*. https://huggingface.co/docs/transformers/perf_infer_gpu_multi
- llama.cpp server README. https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md

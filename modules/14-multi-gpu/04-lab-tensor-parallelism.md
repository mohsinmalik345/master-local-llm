# Lesson 14.4 — Lab: tensor parallelism

> **Track notes:** Runs on **every track** with only a CPU: each simulated "GPU" is a Python process. On Linux/macOS
> it uses PyTorch's `gloo` backend; on native Windows (where the torch 2.8.0 wheel's gloo cannot create a device) it
> automatically uses its own ring all-reduce. The real-GPU version at the end (🔒) needs Linux/WSL2 and two NVIDIA
> GPUs. No model download; no GPU lock needed. **Prerequisites:** 14.1–14.3, 2.3 (GQA), 2.4 (SwiGLU), 2.6 (Qwen2
> block). **Effort:** 2 h.

## 1. Learning objectives

1. Implement Megatron-style tensor parallelism for a real transformer block shape (Qwen2.5-0.5B: GQA attention with
   q/k/v biases + SwiGLU MLP) by slicing weights — no framework magic.
2. Prove numerically that the split block equals the single-device block, and explain why the residual error is
   ~1e-6 in FP32 and ~1e-15 in FP64.
3. Implement a ring all-reduce (reduce-scatter + all-gather) and verify the bytes it sends against the formula
   `2(p−1)/p · N` per rank.
4. Handle the shape constraints real engines handle: TP must divide the heads; KV heads are split or replicated.
5. Measure collective latency vs message size and connect it to decode vs prefill behaviour.

## 2. Conceptual explanation

Lesson 14.1 derived the split on paper. This lab makes it concrete. We take one decoder block with the exact
dimensions of Qwen2.5-0.5B — hidden size 896, 14 query heads, 2 KV heads, head_dim 64, SwiGLU intermediate 4,864 —
fill it with random weights (the equality we prove does not depend on the weight values), and run it two ways:

1. **Reference:** one process, full weight matrices.
2. **Tensor-parallel:** `t` processes. Each process keeps only its slice of every weight matrix:
   - `q_proj`, `k_proj`, `v_proj` (with their biases): **column-parallel**, split along head boundaries;
   - `o_proj`: **row-parallel** (the input columns that match this rank's heads);
   - `gate_proj`, `up_proj`: **column-parallel** (a contiguous slice of the 4,864 intermediate channels);
   - `down_proj`: **row-parallel** (the matching rows);
   - RMSNorm weights: **replicated** (896 numbers each; negligible).

   After attention and after the MLP, the ranks run an **all-reduce** to sum their partial outputs, exactly as
   NCCL does inside vLLM.

Then we compare the outputs and count the bytes on the "wire".

Why random weights and not the real checkpoint? Because the claim is algebraic — `X·W = Σ_r X_r·W_r` — and it holds
for any weights. Using random weights keeps the lab free of downloads and model loads, so it runs anywhere in
seconds. (Experiment 4 shows how to swap in real Qwen weights if you want to.)

### 2.1 Why we need our own all-reduce here

PyTorch's CPU backend `gloo` would normally be the tool for this lab. On the reference machine it fails:

```
>>> from torch._C._distributed_c10d import ProcessGroupGloo
>>> ProcessGroupGloo.create_device(hostname="127.0.0.1")
RuntimeError: makeDeviceForHostname(): unsupported gloo device
```

(`torch.distributed.is_gloo_available()` still returns True; the transport is missing from this Windows build of
torch 2.8.0+cu128. Setting `GLOO_DEVICE_TRANSPORT` to `UV` or `TCP` did not help.) NCCL is not available on Windows
at all. So `tp_sim.py` checks gloo first and, if it cannot create a device, uses `RingComm` — a ring all-reduce over
`multiprocessing` queues that implements the same reduce-scatter + all-gather algorithm NCCL uses for large
messages. That turns a platform limitation into a better lab: you see every chunk move.

## 3. Internal mechanics

### 3.1 The block (single device)

From `code/tp_sim.py` — note the function takes *whatever* weight slices it is given and an `all_reduce` callback
that defaults to "do nothing". The same function is the reference and the tensor-parallel block:

```python
def attention_partial(x, W, n_heads, n_kv, d):
    """Attention for the heads in W; returns the (partial if sharded) o_proj output [T, hidden]."""
    T = x.shape[0]
    q = (x @ W["q"].T + W["q_b"]).view(T, n_heads, d).transpose(0, 1)    # [heads, T, d]
    k = (x @ W["k"].T + W["k_b"]).view(T, n_kv, d).transpose(0, 1)
    v = (x @ W["v"].T + W["v_b"]).view(T, n_kv, d).transpose(0, 1)
    rep = n_heads // n_kv                                                  # GQA: each KV head serves `rep` Q heads
    k, v = k.repeat_interleave(rep, 0), v.repeat_interleave(rep, 0)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)          # [heads, T, d]
    return out.transpose(0, 1).reshape(T, n_heads * d) @ W["o"].T          # row-parallel: partial sum

def mlp_partial(x, W):
    return (F.silu(x @ W["gate"].T) * (x @ W["up"].T)) @ W["down"].T      # row-parallel: partial sum

def block(x, W, cfg, n_heads=None, n_kv=None, all_reduce=lambda t: t):
    n_heads, n_kv = n_heads or cfg["heads"], n_kv or cfg["kv_heads"]
    x = x + all_reduce(attention_partial(rms_norm(x, W["ln1"]), W, n_heads, n_kv, cfg["head_dim"]))
    return x + all_reduce(mlp_partial(rms_norm(x, W["ln2"]), W))
```

Weights use the `nn.Linear` layout `[out_features, in_features]`, so "column-parallel" (split the *output*
dimension of `y = x·Wᵀ`) means slicing **rows** of the stored tensor, and "row-parallel" (split the *input*
dimension) means slicing **columns** of the stored tensor. This naming trap catches everyone once; it is why the
code comments say what is split rather than relying on the words.

RoPE is omitted: it rotates each head's q/k independently, so it is untouched by a head-wise split. The causal
mask is applied by `scaled_dot_product_attention(..., is_causal=True)`.

### 3.2 The shard function

```python
def shard(W, cfg, rank, tp):
    H, Hkv, d, I = cfg["heads"], cfg["kv_heads"], cfg["head_dim"], cfg["inter"]
    if H % tp or I % tp:
        raise SystemExit(f"--tp {tp} must divide heads ({H}) and intermediate ({I}). ...")
    hq = H // tp
    qs = slice(rank * hq * d, (rank + 1) * hq * d)          # this rank's query heads
    if Hkv % tp == 0:                      # split KV heads
        hk = Hkv // tp
        ks = slice(rank * hk * d, (rank + 1) * hk * d)
    elif tp % Hkv == 0:                    # fewer KV heads than ranks: replicate (what vLLM does)
        hk, j = 1, rank * Hkv // tp
        ks = slice(j * d, (j + 1) * d)
    ...
    S = {"q": W["q"][qs], "q_b": W["q_b"][qs], "k": W["k"][ks], ..., "o": W["o"][:, qs],
         "gate": W["gate"][i], "up": W["up"][i], "down": W["down"][:, i], "ln1": W["ln1"], "ln2": W["ln2"]}
```

Why the KV slice must line up with the query slice: under GQA, query head `j` uses KV head `j // (H/Hkv)`. With
14 query heads and 2 KV heads, heads 0–6 use KV head 0 and heads 7–13 use KV head 1. TP=2 gives rank 0 query heads
0–6 and KV head 0 — a self-contained group. In the replication case (8 query heads, 2 KV heads, TP=4), rank 0 has
query heads 0–1 and rank 1 heads 2–3; both need KV head 0, so both get a copy: `j = rank * Hkv // tp`.

### 3.3 The ring all-reduce

```python
class RingComm:
    def all_reduce(self, t):
        p, r = self.tp, self.rank
        chunks = list(t.flatten().clone().tensor_split(p))
        for s in range(p - 1):                       # reduce-scatter
            self._send(chunks[(r - s) % p])
            c = (r - s - 1) % p
            chunks[c] = chunks[c] + self._recv()
        for s in range(p - 1):                       # all-gather: chunk (r+1)%p is now complete on rank r
            self._send(chunks[(r + 1 - s) % p])
            chunks[(r - s) % p] = self._recv()
        return torch.cat(chunks).view_as(t)
```

Each rank owns an inbox queue; rank `r` puts into inbox `r+1` and reads its own. Queues have a background feeder
thread, so a `put` never blocks waiting for the receiver — which is what prevents the classic deadlock where every
rank sends at once over a blocking pipe and nobody receives. `_send` counts `numel × element_size` bytes; that
counter is the "bytes sent/rank" column in the output.

### 3.4 The order of additions

The single-device `o_proj` computes each output element as one dot product over 896 inputs, summed in whatever order
the BLAS kernel chooses. The TP version computes two dot products over 448 inputs each, then adds the two partial
sums in the all-reduce. Floating-point addition is not associative (Module 4.3), so the two results differ by
rounding error — not by any algorithmic difference.

## 4. Mathematics

**Parameters per rank.** Full block (Qwen2.5-0.5B shapes, with q/k/v biases):

```
q: 896·896 + 896      k: 128·896 + 128      v: 128·896 + 128      o: 896·896
gate, up: 4864·896 each                      down: 896·4864        norms: 2·896
total = 802,816+896 + 114,688+128 + 114,688+128 + 802,816 + 3·4,358,144 + 1,792 = 14,912,384 ≈ 14.91 M
```

TP=2: every linear term halves, norms stay: (14,912,384 − 1,792)/2 + 1,792 = 7,457,088 ≈ 7.46 M per rank (50.0%).
The script prints exactly these numbers. With the replication case (8 Q heads, 2 KV heads, TP=4) K and V stop
shrinking at TP=2, so per-rank parameters are 26.2% instead of 25% (measured below).

**Bytes per all-reduce.** A `[T, h]` FP32 tensor is `4·T·h` bytes; a ring over `p` ranks sends `2(p−1)/p` of that per
rank; a block has 2 all-reduces:

```
bytes per rank per block = 2 · 2(p−1)/p · 4·T·h
TP=2, T=128 prefill, h=896, FP32: 2 · 1 · 4·128·896 = 917,504 B
TP=2, T=1   decode:               2 · 1 · 4·896     =   7,168 B
TP=4 (llama-toy, h=1024), T=128:  2 · 1.5 · 4·128·1024 = 1,572,864 B
```

**Expected FP32 error.** Rounding error of a length-`n` dot product grows roughly like `√n · ε · |typical term|`
(*heuristic*, random-walk model; ε = 2⁻²⁴ ≈ 6e-8 for FP32). With activations of order 1 and accumulated over several
matmuls and a residual stream of order 1–3, errors of 1e-6 are expected; FP64 (ε ≈ 1.1e-16) should give ~1e-15.

## 5. Practical implementation

### 5.1 Run it

```bash
python modules/14-multi-gpu/code/tp_sim.py                                 # TP=2, Qwen2.5-0.5B shapes
python modules/14-multi-gpu/code/tp_sim.py --tp 4 --config llama-toy       # 16 Q heads, 8 KV heads
python modules/14-multi-gpu/code/tp_sim.py --tp 4 --config gqa-replicate-toy --no-save   # KV replication
python modules/14-multi-gpu/code/tp_sim.py --tp 4                          # must refuse: 14 heads
```

Options: `--tokens` (prefill length, default 128), `--backend auto|gloo|ring`, `--seed`, `--no-save`. Results are
appended to `~/llm-lab/results/m14_tp_sim.jsonl` with `llmlab.measure.save_result`.

### 5.2 Output on the reference machine

TP=2, Qwen2.5-0.5B block (Core Ultra 7 165H, Windows 11, Python 3.11.9, torch 2.8.0+cu128; total run ~9 s
including process spawn):

```
[tp_sim] gloo unavailable here: makeDeviceForHostname(): unsupported gloo device
config=qwen2.5-0.5b {'hidden': 896, 'heads': 14, 'kv_heads': 2, 'head_dim': 64, 'inter': 4864}  tp=2  backend=ring  prefill_tokens=128

parameters: full block 14.91 M, per rank 7.46 M (50.0%; norms are replicated)

phase    dtype           max|TP - single| all-reduces  bytes sent/rank  ring formula
prefill  torch.float32          2.384e-06           2          917,504       917,504
decode   torch.float32          1.431e-06           2            7,168         7,168
prefill  torch.float64          3.775e-15           2        1,835,008     1,835,008
decode   torch.float64          3.442e-15           2           14,336        14,336

bare all-reduce latency on this machine (fp32, rank 0):
     1 tokens x 896 =      3.5 KiB  ->    0.843 ms  ( 0.004 GB/s effective)
     8 tokens x 896 =     28.0 KiB  ->    0.911 ms  ( 0.031 GB/s effective)
    64 tokens x 896 =    224.0 KiB  ->    1.012 ms  ( 0.227 GB/s effective)
   512 tokens x 896 =   1792.0 KiB  ->    2.894 ms  ( 0.634 GB/s effective)

saved -> C:\Users\<you>\llm-lab\results\m14_tp_sim.jsonl
```

(An earlier run of the same command, quoted in lesson 14.2, measured 1.127 ms at 3.5 KiB and 3.364 ms at 1,792 KiB:
the latency floor of a Python-queue ring varies by ±30% with background load on a laptop. The *error* and *bytes*
columns are identical across runs — they are deterministic.)

TP=4, `llama-toy` (hidden 1024, 16 Q heads, 8 KV heads, intermediate 2816):

```
config=llama-toy {'hidden': 1024, 'heads': 16, 'kv_heads': 8, 'head_dim': 64, 'inter': 2816}  tp=4  backend=ring  prefill_tokens=128

parameters: full block 11.80 M, per rank 2.95 M (25.0%; norms are replicated)

phase    dtype           max|TP - single| all-reduces  bytes sent/rank  ring formula
prefill  torch.float32          2.623e-06           2        1,572,864     1,572,864
decode   torch.float32          1.669e-06           2           12,288        12,288
prefill  torch.float64          3.553e-15           2        3,145,728     3,145,728
decode   torch.float64          3.442e-15           2           24,576        24,576

bare all-reduce latency on this machine (fp32, rank 0):
     1 tokens x 1024 =      4.0 KiB  ->    2.926 ms  ( 0.001 GB/s effective)
     8 tokens x 1024 =     32.0 KiB  ->    3.450 ms  ( 0.009 GB/s effective)
    64 tokens x 1024 =    256.0 KiB  ->    4.119 ms  ( 0.064 GB/s effective)
   512 tokens x 1024 =   2048.0 KiB  ->    9.724 ms  ( 0.216 GB/s effective)
```

TP=4 with KV replication (`gqa-replicate-toy`: 8 Q heads, 2 KV heads):

```
config=gqa-replicate-toy {'hidden': 512, 'heads': 8, 'kv_heads': 2, 'head_dim': 64, 'inter': 1408}  tp=4  backend=ring  prefill_tokens=128

parameters: full block 2.82 M, per rank 0.74 M (26.2%; norms are replicated)

phase    dtype           max|TP - single| all-reduces  bytes sent/rank  ring formula
prefill  torch.float32          2.027e-06           2          786,432       786,432
decode   torch.float32          9.537e-07           2            6,144         6,144
prefill  torch.float64          2.665e-15           2        1,572,864     1,572,864
decode   torch.float64          2.665e-15           2           12,288        12,288
```

The invalid case:

```
$ python modules/14-multi-gpu/code/tp_sim.py --tp 4 --no-save
[tp_sim] gloo unavailable here: makeDeviceForHostname(): unsupported gloo device
--tp 4 must divide heads (14) and intermediate (4864). Try --tp 2 or --config llama-toy.
```

### 5.3 Reading the results

- **Numerical equality.** FP32 max error 1–3e-6, FP64 3–4e-15: the TP block *is* the single-device block up to
  floating-point summation order. The FP64 rows are the proof (eight orders of magnitude smaller error when ε
  shrinks by eight orders), the FP32 rows are what you would see in practice. In BF16 (ε = 2⁻⁸) the same reordering
  produces differences around 1e-2 in individual activations, which is why greedy BF16 generations can diverge
  between TP=1 and TP=2 after many tokens.
- **Exactly 2 all-reduces per block,** in prefill and in decode.
- **Measured bytes equal the ring formula** to the byte — the ring implementation sends `2(p−1)/p · N` per rank.
- **Decode vs prefill traffic:** 7,168 B vs 917,504 B per block — a factor of T = 128. Prefill moves 128× the bytes
  but, in the latency table, costs only ~2–3× the time: small messages are latency-bound.
- **KV replication** shows up as 26.2% instead of 25% parameters per rank.

### 5.4 The same thing on real GPUs

🔒 **Requires: Linux or WSL2, 2 NVIDIA GPUs, NCCL.** Replace the queue ring with NCCL: initialise with
`torch.distributed.init_process_group("nccl")` under `torchrun`, move each shard to `cuda:{rank}`, and call
`dist.all_reduce` (which is what `tp_sim.py`'s `GlooComm` does on CPU). Alternatively, let Transformers do the slicing
with the same plan you just implemented by hand:

```bash
torchrun --nproc-per-node 2 tp_demo.py       # tp_demo.py from lesson 14.1 §5.1 (tp_plan="auto")
```

and compare against vLLM (`vllm serve Qwen/Qwen2.5-7B-Instruct --tensor-parallel-size 2`, unverified-here) by
measuring decode tok/s and TTFT at TP=1 and TP=2 with the P5 benchmark harness.

## 6. Performance implications

What the lab measures and what it predicts for real hardware:

| Quantity | This lab (CPU, Python queues) | Real GPUs (order of magnitude) |
|---|---|---|
| All-reduce fixed cost | ~0.8–1.1 ms (TP=2), ~2.9 ms (TP=4) | ~10–30 µs PCIe, ~3–10 µs NVLink (NCCL) |
| All-reduce bandwidth | ~0.6–0.8 GB/s | 10–25 GB/s PCIe, 100s of GB/s NVLink |
| Max error FP32 / BF16 | ~2e-6 / n.a. | ~1e-6 / ~1e-2 per element |
| Bytes per decode token per layer | 2 × `B·h·bytes` | same formula (FP16: 2 × 1,792 B for Qwen2.5-0.5B) |

The *formulae* carry over exactly; only α and β change. With this lab's α (~1 ms), TP for a 24-layer model would add
48 ms per token — far more than a single GPU spends on the whole 0.5B model — which is the extreme version of the
"tiny model + slow link = slower" result of lesson 14.3.

## 7. Experiments

1. **Error vs dtype.** Add `torch.bfloat16` to the dtype loop in `worker` and in `main` (keep the reference in the
   same dtype). Record the max error. *Expect*: ~1e-2 — ε grows from 2⁻²⁴ to 2⁻⁸. Then compute the reference in FP64
   and compare *both* BF16 results to it: TP and non-TP BF16 errors are of the same size; neither is "more correct".
2. **Prefill length sweep.** `--tokens 16, 128, 1024`. Check the bytes column scales linearly with T while the
   number of all-reduces stays 2.
3. **Latency floor vs p.** Run `--config llama-toy` with `--tp 2` and `--tp 4`. Fit α_ar and β (lesson 14.2 §4.2).
   *Expect*: α_ar roughly ∝ 2(p−1).
4. **Real weights.** Load layer 0 of Qwen2.5-0.5B with `safetensors.safe_open` from the HF cache
   (`model.layers.0.self_attn.q_proj.weight`, etc.; tensor names match the keys in this script) and pass them to
   `block`. Run through `tools/gpu_lock_run.py` because it touches a real checkpoint. *Expect*: same error magnitude.
5. **Add pipeline parallelism.** Stack 4 blocks; give ranks 0 and 1 two blocks each and pass the hidden state with
   `put/get`. Time it against TP for T = 1 and T = 128. Which costs more communication per token? (Answer: TP, 2 per
   layer vs 1 per stage boundary.)

## 8. Common mistakes

- **Mixing up row/column with the `nn.Linear` storage layout** (`[out, in]`): column-parallel slices stored rows.
- **Splitting K/V by a different rule than Q.** Rank r's query heads must see the KV heads they are grouped with.
- **Adding a row-parallel bias on every rank.** A bias after a row-parallel layer must be added once, after the
  all-reduce (otherwise it is counted `t` times). Qwen2's `o_proj` and `down_proj` have no bias, which is why our
  code can ignore it; Megatron's `RowParallelLinear` handles it explicitly.
- **Comparing BF16 TP output with an FP32 reference and calling it a bug.**
- **Deadlocking a hand-written ring.** Blocking sends with every rank sending first deadlocks for large messages;
  use buffered queues, non-blocking sends, or alternate send/receive order by rank parity.

## 9. Best practices

- Prove equivalence in FP64 first, then measure the practical FP32/BF16 error.
- Check divisibility of heads, KV heads and intermediate size before choosing TP; prefer TP degrees that divide the
  KV heads to avoid replicating the cache.
- Count communication in bytes *and* calls; the call count drives latency in decode.
- Keep simulation and real code identical except for the communicator — exactly what `block(..., all_reduce=...)`
  does — so that the simulation tests the real logic.

## 10. Knowledge checks

1. Why can the SwiGLU activation be computed with no communication between column-parallel `gate`/`up` and the
   row-parallel `down`?
2. In the TP=2 run, why is the decode bytes column exactly 7,168?
3. What would break if rank 1 got query heads 7–13 but KV head 0?
4. Why is the FP64 error not exactly zero?
5. With 8 query heads, 2 KV heads and TP=4, how many copies of each KV head exist across ranks?
6. *Exercise:* add a `--backend gloo` run on Linux/WSL2 (or a Mac) and confirm the outputs match the `ring` backend.

<details>
<summary>Answers</summary>

1. `silu(g) ⊙ u` is elementwise: channel `i` of the output needs only channel `i` of `g` and `u`. A rank that owns
   channels `[a, b)` of both can compute channels `[a, b)` of the activation, which is exactly the input slice its
   `down` rows need.
2. One decode token: `[1, 896]` FP32 = 3,584 B per all-reduce; ring with p=2 sends `2·1/2 = 1×` that per rank; two
   all-reduces → 7,168 B.
3. Query heads 7–13 belong to KV group 1. Using KV head 0 would compute attention against the wrong keys/values; the
   output would be wrong (not a rounding difference), and the error column would show values of order 1.
4. Different order of additions (two 448-term partial dot products summed vs one 896-term dot product), each
   rounded to FP64 — differences at the level of ε ≈ 1e-16 times the magnitudes involved.
5. Two: ranks 0 and 1 share KV head 0, ranks 2 and 3 share KV head 1 (`j = rank * Hkv // tp`).
6. `python tp_sim.py --backend gloo` should print identical byte counts (computed by formula in `GlooComm`) and max
   errors of the same magnitude; the latency table will show gloo's (much lower) fixed cost.

</details>

## References

- Shoeybi et al., *Megatron-LM*, 2019 (Section 3, Figure 3: MLP and self-attention partitioning). https://arxiv.org/abs/1909.08053
- NVIDIA Megatron-LM / Megatron-Core repository (`ColumnParallelLinear`, `RowParallelLinear`). https://github.com/NVIDIA/Megatron-LM
- PyTorch, *torch.distributed* and *Writing Distributed Applications with PyTorch*. https://pytorch.org/docs/stable/distributed.html ,
  https://pytorch.org/tutorials/intermediate/dist_tuto.html
- PyTorch, *Tensor Parallelism (torch.distributed.tensor.parallel)*. https://pytorch.org/docs/stable/distributed.tensor.parallel.html
- Hugging Face Transformers, *Tensor parallelism*. https://huggingface.co/docs/transformers/perf_infer_gpu_multi
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, 2023. https://arxiv.org/abs/2305.13245
- Goldberg, *What Every Computer Scientist Should Know About Floating-Point Arithmetic*, 1991. https://doi.org/10.1145/103162.103163

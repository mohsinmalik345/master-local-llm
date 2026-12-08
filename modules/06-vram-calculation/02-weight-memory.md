# Lesson 6.2 — Weight memory

> **Track notes:** `weight_breakdown.py` reads only tensor headers (GGUF and safetensors) and runs on every track,
> CPU included. Apple users: GGUF sizes are identical under Metal; MLX formats are covered in M05/M09.
> **Prerequisites:** Lesson 6.1; M05 (quantization formats, block scales, K-quants).
> **Effort:** 1.5 hours.

## 1. Learning objectives

1. Compute weight memory as `parameters × bits / 8` and convert between GB and GiB without error.
2. Explain, with numbers, every reason the real weight footprint is larger than that: block scales and zero-points,
   tensors kept in higher precision (embeddings, lm_head, norms, biases), tied embeddings stored twice,
   quantization-type fallbacks for awkward tensor shapes, alignment and padding, and the load-time spike.
3. Read the tensor-type breakdown of a GGUF file and of a safetensors checkpoint, and compute the *effective*
   bits per weight.
4. Know which parts of a model a given quantizer leaves unquantized (bitsandbytes, GPTQ/AWQ, GGUF).

## 2. Conceptual explanation

### 2.1 The first-order formula

A parameter is one number. Stored in a format with `b` bits, `N` parameters need

```
bytes = N × b / 8
```

| Format | bits/weight | 8.03 B params (Llama-3.1-8B) | 70.6 B params (Llama-3.1-70B) |
|---|---|---|---|
| FP32 | 32 | 32.1 GB = 29.9 GiB | 282 GB = 263 GiB |
| BF16 / FP16 | 16 | 16.1 GB = 14.96 GiB | 141 GB = 131 GiB |
| FP8 / INT8 | 8 | 8.0 GB = 7.5 GiB | 70.6 GB = 65.7 GiB |
| 4-bit (pure) | 4 | 4.0 GB = 3.7 GiB | 35.3 GB = 32.9 GiB |

This is the number people quote ("an 8B model in 4-bit is 4 GB"). It is always an **underestimate**. The rest of
the lesson is a list of corrections, each with its size.

### 2.2 Correction 1 — metadata: scales, zero-points, block headers

Quantized formats store small integers plus the information needed to turn them back into real numbers
(M05, Lesson 5.1): a **scale** (and sometimes a **zero-point** or **min**) per group of weights. The *effective*
bits per weight include it:

```
effective bits = (payload bits × group size + metadata bits) / group size
```

| Format | Layout | Effective bits/weight |
|---|---|---|
| llama.cpp Q8_0 | 32 × int8 + 1 FP16 scale = 34 bytes / 32 weights | **8.5** |
| Q4_0 | 32 × 4-bit + 1 FP16 scale = 18 bytes / 32 | **4.5** |
| Q4_1 | adds an FP16 min = 20 bytes / 32 | **5.0** |
| Q5_0 | 32 × 5-bit + FP16 scale = 22 bytes / 32 | **5.5** |
| Q4_K | 256-weight super-block: 128 B nibbles + 12 B 6-bit sub-scales/mins + 2 × FP16 = 144 B / 256 | **4.5** |
| Q6_K | 210 B / 256 | **6.5625** |
| bitsandbytes NF4 (double-quant) | 4 bits + 8-bit absmax per 64 + FP32 second-level scale per 256 blocks | **≈4.127** |
| bitsandbytes NF4 (no double-quant) | 4 bits + FP32 absmax per 64 | **4.5** |
| GPTQ / AWQ int4, group 128 | 4 bits + FP16 scale + 4-bit zero per 128 | **≈4.156** |

So a "4-bit" model is 4.13–5 bits per weight before anything else is counted: +3% to +25%.

### 2.3 Correction 2 — tensors that are not quantized

Not every tensor is quantized, and which ones are left alone depends on the tool:

- **Norm weights and biases** stay FP32/FP16 everywhere. Tiny (0.01% of Qwen2.5-0.5B), but always there.
- **Embedding and lm_head.** bitsandbytes, GPTQ and AWQ quantize only `nn.Linear` layers *inside* the blocks; the
  input embedding is not a Linear, and `lm_head` is skipped by default because quantizing it hurts quality the most.
  For a model with a large vocabulary these matrices are big: Llama-3.1-8B has 2 × 128,256 × 4,096 = **1.05 B
  parameters** in embedding + lm_head (13% of the model). In BF16 that is 1.96 GiB that does not shrink with NF4.
  This is why `llmlab.vram.WEIGHT_FORMATS` has the flag `quantizes_embeddings`.
- **GGUF** quantizes the embedding and output matrices too, but the K-quant "mixes" (`_M`, `_S`) deliberately give
  sensitive tensors **more** bits: in Q4_K_M, half of `attn_v` and `ffn_down` tensors and the output matrix are
  Q6_K. That is why Q4_K_M averages ≈4.85 bpw on Llama-class models, not 4.5.

### 2.4 Correction 3 — tied embeddings stored twice

Many small models **tie** the input embedding and the output projection (`"tie_word_embeddings": true`): one matrix,
used twice. Hugging Face stores it once. The GGUF converter writes both `token_embd.weight` and `output.weight`.
Qwen2.5-0.5B has 494 M parameters on the Hub but **630 M** in its GGUF (section 5): +136 M parameters, +27% of file
size. At run time llama.cpp keeps `token_embd` in CPU memory (row lookup) and `output` on the GPU, so the GPU still
holds ~494 M parameters' worth — by coincidence the same as the Hugging Face count.

### 2.5 Correction 4 — type fallbacks for awkward shapes

K-quants work on super-blocks of 256 values along a row. If a tensor's row length is not a multiple of 256,
llama.cpp cannot use a K-quant for it and **falls back** to a legacy type (Q4_K → Q5_0, Q6_K → Q8_0). Qwen2.5-0.5B
has hidden size 896 = 3.5 × 256, so almost every matrix falls back: its "Q4_K_M" file is **6.16 bits/weight**, not
4.85 (measured in section 5). Large models (hidden 4096, 5120, 8192) rarely hit this. Lesson: **for small models,
read the real file; do not trust the label.**

### 2.6 Correction 5 — alignment, padding, and engine-side copies

- GGUF aligns each tensor to 32 bytes; files carry a few MiB of metadata (tokenizer vocab, chat template).
- Some kernels **repack** weights into a GPU-friendly layout (Marlin for GPTQ/AWQ in vLLM; llama.cpp CPU repack for
  AVX2/ARM). Usually the same size, sometimes padded.
- Some engines keep a **dequantized copy** of small tensors or pad vocabulary to a multiple of 64/128 for tensor
  parallelism (vLLM pads `lm_head`).
- **LoRA adapters** loaded unmerged add their own (small) weights (M11).

### 2.7 Correction 6 — the loading spike (peak ≠ steady state)

What you need to *load* can exceed what you need to *run*:

- Transformers can materialise a tensor on the CPU, then copy it to the GPU. With `device_map` and safetensors it
  streams tensor by tensor, so the GPU peak is one tensor above steady state — but loading with `dtype=float32`
  by mistake doubles the BF16 footprint.
- **On-the-fly quantization** (bitsandbytes `load_in_4bit`, HQQ, Quanto) loads each weight in 16-bit, quantizes
  it on the GPU, and frees the original: the peak is steady state + the largest 16-bit tensor (the embedding, often
  0.5–2 GiB). On a small GPU that spike can OOM even though the quantized model would fit.
- llama.cpp memory-maps the file (`CPU_Mapped`) and copies to VRAM: no GPU spike, but the host page cache holds
  the file.

### 2.8 MoE: memory follows total parameters, speed follows active ones

A Mixture-of-Experts model must hold **all** experts in memory even though each token uses only a few
(Qwen3-30B-A3B: 30.5 B total, 3.3 B active; DeepSeek-V3: 671 B total, 37 B active). Weight memory uses total
parameters; the bytes *read per token* (decode speed) use active parameters. Expert offloading (llama.cpp
`--override-tensor` / `-ot` to keep experts in CPU RAM, `--n-cpu-moe`) trades one for the other.

## 3. Internal mechanics

### 3.1 Anatomy of a decoder's parameters

For a Llama/Qwen-style model with hidden size `h`, `L` layers, `H` query heads, `H_kv` KV heads of width `d`, MLP
width `i` and vocabulary `V`:

```
per layer:
  attention   q_proj  h × H·d          k_proj  h × H_kv·d      v_proj  h × H_kv·d      o_proj  H·d × h
  MLP         gate    h × i            up      h × i           down    i × h
  norms       2 × h
embedding     V × h
lm_head       V × h    (absent if tied)
final norm    h
```

For Qwen2.5-0.5B (h = 896, L = 24, H = 14, H_kv = 2, d = 64, i = 4864, V = 151,936, tied):

```
attention / layer = 896·896 + 2·896·128 + 896·896           =  1,835,008
MLP / layer       = 3 · 896 · 4864                          = 13,074,432
norms / layer     = 2 · 896                                 =      1,792
24 layers (attention + MLP + norms)                         = 357,869,568
embedding (tied)  = 151,936 · 896                           = 136,134,656
final norm                                                  =        896
q/k/v biases (Qwen2 uses them): 24 · (896 + 128 + 128)      =     27,648
total                                                       = 494,032,768   ← the published count, exactly
```

Note the proportions: the embedding is **28%** of this small model, the MLPs 63%, attention 9%. In Llama-3.1-70B the
embedding + lm_head are 3%. The smaller the model and the larger the vocabulary, the more "quantizes embeddings
or not" matters.

### 3.2 Where each runtime puts the weights

| Runtime | Weights on GPU | Notes |
|---|---|---|
| Transformers (`.to("cuda")`) | everything | `device_map="auto"` can spill layers to CPU/disk (M10) |
| llama.cpp `-ngl 99` | all repeating layers + `output` | `token_embd` stays in host memory (a row gather is cheap on the CPU) |
| llama.cpp `-ngl k` | the last *k* layers | remaining layers run on the CPU |
| vLLM | everything, sharded across GPUs with tensor parallelism | vocabulary padded for TP |

## 4. Mathematics

### 4.1 Effective bits of a mixed file

If a file contains tensor groups `g` with `N_g` parameters at `b_g` bits:

```
b_eff = Σ_g N_g · b_g / Σ_g N_g          bytes = Σ_g N_g · b_g / 8
```

### 4.2 Quantizers that skip the embedding

```
bytes = (N − N_emb) · b / 8 + N_emb · 16 / 8          N_emb = V·h·(1 if tied else 2)
```

Worked example — Llama-3.1-8B with bitsandbytes NF4 (`b` = 4.127):

```
N_emb = 2 × 128,256 × 4,096         = 1,050,673,152
(8.03e9 − 1.0507e9) × 4.127 / 8      = 3.600e9 bytes
1.0507e9 × 2                         = 2.101e9 bytes
total                                = 5.70e9 bytes = 5.31 GiB     (vs 3.86 GiB if everything were 4.127 bits)
```

The embedding and lm_head are 13% of the parameters but **37%** of the NF4 model's bytes.

### 4.3 Worked example — Qwen2.5-0.5B GGUF files, predicted vs real

| File | Naive (`494 M × bpw / 8`) | Real tensor bytes | Why |
|---|---|---|---|
| fp16 | 942 MiB | 1,202 MiB | output.weight duplicated (+260 MiB) |
| q8_0 | 501 MiB (8.5 bpw) | 639 MiB | duplicate output; everything else exactly 8.5 bpw |
| q4_k_m | 286 MiB (4.85 bpw) | 463 MiB | duplicate output **and** Q5_0/Q8_0 fallbacks: 6.16 bpw |

## 5. Practical implementation

`code/weight_breakdown.py` reads only tensor headers (the GGUF reader from the `gguf` package, and the 8-byte length
+ JSON header of a safetensors file):

```bash
python modules/06-vram-calculation/code/weight_breakdown.py
```

Output on the reference machine:

```
== qwen2.5-0.5b-instruct-fp16.gguf: file 1207.8 MiB, tensors 1202.1 MiB, 630.2M params -> 16.002 effective bits/weight
   F16     170 tensors    630.1M params   1201.8 MiB  (16.000 bpw)
   F32     121 tensors      0.1M params      0.3 MiB  (32.000 bpw)
   llmlab weight_bytes(Qwen2.5-0.5B, 'fp16') = 942.3 MiB (-21.6% vs the real tensors)
== qwen2.5-0.5b-instruct-q8_0.gguf: file 644.4 MiB, tensors 638.7 MiB, 630.2M params -> 8.503 effective bits/weight
   Q8_0    170 tensors    630.1M params    638.5 MiB  (8.500 bpw)
   F32     121 tensors      0.1M params      0.3 MiB  (32.000 bpw)
   llmlab weight_bytes(Qwen2.5-0.5B, 'q8_0') = 500.6 MiB (-21.6% vs the real tensors)
== qwen2.5-0.5b-instruct-q4_k_m.gguf: file 468.6 MiB, tensors 463.0 MiB, 630.2M params -> 6.163 effective bits/weight
   Q5_0    133 tensors    388.0M params    254.4 MiB  (5.500 bpw)
   Q8_0     13 tensors    137.5M params    139.3 MiB  (8.500 bpw)
   Q6_K     12 tensors     52.3M params     40.9 MiB  (6.562 bpw)
   Q4_K     12 tensors     52.3M params     28.1 MiB  (4.500 bpw)
   F32     121 tensors      0.1M params      0.3 MiB  (32.000 bpw)
   llmlab weight_bytes(Qwen2.5-0.5B, 'q4_k_m') = 285.6 MiB (-38.3% vs the real tensors)

== Qwen/Qwen2.5-0.5B-Instruct model.safetensors header
   BF16 linear           168 tensors    357.8M params    682.5 MiB
   BF16 embedding          1 tensors    136.1M params    259.7 MiB
   BF16 norm/bias        121 tensors      0.1M params      0.3 MiB
   total 942.3 MiB
```

Reading it:

- **Safetensors = the formula, exactly.** 494 M params × 2 bytes = 942.3 MiB; `llmlab.vram.weight_bytes` agrees to
  the MiB. For Transformers the weight term is exact.
- **GGUF adds `output.weight`.** 630.2 M vs 494.0 M parameters. The two 151,936 × 896 matrices are the
  `token_embd` (kept on CPU at run time) and `output` (on GPU).
- **"Q4_K_M" is mostly Q5_0 here.** Only 12 tensors (the ones whose rows are 4864 long, `ffn_down`: 4864 = 19 × 256)
  could use Q4_K/Q6_K. The 896-wide tensors fell back to Q5_0 (including `token_embd`); the tensors the recipe wants
  in Q6_K — `output.weight` and half of the `attn_v` tensors — fell back to Q8_0 (137.5 M parameters = the 136.1 M
  output matrix + 12 × 0.115 M `attn_v`). Effective 6.16 bpw. On Llama-3.1-8B (all dimensions multiples of 256) the same recipe gives ≈4.85.
- **`llmlab`'s error is −22% to −38% for this file — and that is the point of the lesson.** The estimator's
  per-format bpw values are Llama-class averages; for small models with odd dimensions, measure the file.

Run it on your own GGUF files: `--gguf path/to/model.gguf --format q4_k_m`.

## 6. Performance implications

- **Weights dominate decode speed.** Single-stream decode reads every active weight once per token: a 4.5 GiB
  Q4_K_M 8B model on a 192 GB/s laptop GPU is capped at ≈192e9 / 4.87e9 ≈ 39 tok/s before the KV cache is even
  counted (M03, Lesson 3.4). Fewer weight bytes → proportionally faster decode, which is why 4-bit decodes faster
  than FP16 even though dequantization costs arithmetic.
- **Prefill is compute-bound**, so weight bytes matter less there; dequantization overhead can make 4-bit prefill
  *slower* than FP16 on GPUs with fast FP16 tensor cores (Lesson 5.2, part D).
- **Accuracy:** each correction above that keeps a tensor in higher precision exists because quantizing it hurts:
  embeddings/lm_head and `attn_v`/`ffn_down` are the most sensitive tensors (M05, M12).
- **Load time** ∝ file size / disk bandwidth: a 40 GiB file from a 3 GB/s NVMe takes ≥ 14 s, from a 100 MB/s network
  share ≥ 7 minutes.

## 7. Experiments

1. **Predict, then measure.** For three GGUF files you have, predict the size with `vram.weight_bytes`, then run
   `weight_breakdown.py`. Explain each gap using the corrections above.
2. **Embedding share.** For Qwen2.5-0.5B, 7B and Llama-3.1-8B (`vram.EXAMPLES`), compute
   `embedding_params / params`. Predict which model loses the most from "bitsandbytes does not quantize embeddings".
3. **Fallback hunt.** Quantize the FP16 GGUF yourself (`llama-quantize ... Q4_K_M`) and read the log: llama.cpp
   prints the fallback warnings for 896-wide tensors.
4. **Load spike.** Load Qwen2.5-0.5B with `BitsAndBytesConfig(load_in_4bit=True)` inside `llmlab.measure.cuda_memory()`
   and compare `peak_gb` with `end_gb`. The difference is the load-time spike.

## 8. Common mistakes

- Quoting "4 bits = half a byte" for a format that is really 4.5–6 bits.
- Using the Hub parameter count for a GGUF of a tied-embedding model (27% low for Qwen2.5-0.5B).
- Forgetting that bitsandbytes/GPTQ/AWQ keep embedding + lm_head in 16-bit.
- Expecting a MoE model's memory to follow its *active* parameter count.
- Loading in FP32 by accident (old `torch_dtype` habits; in transformers 5 pass `dtype=torch.bfloat16` or
  `dtype="auto"`).
- Measuring file size in GB and VRAM in GiB.

## 9. Best practices

- For any file you already have, **the file size is the best weight estimate** (± the duplicated embedding that
  llama.cpp keeps on the CPU).
- Before downloading, use the safetensors index (`model.safetensors.index.json` has `total_size`) or the GGUF file
  size listed on the Hub.
- Use `llmlab.vram.weight_bytes` for planning across formats, knowing that K-quant mixes are averages.
- Keep 1–2 GiB free above steady state if you quantize at load time.

## 10. Knowledge checks

1. Why is Q8_0 8.5 bits per weight and not 8?
2. Llama-3.1-8B with GPTQ int4 g128 (4.156 bpw), embeddings kept in BF16: weight memory in GiB?
3. Why does Qwen2.5-0.5B's Q4_K_M file average 6.16 bpw?
4. A model card says "30B-A3B". How much memory do the weights need in Q4_K_M (≈4.85 bpw), and how many bytes are
   read per decoded token?
5. *Exercise:* modify `weight_breakdown.py` to print the 10 largest tensors of a GGUF with their types.
6. *Exercise:* write a function `effective_bpw(path)` that returns 8 × tensor bytes / parameters for a GGUF file,
   and assert it is 8.5 ± 0.01 for a Q8_0 file.

<details><summary>Answers</summary>

1. Every block of 32 int8 values carries one FP16 scale: (32 × 8 + 16) / 32 = 8.5 bits.
2. N_emb = 1.0507 B. (8.03e9 − 1.0507e9) × 4.156/8 + 1.0507e9 × 2 = 3.626e9 + 2.101e9 = 5.727e9 B ≈ 5.33 GiB.
3. Its hidden size (896) is not a multiple of the 256-value K-quant super-block, so most tensors fall back to Q5_0
   (5.5 bpw); the output matrix and half of `attn_v` (meant for Q6_K) go to Q8_0 (8.5 bpw); and the tied embedding
   is stored twice.
4. Total 30.5 B × 4.85 / 8 ≈ 18.5 GB ≈ 17.2 GiB in memory; per token only the active ≈3.3 B parameters are read,
   ≈2.0 GB (plus the KV cache) — so it decodes like a 3B model but needs the memory of a 30B one.
5. Sort `reader.tensors` by `n_bytes` and print `name`, `tensor_type.name`, `shape`, `n_bytes`.
6. ```python
   from gguf import GGUFReader
   def effective_bpw(path):
       r = GGUFReader(str(path))
       return 8 * sum(int(t.n_bytes) for t in r.tensors) / sum(int(t.n_elements) for t in r.tensors)
   assert abs(effective_bpw(".../qwen2.5-0.5b-instruct-q8_0.gguf") - 8.5) < 0.01
   ```
</details>

## References

- llama.cpp quantization types and K-quants (PR #1684 introduced k-quants), https://github.com/ggml-org/llama.cpp/pull/1684
- GGUF specification, https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (NF4, double quantization), https://arxiv.org/abs/2305.14314
- Frantar et al., *GPTQ* (2022), https://arxiv.org/abs/2210.17323 ; Lin et al., *AWQ* (2023), https://arxiv.org/abs/2306.00978
- Hugging Face safetensors format, https://huggingface.co/docs/safetensors
- Qwen2.5 model card, https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

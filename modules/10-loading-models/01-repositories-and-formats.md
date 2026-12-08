# Lesson 10.1 — Model repositories & file formats

> **Track notes:** Every track. The scripts read file headers only (no model load, no GPU). Paths shown are the
> Windows reference machine's; on Linux/macOS the Hugging Face cache is `~/.cache/huggingface/hub`.
> **Prerequisites:** 5.5 (GGUF quant types), 9.1, 9.4. **Effort:** 2 h.

## 1. Learning objectives

1. Name every file in a Hugging Face model repository and say which program reads it and what breaks if it is
   wrong or missing.
2. Explain the difference between PyTorch pickle checkpoints and safetensors at the byte level, demonstrate the
   pickle code-execution risk, and know what `weights_only=True` does and does not protect against.
3. Read a GGUF file's structure and metadata and relate them to the HF files they replace.
4. Explain `architectures` / `model_type` and how Transformers maps them to code, and handle `trust_remote_code`
   safely.

## 2. Conceptual explanation

A model is two things: **an architecture** (code: what operations, in what order) and **parameters** (numbers).
File formats differ in where they keep each piece and in what else they bundle (tokenizer, chat template,
generation defaults).

### 2.1 A Hugging Face repository

A Hub repo is a git repository (large files stored via LFS/Xet). The course model's snapshot, listed by
[`code/inspect_model_files.py`](code/inspect_model_files.py):

```
HF snapshot: C:\Users\<you>\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B-Instruct\snapshots\7ae557604adf67be50417f59c2c2f167def9a775
  .gitattributes                    0.00 MiB
  config.json                       0.00 MiB
  generation_config.json            0.00 MiB
  LICENSE                           0.01 MiB
  merges.txt                        1.59 MiB
  model.safetensors               942.32 MiB
  README.md                         0.00 MiB
  tokenizer.json                    6.71 MiB
  tokenizer_config.json             0.01 MiB
  vocab.json                        2.65 MiB
```

| File | Read by | Contains | If wrong |
|---|---|---|---|
| `config.json` | `AutoConfig` → model class | `architectures`, `model_type`, sizes (`hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `intermediate_size`, `vocab_size`), `rope_theta`, `max_position_embeddings`, `tie_word_embeddings`, `torch_dtype`, optional `quantization_config` | shape mismatch at load, or silently wrong outputs (e.g. wrong `rope_theta`) |
| `generation_config.json` | `generate()`, vLLM (`--generation-config auto`) | default sampling, EOS ids | different outputs between engines (Lesson 9.4) |
| `model.safetensors` (or `model-0000X-of-0000N.safetensors` + `model.safetensors.index.json`) | loader | tensors | — |
| `tokenizer.json` | `tokenizers` (fast tokenizer) | the complete tokenizer: normalizer, pre-tokenizer, BPE vocab + merges, special tokens | garbage tokens |
| `vocab.json` + `merges.txt` | slow (Python) tokenizer | BPE vocab and merge rules (redundant with `tokenizer.json`) | — |
| `tokenizer_config.json` | `AutoTokenizer` | tokenizer class, special tokens (`eos_token`, `pad_token`), `model_max_length`, and often **`chat_template`** | wrong stop token → model never stops; wrong template → degraded answers |
| `chat_template.jinja` | `AutoTokenizer` (newer repos) | the chat template as a separate file | same |
| `README.md` | humans, the Hub | model card: license, intended use, eval results, prompt format | — |
| `*.py` (some repos) | `trust_remote_code=True` | custom architecture code | arbitrary code execution (Section 3.4) |

The course model's key metadata:

```
config.json: {'architectures': ['Qwen2ForCausalLM'], 'model_type': 'qwen2', 'hidden_size': 896, 'num_hidden_layers': 24,
              'num_attention_heads': 14, 'num_key_value_heads': 2, 'vocab_size': 151936, 'tie_word_embeddings': True,
              'max_position_embeddings': 32768, 'torch_dtype': 'bfloat16', 'dtype': None}
generation_config.json: {'bos_token_id': 151643, 'pad_token_id': 151643, 'do_sample': True, 'eos_token_id': [151645, 151643],
                         'repetition_penalty': 1.1, 'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'transformers_version': '4.37.0'}
chat template: 2507 characters of Jinja; eos_token='<|im_end|>', pad_token='<|endoftext|>'
```

### 2.2 `architectures` and `model_type`

- `model_type: "qwen2"` selects the config class (`Qwen2Config`) and the family of model classes from
  Transformers' registry (`transformers/models/qwen2/`).
- `architectures: ["Qwen2ForCausalLM"]` names the head-specific class the checkpoint was saved from. `AutoModelFor
  CausalLM` uses `model_type` to find `Qwen2ForCausalLM`.
- Other engines key on the same strings: llama.cpp's `convert_hf_to_gguf.py` maps `Qwen2ForCausalLM` to its GGUF
  architecture `qwen2`; vLLM maps `architectures[0]` to its own optimized implementation. A brand-new architecture
  therefore works in Transformers on release day (or via remote code) and in other engines only after someone
  ports it.

### 2.3 Chat templates

Instruct models are trained on conversations rendered in a specific format. Qwen2.5 uses **ChatML**:

```
<|im_start|>system
You are a concise assistant.<|im_end|>
<|im_start|>user
What is a KV cache? Answer in one sentence.<|im_end|>
<|im_start|>assistant
```

The template is a **Jinja** program stored in `tokenizer_config.json` (or `chat_template.jinja`) and rendered by
`tokenizer.apply_chat_template(messages, add_generation_prompt=True)`. Qwen's template also **injects a default
system prompt** ("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.") when you send none, and
handles tool calls. GGUF copies the same Jinja text into `tokenizer.chat_template` (2,509 characters in our file;
2,507 in the HF repo — a trailing-whitespace difference), llama-server renders it with its own Jinja engine,
and Ollama re-expresses it as a Go template (Lesson 9.2). Three renderers of "the same" template is a classic
source of subtle differences — Lesson 9.6 checks prompt-token counts to prove they agree.

## 3. Internal mechanics

### 3.1 PyTorch pickle checkpoints (`pytorch_model.bin`, `.pt`, `.pth`, `.ckpt`)

`torch.save(obj, f)` writes a **zip archive** containing `data.pkl` (a Python *pickle* of the object structure)
and one raw file per tensor storage. A pickle is not data; it is a **program** for a small stack machine: opcodes
such as `GLOBAL module name` (import an object), `REDUCE` (call it with arguments), `BUILD`, `SETITEM`. Rebuilding
a tensor calls `torch._utils._rebuild_tensor_v2(storage, offset, size, stride)`. Nothing stops a file from calling
`os.system` instead. **Loading an untrusted pickle with the full unpickler is running an untrusted program.**

Mitigations, from weakest to strongest:

1. **`torch.load(f, weights_only=True)`** — a restricted unpickler that only allows an allow-list of globals
   (tensor rebuild functions, basic containers, dtypes). It is the **default since PyTorch 2.6**; before that you had
   to opt in. It has had bypass bugs: CVE-2025-32434 allowed remote code execution through `torch.load` even with
   `weights_only=True` in PyTorch ≤ 2.5.1 (fixed in 2.6.0). Keep PyTorch current.
2. **Scanning** — tools like `picklescan` (used by the Hub) or `modelscan` list the globals a pickle imports and
   flag dangerous ones. Heuristic; obfuscation exists.
3. **Don't use pickle**: safetensors.

### 3.2 safetensors

The whole format:

```
┌────────────┬──────────────────────────────────────────┬──────────────────────────────────┐
│ 8 bytes    │ N bytes of UTF-8 JSON header             │ raw tensor bytes, back to back   │
│ N (uint64, │ {"name": {"dtype": "BF16",               │ (little-endian, row-major,       │
│ little-end)│   "shape": [151936, 896],                │  no padding beyond alignment)    │
│            │   "data_offsets": [0, 272269312]}, ...,  │                                  │
│            │  "__metadata__": {"format": "pt"}}       │                                  │
└────────────┴──────────────────────────────────────────┴──────────────────────────────────┘
```

- **No code**, only a JSON index and bytes: loading cannot execute anything.
- **Zero-copy / lazy**: a loader memory-maps the file and reads only the byte ranges it needs — a tensor-parallel
  rank loads only its slice; Transformers streams tensors straight to the target device.
- **Framework-neutral**: PyTorch, JAX, MLX, Rust and C++ engines read it.
- Our checkpoint: 290 tensors, 494,032,768 parameters, all BF16, 942.3 MiB of data:

```
safetensors: 290 tensors, 494,032,768 parameters, dtypes {'BF16': 494032768}, 942.3 MiB of tensor data
  model.embed_tokens.weight: BF16 [151936, 896] bytes [0, 272269312]
  model.layers.0.input_layernorm.weight: BF16 [896] bytes [272269312, 272271104]
  model.layers.0.mlp.down_proj.weight: BF16 [896, 4864] bytes [272271104, 280987392]
  model.layers.0.mlp.gate_proj.weight: BF16 [4864, 896] bytes [280987392, 289703680]
```

Note: no `lm_head.weight` exists — `tie_word_embeddings: true` means the LM head reuses `embed_tokens`. The
embedding matrix is 136 M parameters, **27.5 %** of this small model.

### 3.3 GGUF

```
┌──────────────────────────── header ────────────────────────────┐
│ magic "GGUF" (4 B) │ version uint32 (3) │ tensor_count uint64 │ metadata_kv_count uint64 │
├──────────────────────── metadata key/values ────────────────────┤
│ general.architecture = "qwen2", qwen2.block_count = 24, qwen2.attention.head_count_kv = 2,
│ qwen2.rope.freq_base = 1e6, tokenizer.ggml.model = "gpt2", tokenizer.ggml.tokens = [151936 strings],
│ tokenizer.ggml.merges = [...], tokenizer.ggml.eos_token_id = 151645, tokenizer.chat_template = "...",
│ general.file_type = 15 (MOSTLY_Q4_K_M), general.quantization_version = 2, ...
├──────────────────────── tensor infos ───────────────────────────┤
│ for each tensor: name, n_dims, dims[], ggml type (Q5_0, Q4_K, Q6_K, Q8_0, F32, ...), offset
├──── padding to general.alignment (default 32 bytes) ────────────┤
│ tensor data (quantized blocks)                                  │
└─────────────────────────────────────────────────────────────────┘
```

GGUF bundles what an HF repo spreads over five files: config → `qwen2.*` keys, tokenizer.json → `tokenizer.ggml.*`,
chat template → `tokenizer.chat_template`, weights → quantized tensors (llama.cpp names: `blk.0.attn_q.weight`
instead of `model.layers.0.self_attn.q_proj.weight`). It does **not** carry `generation_config.json` sampling
defaults; each engine applies its own. It is mmap-friendly and, like safetensors, contains no executable code
(though malformed headers have caused parser vulnerabilities in the past — keep llama.cpp updated).

Our Q4_K_M file, as the script prints it:

```
GGUF: qwen2.5-0.5b-instruct-q4_k_m.gguf (468.6 MiB)
  general.architecture                       qwen2
  general.size_label                         630M
  qwen2.block_count                          24
  qwen2.context_length                       32768
  qwen2.embedding_length                     896
  qwen2.feed_forward_length                  4864
  qwen2.attention.head_count                 14
  qwen2.attention.head_count_kv              2
  qwen2.rope.freq_base                       1000000.0
  general.file_type                          15
  tokenizer.ggml.model                       gpt2
  tokenizer.ggml.eos_token_id                151645
  tokenizer.ggml.add_bos_token               False
  tokenizer.chat_template                    (2509 chars)

  tensor group                params      MiB bits/weight  types
  output.weight          136,134,656    137.9        8.50  {'Q8_0': 1}
  token_embd.weight      136,134,656     89.3        5.50  {'Q5_0': 1}
  blk.*                  357,897,216    235.8        5.53  {'F32': 120, 'Q6_K': 12, 'Q5_0': 132, 'Q8_0': 12, 'Q4_K': 12}
  output_norm.weight             896      0.0       32.00  {'F32': 1}
  TOTAL                  630,167,424    463.0        6.16
```

`general.size_label 630M`: the converter stored the tied embedding twice (`token_embd` and `output`), so the GGUF
counts 630 M parameters for a 494 M model. The F32 tensors are the norms and biases (Qwen2 has q/k/v biases) —
tiny, kept in full precision.

### 3.4 `trust_remote_code`

If an architecture is not (yet) in Transformers, the repo can ship Python files (`modeling_xyz.py`,
`configuration_xyz.py`) and point to them from `config.json` (`"auto_map": {"AutoModelForCausalLM":
"modeling_xyz.XyzForCausalLM"}`). `from_pretrained(..., trust_remote_code=True)` **downloads and imports that code**
— it runs with your user's permissions, can read your files and tokens, and can change with every repo update.

Safe practice:

1. Prefer the native Transformers implementation if one exists (check `transformers/models/`); many models move
   in-tree after release, and then `trust_remote_code` is unnecessary.
2. **Read the code** you are about to run (it is in the repo's Files tab), at the exact commit.
3. **Pin the revision**: `from_pretrained(repo, trust_remote_code=True, revision="<commit sha>")` — otherwise a
   later push to the repo runs new, unreviewed code on your machine.
4. Run untrusted models in a container/VM without credentials (no `HF_TOKEN`, no cloud keys).
5. Never combine `trust_remote_code=True` with an unpinned community fork of a popular model.

## 4. Mathematics

**Checkpoint size from parameters.** `bytes = Σ_tensors numel × bytes_per_element`. Qwen2.5-0.5B in BF16:
`494,032,768 × 2 = 988,065,536 B = 942.3 MiB` — exactly the safetensors data size (header 30 KiB).

**GGUF effective bits per weight.** `bpw = 8 × bytes / params`: `8 × 463.0 MiB × 2^20 / 630,167,424 = 6.16`.
Per block type (Lesson 5.5): Q8_0 = 34 B / 32 weights = 8.5 bpw; Q5_0 = 22 B / 32 = 5.5 bpw; Q4_K = 144 B / 256 =
4.5 bpw; Q6_K = 210 B / 256 = 6.5625 bpw. Check: `token_embd` 136,134,656 × 5.5 / 8 = 93.6 MB = 89.3 MiB ✓.

**Why the "Q4_K_M" is 6.16 bpw here.** K-quant super-blocks are 256 weights *along a row*. A row of the attention
and up/gate projections has 896 elements (`hidden_size`), and 896 / 256 = 3.5 — not an integer — so those tensors
cannot use Q4_K/Q6_K and fall back to Q5_0 (the 32-weight fallback the quantizer chooses for K-quant targets).
The down projections (rows of 4,864 = 19 × 256) can. On Llama-class models (`hidden_size` 4096 = 16 × 256),
Q4_K_M averages ~4.8–4.9 bpw. Always compute bpw from the actual file.

**The tied-embedding cost.** Storing `output` separately at Q8_0 adds 137.9 MiB (30 % of the file) and is read on
every decode step (the LM head is a full matmul), while `token_embd` is only looked up (one row per token).

## 5. Practical implementation

### 5.1 Inspect files without loading

```bash
~/llm-lab/venv/Scripts/python modules/10-loading-models/code/inspect_model_files.py
# another GGUF:
~/llm-lab/venv/Scripts/python modules/10-loading-models/code/inspect_model_files.py --gguf ~/llm-lab/models/gguf/qwen2.5-0.5b-instruct-q8_0.gguf
```

The full output on the reference machine is quoted in Sections 2.1, 3.2 and 3.3. The safetensors part uses only
`struct` and `json` (`read_safetensors_header()` is 6 lines): reading the format really is that simple. The GGUF
part uses the `gguf` package that ships with llama.cpp (`GGUFReader`).

### 5.2 The pickle risk, demonstrated safely

[`code/pickle_safety_demo.py`](code/pickle_safety_demo.py) saves a checkpoint containing an object whose
`__reduce__` returns `(print, ("...",))`, then loads it both ways, scans the pickle opcodes, and contrasts it with
safetensors.

```bash
~/llm-lab/venv/Scripts/python modules/10-loading-models/code/pickle_safety_demo.py
```

Output on the reference machine:

```
torch 2.8.0+cu128

1) torch.load(weights_only=False):
    !!! code embedded in the checkpoint just executed inside torch.load !!!

2) torch.load(weights_only=True):
    refused: UnpicklingError: Weights only load failed. This file can still be loaded, to do so you have two options, do those steps only if you trust the source of the checkpo

3) globals referenced by the pickle inside the checkpoint:
    __builtin__.print   <-- not a tensor rebuild function: SUSPICIOUS
    collections.OrderedDict
    torch.FloatStorage
    torch._utils._rebuild_tensor_v2

4) safetensors:
    header (72 bytes of JSON): {"layer.weight":{"dtype":"F32","shape":[4,4],"data_offsets":[0,64]}}
    then 64 bytes of raw float32 data; load_file -> ['layer.weight']
```

The print ran **during `torch.load`**, before your code ever saw the result. Replace `print` with `os.system` and
the file owns your account. With `weights_only=True` (PyTorch ≥ 2.6 default) the unpickler refused `print`; the
scan shows exactly why: a legitimate tensor checkpoint references only `torch.*` rebuild functions and
`collections.OrderedDict`.

### 5.3 Convert a pickle checkpoint you trust to safetensors

```python
import torch
from safetensors.torch import save_file
sd = torch.load("pytorch_model.bin", weights_only=True, map_location="cpu")   # refuses non-tensor objects
save_file({k: v.contiguous() for k, v in sd.items()}, "model.safetensors", metadata={"format": "pt"})
```

Tied weights (two names, one storage) must be de-duplicated before `save_file` — `model.save_pretrained()` in
Transformers handles that and writes safetensors by default.

## 6. Performance implications

| Property | Pickle (.bin) | safetensors | GGUF |
|---|---|---|---|
| Executes code on load | possible (mitigated by `weights_only`) | no | no |
| Lazy / mmap loading | no (unpickle reads everything) | yes | yes |
| Partial loading (one shard, one TP slice) | no | yes (byte ranges) | yes |
| Carries tokenizer / template | no | no (separate files) | yes |
| Quantized formats | whatever tensors you pickle | int/float tensors + `quantization_config` (GPTQ, AWQ, FP8 packing) | native block quants (Q2_K…Q8_0, IQ*) |
| Read by | PyTorch | Transformers, vLLM, SGLang, TRT-LLM, MLX, candle, … | llama.cpp, Ollama, LM Studio, (Transformers dequantizes) |

Load time: safetensors from a warm OS page cache loads ~1 GiB in well under a second of I/O on an NVMe SSD; the
4–8 s "load" times you see in Transformers are mostly Python/model construction and CUDA initialization
(Lesson 10.4 measures each way).

## 7. Experiments

1. Run the inspector on the Q8_0 and F16 GGUFs. Predict each total size from bpw before running.
2. Write a 20-line script that lists, for every tensor in `model.safetensors`, its share of total bytes; plot the
   cumulative curve. What fraction are embeddings?
3. `pip download`-free experiment: run `picklescan`-style scanning (`globals_in_pickle`) on a `pytorch_model.bin`
   from any older repo already in your cache.
4. Render the same two-turn conversation with `tokenizer.apply_chat_template` and with llama-server's
   `POST /apply-template` (Lesson 9.1); diff the strings.

## 8. Common mistakes

- `torch.load(..., weights_only=False)` on files from the internet (often suggested by error messages!).
- Assuming a `.safetensors` file is safe *and* the repo is safe: the repo may still require `trust_remote_code`.
- `trust_remote_code=True` without `revision=` pinning.
- Ignoring `generation_config.json` when comparing engines.
- Copying only `model.safetensors` and the config but not `tokenizer_config.json`/`chat_template.jinja` — the model
  loads and answers badly.
- Judging a GGUF's size by its quant name.

## 9. Best practices

- Prefer safetensors everywhere; convert trusted legacy checkpoints once.
- Keep `torch` ≥ 2.6 (weights_only default, CVE-2025-32434 fix).
- Record repo id + commit hash + file names + sha256 of weight files with every experiment.
- Read the model card for license, prompt format and known issues before downloading.
- For GGUF, prefer files produced by the model author or well-known converters, and check `general.*` metadata.

## 10. Knowledge checks

1. Which file controls the default sampling of `generate()`, and which engines honor it?
2. Why can loading a `.bin` file execute code while loading a `.safetensors` file cannot?
3. What does `weights_only=True` allow, and why is it not a complete defense?
4. Compute the BF16 checkpoint size of a model with 7.62 B parameters. How big is a Q8_0 GGUF of it?
5. Why does our Q4_K_M GGUF report 630 M parameters?
6. *Exercise:* extend `inspect_model_files.py` to verify that every tensor in the safetensors header has
   `data_offsets[1] − data_offsets[0] == numel × bytes_per_dtype` and that offsets are contiguous.

<details>
<summary>Answers</summary>

1. `generation_config.json`; Transformers' `generate()` and vLLM (with `--generation-config auto`, the default).
   llama.cpp and Ollama use their own defaults (GGUF does not carry it).
2. `.bin` is a zip with a pickle, and unpickling executes the pickle's opcodes, including imports and calls of
   arbitrary functions; safetensors is a JSON header plus raw bytes interpreted only as numbers.
3. An allow-list of globals needed to rebuild tensors and plain containers; it has had bypass bugs (e.g.
   CVE-2025-32434 in ≤ 2.5.1) and does not protect against `weights_only=False` calls, `trust_remote_code`, or
   malicious-but-valid weights (backdoored models).
4. `7.62e9 × 2 B = 15.24 GB = 14.2 GiB`; Q8_0 at 8.5 bpw: `7.62e9 × 8.5 / 8 = 8.1 GB = 7.5 GiB` (slightly more
   if the tied/untied embeddings are stored separately).
5. The tied embedding matrix (136 M) is stored twice — as `token_embd` and as `output` — so 494 M + 136 M = 630 M.
6. Iterate `read_safetensors_header(f).items()` sorted by offset; assert `end - start == prod(shape) *
   DTYPE_BYTES[dtype]` and `start == previous_end`.

</details>

## References

- safetensors format and docs: https://github.com/huggingface/safetensors , https://huggingface.co/docs/safetensors
- GGUF specification: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- PyTorch `torch.load` and `weights_only`: https://pytorch.org/docs/stable/generated/torch.load.html
- CVE-2025-32434 (torch.load RCE with weights_only=True, PyTorch ≤ 2.5.1): https://nvd.nist.gov/vuln/detail/CVE-2025-32434 (GitHub advisory GHSA-53q9-r3pm-6pq6)
- Python `pickle` security warning: https://docs.python.org/3/library/pickle.html
- Hugging Face — pickle scanning and safety: https://huggingface.co/docs/hub/security-pickle
- Chat templates: https://huggingface.co/docs/transformers/main/en/chat_templating
- Custom models / `trust_remote_code`: https://huggingface.co/docs/transformers/main/en/custom_models

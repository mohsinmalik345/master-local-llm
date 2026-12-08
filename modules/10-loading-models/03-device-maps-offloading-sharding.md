# Lesson 10.3 — Device maps, offloading, sharding

> **Track notes:** NVIDIA (reference) runs everything. Apple Silicon: use `device_map="mps"` (CPU offload works,
> disk offload works). CPU-only: only the disk-offload and sharding parts apply. Multi-GPU TP/PP is conceptual here
> (Module 14). **Prerequisites:** 10.1, 10.2, M06. **Effort:** 1.5 h.

## 1. Learning objectives

1. Place a model across GPU, CPU and disk with `device_map` and `max_memory`, and predict the speed cost.
2. Read and write sharded checkpoints (`model.safetensors.index.json`).
3. Distinguish layer offload (Accelerate, llama.cpp `-ngl`) from tensor and pipeline parallelism.

## 2. Conceptual explanation

`from_pretrained(..., device_map=...)` decides where each **module** lives:

| Option | Behaviour |
|---|---|
| `"cuda"` / `"cpu"` | everything on one device |
| `"auto"` / `"balanced"` | Accelerate fills GPUs first, then CPU, then disk, respecting `max_memory` |
| `"sequential"` | fill the GPUs in order |
| a dict | `{"model.layers.0": 0, ..., "lm_head": "cpu"}`, full manual control |

Offloaded modules keep their weights in CPU RAM, or on disk under `offload_folder`. Hooks copy each module's weights
to the GPU just before it runs. Compute stays on the GPU, but every token pays a PCIe transfer for every offloaded
layer.

## 3. Internal mechanics

1. Accelerate builds the model on the `meta` device, which has no memory.
2. It computes each module's size and assigns modules to devices in order, until each device's `max_memory` budget
   is used up. Modules listed in `_no_split_modules` (e.g. `Qwen2DecoderLayer`) are kept whole.
3. Loading streams each tensor from its safetensors shard directly to the assigned device.
4. Disk-offloaded weights are written as memory-mapped files.

**Sharding.** A model saved with `max_shard_size` is split into `model-0000k-of-0000n.safetensors` files. An
`index.json` maps every tensor name to its file, so a loader opens only the shards it needs.

**Parallelism (not offload).**

- **Tensor parallelism** splits each matmul across GPUs and needs fast interconnects.
- **Pipeline parallelism** places consecutive layers on different GPUs and streams micro-batches through them.

Both keep every weight resident on some GPU. Offload instead moves weights over PCIe on every token. Module 14
measures TP and PP in vLLM and llama.cpp.

## 4. Mathematics (worked example)

The cost per token of offloaded weights is roughly `bytes_offloaded / PCIe_bandwidth`. Take Qwen-0.5B in bf16 with
half of its 24 layers on the CPU: 12 layers × ~30 MB ≈ 0.36 GB moved per token (the GPU-memory column below
confirms it: 0.928 − 0.595 = 0.33 GiB). At an effective ~6 GB/s PCIe 4.0 ×8 laptop link, that is ≈ 60 ms per
token, so a ceiling of about 17 tok/s before Python overhead.

Measured: 5.6 tok/s. The measured rate is lower because the per-module hooks are synchronous and add launch and copy
latency.

The same rule explains why llama.cpp's partial offload is different. It keeps CPU-assigned layers **on the CPU**
and computes them there; it does not copy their weights to the GPU. Its cost is therefore CPU memory bandwidth, not
PCIe (Lesson 9.1's `-ngl` sweep).

## 5. Practical implementation

[`code/device_map_demo.py`](code/device_map_demo.py) loads Qwen2.5-0.5B with five placements and measures load
time, GPU memory and decode speed. It then saves a sharded copy to `~/llm-lab/tmp`, reloads it, and deletes it. It
passes `use_kernels=False`: with the `kernels` package installed, Transformers 5.25 applies Hub kernels by default,
and on Windows these import `triton` and crash a CUDA `device_map`.

```bash
python tools/gpu_lock_run.py python modules/10-loading-models/code/device_map_demo.py
```

Output on the reference machine (transformers 5.25.1, accelerate 1.16.0; progress bars removed):

```
placement                    load s  GPU GiB  decode tok/s  devices (modules per device)
all-gpu                         5.3    0.928          22.2  {'cuda:0': 1}
auto                            1.2    0.928          22.5  {'cuda:0': 1}
auto, 400MiB GPU cap            1.0    0.345           4.3  {'0': 5, 'cpu': 23}
     hf_device_map excerpt: {'model.embed_tokens': 0, 'lm_head': 0, 'model.layers.0': 0} ... {'model.layers.23': 'cpu', 'model.norm': 'cpu', 'model.rotary_emb': 'cpu'}
custom: half layers on CPU      1.4    0.595           5.6  {'0': 14, 'cpu': 14}
disk offload                    1.3    0.262           1.2  {'0': 2, 'cpu': 6, 'disk': 20}

save_pretrained(max_shard_size='300MB') -> C:\Users\<you>\llm-lab\tmp\qwen-sharded
  model-00001-of-00004.safetensors              284.8 MiB
  model-00002-of-00004.safetensors              286.0 MiB
  model-00003-of-00004.safetensors              286.0 MiB
  model-00004-of-00004.safetensors               85.6 MiB
  model.safetensors.index.json                    0.0 MiB
  index: metadata={'total_parameters': 494032768, 'total_size': 988065536}, 290 tensors; e.g.
    model.embed_tokens.weight -> model-00001-of-00004.safetensors
    model.layers.9.self_attn.v_proj.weight -> model-00002-of-00004.safetensors
  reloaded sharded checkpoint in 1.0 s, 494,032,768 params
```

**Reading the results:**

- **Load time.** The first load (5.3 s) includes CUDA initialisation; `auto` then loads in 1.2 s.
- **CPU offload.** Moving 23 of 28 modules to the CPU cuts decode from 22.5 to 4.3 tok/s, about 5× slower, while
  saving only 0.58 GiB.
- **Disk offload.** It saves another 0.08 GiB and costs another 3.6× in speed.
- **Takeaway.** For a model that does not fit, quantize first (Module 5); offload is the last resort.
- **The shard index** records `total_size = 988,065,536 B`, which is exactly 2 × 494,032,768 bf16 parameters.

## 6. Performance implications

- In Transformers, offload costs PCIe bandwidth on every token. In llama.cpp it costs CPU memory bandwidth for the
  CPU layers.
- `max_memory={0: "5GiB", "cpu": "20GiB"}` must leave headroom for the KV cache and activations. Accelerate
  budgets weights only.
- Sharding does not change inference speed. It enables parallel and partial downloads and keeps peak memory low
  while saving.

## 7. Experiments

1. Sweep the GPU cap through 300, 500, 700 and 900 MiB, and plot decode tok/s against GiB on the GPU.
2. Build a custom map that puts only `lm_head` on the CPU. Why is it so costly? (Hint: it is the largest tensor
   because of the 152k vocabulary.)
3. Open `model.safetensors.index.json` and compute each shard's size from the 10.1 header reader.

## 8. Common mistakes

- Treating "it loaded" as "it is usable": check `model.hf_device_map` for `'cpu'` and `'disk'` entries.
- Setting `max_memory` to the full VRAM, which leaves no room for the KV cache.
- Expecting `device_map="auto"` to do tensor parallelism. It only splits layers.
- Leaving Hub kernels enabled on Windows (pass `use_kernels=False`).

## 9. Best practices

- Print `hf_device_map` after every non-trivial load.
- Prefer a smaller quant fully on the GPU over a larger model offloaded.
- Use llama.cpp `-ngl` for partial offload on consumer hardware. Use vLLM/SGLang TP for multi-GPU serving.

## 10. Knowledge checks

1. What does Accelerate do with modules assigned to `cpu` at generation time?
2. Estimate tok/s with 1 GB of weights offloaded over a 12 GB/s link, ignoring everything else.
3. What does `model.safetensors.index.json` contain?
4. How does llama.cpp partial offload differ from Accelerate CPU offload?

<details><summary>Answers</summary>

1. It keeps their weights in RAM and copies them to the GPU (via hooks) just before each module runs, for every
   forward pass.
2. ≈ 1/12 s per token → ≤ 12 tok/s.
3. `metadata` (`total_size`, `total_parameters`) and a `weight_map` from tensor name to shard file.
4. llama.cpp computes CPU-assigned layers on the CPU using RAM bandwidth. Accelerate moves their weights to the GPU
   over PCIe on each pass.

</details>

## References

- Big model inference / device maps: https://huggingface.co/docs/accelerate/usage_guides/big_modeling
- Transformers `from_pretrained` `device_map`, `max_memory`, `offload_folder`:
  https://huggingface.co/docs/transformers/main/en/main_classes/model
- safetensors sharding: https://huggingface.co/docs/safetensors

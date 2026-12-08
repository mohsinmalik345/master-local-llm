"""Lesson 10.3 -- device maps, CPU/disk offloading and sharded checkpoints, measured.

Loads Qwen2.5-0.5B-Instruct (bf16) with several placements and, for each, prints where the modules went, load time,
GPU memory, and greedy decode speed. Then re-saves the model as a sharded checkpoint and shows the index file.

Run (through the lab lock):
  ~/llm-lab/venv/Scripts/python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python \
      modules/10-loading-models/code/device_map_demo.py
"""
import argparse
import gc
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from llmlab import DEFAULT_MODEL  # noqa: E402
from llmlab.measure import save_result, time_generate  # noqa: E402
from llmlab.paths import lab_home  # noqa: E402


def placements(n_layers: int, offload_dir: str) -> dict:
    half = n_layers // 2
    custom = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": "cpu", "lm_head": "cpu",
              **{f"model.layers.{i}": (0 if i < half else "cpu") for i in range(n_layers)}}
    return {
        "all-gpu": dict(device_map="cuda"),
        "auto": dict(device_map="auto"),
        "auto, 400MiB GPU cap": dict(device_map="auto", max_memory={0: "400MiB", "cpu": "6GiB"}),
        "custom: half layers on CPU": dict(device_map=custom),
        "disk offload": dict(device_map="auto", max_memory={0: "300MiB", "cpu": "200MiB"},
                             offload_folder=offload_dir),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--skip-shard", action="store_true")
    args = ap.parse_args()
    try:
        import accelerate
        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        sys.exit(f"Missing package ({e}). pip install torch transformers accelerate")
    if not torch.cuda.is_available():
        sys.exit("This demo compares GPU placements and needs CUDA. On CPU-only machines read the lesson output.")
    print(f"transformers {transformers.__version__}, accelerate {accelerate.__version__}")
    tok = AutoTokenizer.from_pretrained(args.model)
    n_layers = AutoConfig.from_pretrained(args.model).num_hidden_layers
    work = lab_home() / "tmp"
    offload_dir = work / "offload"
    msgs = [{"role": "user", "content": "Explain in one sentence what a GPU is."}]
    greedy = dict(do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)

    print(f"\n{'placement':<28}{'load s':>7}{'GPU GiB':>9}{'decode tok/s':>14}  devices (modules per device)")
    for name, kw in placements(n_layers, str(offload_dir)).items():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        # use_kernels=False: transformers 5.x "kernelizes" models loaded with a CUDA device_map using Hub kernels
        # when the `kernels` package is installed; those (liger) need Triton -> ModuleNotFoundError on Windows.
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, use_kernels=False,
                                                     **kw).eval()
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t
        dmap = getattr(model, "hf_device_map", {"": str(next(model.parameters()).device)})
        devices = dict(Counter(str(v) for v in dmap.values()))
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True).to("cuda")
        time_generate(model, enc["input_ids"], enc["attention_mask"], max_new_tokens=4, **greedy)  # warm-up
        r = time_generate(model, enc["input_ids"], enc["attention_mask"], max_new_tokens=args.max_new_tokens, **greedy)
        gpu = torch.cuda.memory_allocated() / 2**30
        print(f"{name:<28}{load_s:>7.1f}{gpu:>9.3f}{r['decode_tok_s'] or 0:>14.1f}  {devices}")
        save_result("device_map_demo", r, {"model": args.model, "placement": name, "dtype": "bf16",
                                           "device_map": {k: str(v) for k, v in dmap.items()},
                                           "gpu_alloc_gib": gpu, "load_s": load_s, "decoding": "greedy"})
        if name == "auto, 400MiB GPU cap":
            print("     hf_device_map excerpt:", {k: v for k, v in list(dmap.items())[:3]}, "...",
                  {k: v for k, v in list(dmap.items())[-3:]})
        del model
    shutil.rmtree(offload_dir, ignore_errors=True)

    if args.skip_shard:
        return
    out = work / "qwen-sharded"
    shutil.rmtree(out, ignore_errors=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.save_pretrained(out, max_shard_size="300MB")
    del model
    print(f"\nsave_pretrained(max_shard_size='300MB') -> {out}")
    for f in sorted(out.iterdir()):
        print(f"  {f.name:<42} {f.stat().st_size / 2**20:>8.1f} MiB")
    idx = json.loads((out / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    print(f"  index: metadata={idx.get('metadata')}, {len(wm)} tensors; e.g.")
    for k in list(wm)[:2] + list(wm)[-2:]:
        print(f"    {k} -> {wm[k]}")
    t = time.perf_counter()
    m2 = AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    print(f"  reloaded sharded checkpoint in {time.perf_counter() - t:.1f} s, "
          f"{sum(p.numel() for p in m2.parameters()):,} params")
    del m2
    shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()

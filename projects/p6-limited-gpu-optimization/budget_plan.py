"""Project 6, step 1 -- Estimate before you run: which configurations of Qwen2.5-1.5B can fit a 1.5 GiB budget?

Uses llmlab.vram with the model's real config.json. No GPU, no model load.

Run:
    python projects/p6-limited-gpu-optimization/budget_plan.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BUDGET_GIB, MODEL_ID  # noqa: E402

from llmlab import vram  # noqa: E402


def load_spec(model_id: str) -> vram.ModelSpec:
    try:
        from huggingface_hub import hf_hub_download
        cfg = hf_hub_download(model_id, "config.json")
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"Could not get config.json for {model_id}: {e}")
    return vram.from_hf_config(cfg, name=model_id)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--budget", type=float, default=BUDGET_GIB)
    ap.add_argument("--contexts", type=int, nargs="+", default=[512, 2048, 8192])
    args = ap.parse_args()
    spec = load_spec(args.model)
    print(f"{spec.name}: {spec.params / 1e9:.3f} B params, {spec.layers} layers, {spec.kv_heads} KV heads x "
          f"{spec.head_dim}, vocab {spec.vocab}, tied embeddings={spec.tied_embeddings}")
    print(f"KV cache per token: fp16 {vram.kv_cache_bytes(spec, 1) / 1024:.0f} KiB, q8_0 "
          f"{vram.kv_cache_bytes(spec, 1, 'q8_0') / 1024:.1f} KiB, q4_0 {vram.kv_cache_bytes(spec, 1, 'q4_0') / 1024:.1f} KiB")
    print(f"budget = {args.budget} GiB for weights + KV + activations (runtime overhead term set to 0: the CUDA "
          "context is outside the budget)")
    print(f"\n{'weights':<10}{'KV':<6}{'ctx':>6}{'weights':>9}{'KV':>7}{'act':>7}{'total':>8}  fits?")
    rows = [("bf16", "fp16"), ("int8", "fp16"), ("nf4", "fp16"), ("q8_0", "fp16"), ("q4_k_m", "fp16"),
            ("q4_k_m", "q8_0"), ("q4_k_m", "q4_0"), ("q3_k_m", "q8_0")]
    for wf, kv in rows:
        for ctx in args.contexts:
            # prefill_chunk=512: llama.cpp's default micro-batch; Transformers prefill is the whole prompt
            e = vram.estimate(spec, wf, context=ctx, kv_dtype=kv, prefill_chunk=512, runtime_overhead_gib=0.0,
                              budget_gib=args.budget)
            print(f"{wf:<10}{kv:<6}{ctx:>6}{e.weights_gib:9.2f}{e.kv_cache_gib:7.3f}{e.activations_gib:7.2f}"
                  f"{e.total_gib:8.2f}  {'yes' if e.fits else 'NO'} ({e.headroom_gib:+.2f})")
    print("\nNote: activations are a heuristic (llmlab.vram.activation_bytes); llama.cpp's compute buffer also holds "
          "logits for a micro-batch (vocab x ubatch x 4 B = "
          f"{spec.vocab * 512 * 4 / 2**20:.0f} MiB at -ub 512), which the next steps measure.")


if __name__ == "__main__":
    main()

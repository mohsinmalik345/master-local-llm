"""MHA vs GQA vs MQA in numbers: attention parameters, KV-cache size and decode bytes for real model shapes.
Lesson 2.3.  Pure arithmetic from llmlab.vram (no model, CPU, instant).

Run:  python gqa_tradeoffs.py
"""
import argparse

from llmlab import vram


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contexts", type=int, nargs="+", default=[4096, 32768])
    args = ap.parse_args()

    print("1. real models (bf16 KV cache, batch 1)")
    print(f"{'model':24s} {'H':>4} {'H_kv':>4} {'G':>3} {'d':>4} {'KV KiB/token':>12} "
          + " ".join(f"{'KV GiB @' + str(c // 1024) + 'K':>12}" for c in args.contexts) + f" {'weights GiB':>11}")
    for name in ["Qwen2.5-0.5B", "Llama-2-7B (MHA)", "Mistral-7B-v0.1", "Qwen2.5-7B", "Llama-3.1-8B",
                 "Qwen2.5-14B", "Llama-3.1-70B"]:
        s = vram.EXAMPLES[name]
        per_tok = vram.kv_cache_bytes(s, 1, "bf16")
        print(f"{name:24s} {s.heads:4d} {s.kv_heads:4d} {s.heads // s.kv_heads:3d} {s.head_dim:4d} {per_tok / 1024:12.1f} "
              + " ".join(f"{vram.kv_cache_bytes(s, c, 'bf16') / 2**30:12.2f}" for c in args.contexts)
              + f" {vram.weight_bytes(s, 'bf16') / 2**30:11.2f}")

    print("\n2. one Llama-3.1-8B-shaped layer (D=4096, H=32, d=128) with different numbers of KV heads")
    D, H, d, L = 4096, 32, 128, 32
    print(f"{'variant':10s} {'H_kv':>4} {'attn params/layer':>17} {'KV KiB/token (32 layers)':>25} {'KV GiB @32K':>11}")
    for name, hkv in [("MHA", 32), ("GQA-8", 8), ("GQA-4", 4), ("MQA", 1)]:
        params = D * H * d + 2 * D * hkv * d + H * d * D
        kv = 2 * L * hkv * d * 2
        print(f"{name:10s} {hkv:4d} {params:17,} {kv / 1024:25.0f} {kv * 32768 / 2**30:11.2f}")

    print("\n3. bytes read per decode step for Llama-3.1-8B at bf16 (weights + KV cache)")
    s = vram.EXAMPLES["Llama-3.1-8B"]
    w = vram.weight_bytes(s, "bf16")
    for c in (1024, 8192, 32768, 131072):
        for nm, hkv in (("GQA-8 (real)", 8), ("if MHA", 32)):
            kv = vram.kv_cache_bytes(s, c, "bf16") * hkv / s.kv_heads
            print(f"   context {c:>6} {nm:13s}: weights {w / 1e9:5.1f} GB + KV {kv / 1e9:6.1f} GB "
                  f"-> KV is {100 * kv / (w + kv):4.1f}% of bytes")


if __name__ == "__main__":
    main()

"""Lesson 6.1: derive the KV-cache formula's variables from a real config.json and show every adjustment.

Downloads only config.json (a few KB) per repo. Gated repos (Llama, Gemma) need `hf auth login`; pass a local
file with --config instead.

    python modules/06-vram-calculation/code/kv_from_config.py
    python modules/06-vram-calculation/code/kv_from_config.py --repos Qwen/Qwen2.5-7B-Instruct --context 32768
    python modules/06-vram-calculation/code/kv_from_config.py --config my_model/config.json
"""
import argparse
import json
from pathlib import Path

from llmlab import vram

DEFAULT_REPOS = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-30B-A3B",
                 "openai/gpt-oss-20b", "deepseek-ai/DeepSeek-V3"]


def explain(name: str, config: dict, context: int) -> str:
    c = config.get("text_config", config)
    nested = "text_config" in config
    s = vram.from_hf_config(config, name=name)
    L, H, Hkv = c["num_hidden_layers"], c["num_attention_heads"], c.get("num_key_value_heads")
    hd_src = f"head_dim = {c['head_dim']} (explicit)" if c.get("head_dim") else \
        f"head_dim = hidden_size / num_attention_heads = {c['hidden_size']} / {H} = {s.head_dim}"
    lines = [f"== {name}  (model_type={c.get('model_type')}{', values read from text_config' if nested else ''})",
             f"  layers   = num_hidden_layers = {L}",
             f"  kv_heads = num_key_value_heads = {Hkv if Hkv is not None else f'(absent -> = num_attention_heads = {H}, MHA)'}"
             f"   [query heads {H}: {'MHA' if (Hkv or H) == H else 'MQA' if Hkv == 1 else f'GQA, {H // Hkv} q-heads per kv-head'}]",
             f"  {hd_src}"]
    if s.kv_dim_override:
        k_dim = c.get("qk_nope_head_dim", 0) + c.get("qk_rope_head_dim", 0)
        lines[-1] = (f"  MLA head dims: K = qk_nope_head_dim + qk_rope_head_dim = {k_dim}, V = v_head_dim = "
                     f"{c.get('v_head_dim')}  (hidden/heads = {s.head_dim} is NOT used)")
        lines.append(f"  MLA: caches kv_lora_rank {c['kv_lora_rank']} + qk_rope_head_dim {c.get('qk_rope_head_dim', 0)} = "
                     f"{s.kv_dim_override} elements/token/layer; decompressed K+V would be {H} x ({k_dim} + "
                     f"{c.get('v_head_dim')}) = {H * (k_dim + c.get('v_head_dim', 0))}")
    else:
        lines.append(f"  per token per layer = 2 (K and V) x {s.kv_heads} x {s.head_dim} = {2 * s.kv_heads * s.head_dim} elements")
    if s.sliding_layers:
        lines.append(f"  sliding window: {s.sliding_layers} of {L} layers keep only the last {s.sliding_window} tokens")
    elif c.get("sliding_window") and not c.get("use_sliding_window", True):
        lines.append(f"  sliding_window={c['sliding_window']} is present but use_sliding_window=false -> ignored")
    if c.get("num_experts") or c.get("n_routed_experts") or c.get("num_local_experts"):
        lines.append("  MoE: experts change weight memory and speed, NOT the KV cache (attention is not routed)")
    for dt in ("fp16", "q8_0", "q4_0"):
        b = vram.kv_cache_bytes(s, context, dt)
        lines.append(f"  KV @ {context} tokens, {dt:5}: {b / 2**30:7.3f} GiB  ({b / context / 1024:6.1f} KiB/token avg)")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repos", nargs="+", default=DEFAULT_REPOS)
    p.add_argument("--config", help="local config.json (overrides --repos)")
    p.add_argument("--context", type=int, default=32768)
    a = p.parse_args()
    if a.config:
        print(explain(Path(a.config).name, json.loads(Path(a.config).read_text(encoding="utf-8")), a.context))
        return
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError
    for repo in a.repos:
        try:
            cfg = json.loads(Path(hf_hub_download(repo, "config.json")).read_text(encoding="utf-8"))
        except GatedRepoError:
            print(f"== {repo}: gated -- accept the license on the Hub and run `hf auth login`, or use --config\n")
            continue
        print(explain(repo, cfg, a.context) + "\n")


if __name__ == "__main__":
    main()

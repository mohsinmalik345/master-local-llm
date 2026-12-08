"""Identify every architectural component of a model WITHOUT loading its weights.  Lesson 2.1.

  1. config.json: the hyper-parameters that define the architecture
  2. the module tree, built on the 'meta' device (shapes only, zero bytes of weights)
  3. the tensor names, shapes and dtypes stored in the .safetensors file (read from its header only)
  4. optional: config.json of other architecture families (encoder-only, encoder-decoder), ~1 KB downloads each

Run:  python inspect_architecture.py
      python inspect_architecture.py --model Qwen/Qwen2.5-0.5B-Instruct --compare google-bert/bert-base-uncased google-t5/t5-small
"""
import argparse
import json
import re
import sys

import llmlab

KEYS = ["model_type", "architectures", "hidden_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "head_dim", "intermediate_size", "hidden_act", "vocab_size",
        "max_position_embeddings", "rope_theta", "rope_parameters", "rope_scaling", "rms_norm_eps",
        "layer_norm_eps", "tie_word_embeddings", "sliding_window", "use_sliding_window", "torch_dtype",
        # encoder / encoder-decoder families use other names for the same ideas:
        "n_embd", "n_layer", "n_head", "n_positions", "activation_function", "d_model", "num_layers",
        "num_decoder_layers", "num_heads", "d_ff", "feed_forward_proj", "type_vocab_size",
        "position_embedding_type", "is_encoder_decoder", "relative_attention_num_buckets"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=llmlab.DEFAULT_MODEL)
    ap.add_argument("--compare", nargs="*", default=["openai-community/gpt2", "google-bert/bert-base-uncased",
                                                       "google-t5/t5-small"])
    args = ap.parse_args()
    try:
        import torch
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        from transformers import AutoConfig
    except ImportError as e:
        sys.exit(f"missing package ({e}); pip install transformers safetensors huggingface_hub")

    cfg_path = hf_hub_download(args.model, "config.json")
    raw = json.load(open(cfg_path, encoding="utf-8"))
    print(f"=== 1. {args.model} config.json ===")
    for k in KEYS:
        if k in raw:
            print(f"  {k:26s} {raw[k]}")

    print("\n=== 2. module tree (meta device: no memory used) ===")
    config = AutoConfig.from_pretrained(args.model)
    # Resolve (import) the model class first: importing transformers modules INSIDE the meta-device context
    # breaks optional imports that create tensors at import time.
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING
    model_cls = MODEL_FOR_CAUSAL_LM_MAPPING[type(config)]
    with torch.device("meta"):
        model = model_cls(config)
    print(model)

    print("\n=== 3. tensors stored in model.safetensors (header only) ===")
    try:
        st_path = hf_hub_download(args.model, "model.safetensors")
    except Exception as e:  # sharded checkpoints use model-0000x-of-0000y.safetensors + an index file
        sys.exit(f"could not fetch a single model.safetensors ({e}); for sharded models read model.safetensors.index.json")
    total, shown = 0, 0
    with safe_open(st_path, framework="pt") as f:
        names = list(f.keys())
        for n in names:
            sl = f.get_slice(n)
            shape, numel = sl.get_shape(), 1
            for s in shape:
                numel *= s
            total += numel
            if not re.search(r"layers\.(?!0\.)\d+\.", n):  # print layer 0 and the non-layer tensors only
                print(f"  {n:52s} {str(shape):16s} {sl.get_dtype()}")
                shown += 1
    print(f"  ... {len(names) - shown} more tensors (layers 1..{config.num_hidden_layers - 1}); "
          f"{len(names)} tensors, {total:,} parameters stored")
    print(f"  'lm_head.weight' in file: {'lm_head.weight' in names}  "
          f"(tie_word_embeddings={config.tie_word_embeddings}: the output layer reuses embed_tokens)")

    for repo in args.compare:
        try:
            c = json.load(open(hf_hub_download(repo, "config.json"), encoding="utf-8"))
        except Exception as e:
            print(f"\n(skipping {repo}: {type(e).__name__}; are you offline?)")
            continue
        print(f"\n=== config.json of {repo} ===")
        print("  " + ", ".join(f"{k}={c[k]}" for k in KEYS if k in c))


if __name__ == "__main__":
    main()

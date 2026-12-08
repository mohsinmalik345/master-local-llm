"""Token embeddings are vectors: find the nearest neighbours of a few tokens in Qwen2.5's embedding matrix.
Lesson 1.3.

Reads ONLY the embedding tensor (151,936 x 896, 272 MB in bf16) from model.safetensors -- no model is built.
Run:  python embedding_neighbors.py
      python embedding_neighbors.py --words " Paris" " dog" " seven"
"""
import argparse
import sys

import torch

import llmlab


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=llmlab.DEFAULT_MODEL)
    ap.add_argument("--words", nargs="+", default=[" Paris", " king", " dog", " seven", " running", " happy"])
    ap.add_argument("-k", type=int, default=6)
    args = ap.parse_args()
    try:
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        from transformers import AutoTokenizer
    except ImportError as e:
        sys.exit(f"missing package ({e}): pip install transformers safetensors huggingface_hub")
    tok = AutoTokenizer.from_pretrained(args.model)
    with safe_open(hf_hub_download(args.model, "model.safetensors"), framework="pt") as f:
        E = f.get_tensor("model.embed_tokens.weight").float()          # [V, D]
    E = E[:len(tok)]                                                    # drop the padding rows (Lesson 1.2)
    print(f"embedding matrix {tuple(E.shape)}; mean row norm {E.norm(dim=1).mean():.3f}")
    En = E / E.norm(dim=1, keepdim=True)                                # unit vectors -> dot product = cosine
    for w in args.words:
        ids = tok.encode(w, add_special_tokens=False)
        if len(ids) != 1:
            print(f"{w!r} is {len(ids)} tokens {tok.convert_ids_to_tokens(ids)}; pick a single-token word")
            continue
        i = ids[0]
        sims = En @ En[i]                                               # cosine similarity to every token
        top = torch.topk(sims, args.k + 1)
        nb = [f"{tok.decode([j])!r} {s:.2f}" for s, j in zip(top.values.tolist(), top.indices.tolist()) if j != i]
        print(f"{w!r:11} (id {i:6d}, |e| = {E[i].norm():.3f}) nearest: " + ", ".join(nb[:args.k]))
    a, b = (tok.encode(w, add_special_tokens=False)[0] for w in (" dog", " Paris"))
    print(f"\ncosine(' dog', ' Paris') = {float(En[a] @ En[b]):.3f}; average cosine between random token pairs = "
          f"{float((En[torch.randint(len(En), (2000,))] * En[torch.randint(len(En), (2000,))]).sum(1).mean()):.3f}")


if __name__ == "__main__":
    main()

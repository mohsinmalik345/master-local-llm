"""Lab 1.6 part A: train a tiny character-level language model on CPU in pure PyTorch, then sample from it
with our own decoding code (sampling.py).

The training text is GENERATED from a small grammar, so we know the rules the model should learn and can
measure how many of its generated sentences obey them:
  * "the quick fox chased the cat near the river."     (word classes in the right slots)
  * "alice has 3 apples. bob gives her 4 more. now alice has 7 apples."
                                                       (pronoun must match the receiver, the sum must be right)

Run (CPU, ~2 minutes; no model download):
  python tiny_lm.py                       # default budget 100 s of training
  python tiny_lm.py --max-seconds 30      # quicker, worse
  python tiny_lm.py --text-file input.txt # any UTF-8 text instead of the grammar (validity check is skipped)
"""
from __future__ import annotations

import argparse
import math
import random
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from sampling import generate

NAMES = {"alice": "her", "maria": "her", "sara": "her", "bob": "him", "omar": "him", "tom": "him"}
FRUIT = ["apples", "pears", "plums", "mangoes"]
ADJ = ["quick", "lazy", "small", "old", "happy"]
ANIMAL = ["fox", "cat", "dog", "bird", "horse"]
VERB = ["chased", "watched", "followed", "found"]
PLACE = ["river", "house", "tree", "road"]
PREP = ["near", "behind", "under"]
LINE_A = re.compile(r"^(\w+) has (\d+) (\w+)\. (\w+) gives (\w+) (\d+) more\. now (\w+) has (\d+) (\w+)\.$")
LINE_B = re.compile(r"^the (\w+) (\w+) (\w+) the (\w+) (\w+) the (\w+)\.$")


def make_corpus(n_lines: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    lines = []
    for _ in range(n_lines):
        if rng.random() < 0.5:
            a, b = rng.sample(list(NAMES), 2)
            x, y, f = rng.randint(2, 9), rng.randint(2, 9), rng.choice(FRUIT)
            lines.append(f"{a} has {x} {f}. {b} gives {NAMES[a]} {y} more. now {a} has {x + y} {f}.")
        else:
            lines.append(f"the {rng.choice(ADJ)} {rng.choice(ANIMAL)} {rng.choice(VERB)} the "
                         f"{rng.choice(ANIMAL)} {rng.choice(PREP)} the {rng.choice(PLACE)}.")
    return "\n".join(lines) + "\n"


def entropy_floor(text: str) -> float:
    """Irreducible loss of the generated corpus in nats/char: ln(number of equally likely choices) per line,
    plus ln 2 for the line type, divided by the number of characters. No model can go below it."""
    nats = 0.0
    for line in text.splitlines():
        if check_line(line)[0] == "arith":   # receiver, giver, x, y, fruit (the sum and pronoun are determined)
            options = len(NAMES) * (len(NAMES) - 1) * 8 * 8 * len(FRUIT)
        else:                                # adjective, animal, verb, animal, preposition, place
            options = len(ADJ) * len(ANIMAL) * len(VERB) * len(ANIMAL) * len(PREP) * len(PLACE)
        nats += math.log(2) + math.log(options)
    return nats / len(text)


def check_line(line: str) -> tuple[str, bool]:
    """Return (kind, valid). kind: 'arith', 'animal' or 'junk'."""
    if m := LINE_A.match(line):
        a, x, f, b, pron, y, a2, s, f2 = m.groups()
        ok = (a in NAMES and b in NAMES and a != b and pron == NAMES[a] and a2 == a and f in FRUIT and f2 == f
              and int(s) == int(x) + int(y))
        return "arith", ok
    if m := LINE_B.match(line):
        adj, an1, verb, an2, prep, place = m.groups()
        return "animal", (adj in ADJ and an1 in ANIMAL and verb in VERB and an2 in ANIMAL and prep in PREP
                          and place in PLACE)
    return "junk", False


# ---------------------------------------------------------------- the model: a miniature GPT --------
class Block(nn.Module):
    """Pre-norm transformer block: x + Attention(LN(x)), then x + MLP(LN(x)). Module 2 opens each part up."""

    def __init__(self, d: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):                                   # x: [B, T, d]
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)     # each [B, T, d]
        q, k, v = (t.view(B, T, self.n_head, d // self.n_head).transpose(1, 2) for t in (q, k, v))  # [B, h, T, dh]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # each position sees only the past
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, d))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab: int, block_size: int, d: int = 128, n_layer: int = 4, n_head: int = 4):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab, d)               # token id -> vector
        self.pos_emb = nn.Embedding(block_size, d)          # position -> vector (learned absolute positions)
        self.blocks = nn.ModuleList(Block(d, n_head) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)         # vector -> one logit per vocabulary entry
        self.head.weight = self.tok_emb.weight              # weight tying, as in Qwen2.5-0.5B
        # GPT-2 style init: small weights keep the initial logits near 0, so the first loss is ~ln(vocab).
        # (PyTorch's default nn.Embedding init is N(0, 1), which with tying gives logits of size ~sqrt(d).)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):                                 # idx: [B, T] token ids
        T = idx.shape[1]
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))                      # [B, T, vocab]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text-file", type=Path)
    ap.add_argument("--lines", type=int, default=20000, help="generated corpus size (lines)")
    ap.add_argument("--max-seconds", type=float, default=100.0, help="training time budget")
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--block-size", type=int, default=64,
                    help="context length in characters (one corpus line is <= 70 characters)")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-chars", type=int, default=1500, help="characters generated per validity check")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-log", action="store_true", help="do not append the result to ~/llm-lab/results")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    if args.text_file:
        if not args.text_file.exists():
            raise SystemExit(f"text file not found: {args.text_file}")
        text = args.text_file.read_text(encoding="utf-8")
    else:
        text = make_corpus(args.lines, args.seed)
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text])
    n_val = len(data) // 10
    train, val = data[:-n_val], data[-n_val:]
    V = len(chars)
    print(f"corpus: {len(text):,} chars, vocab {V} characters: {''.join(chars)!r}")
    print("sample lines:\n  " + "\n  ".join(text.splitlines()[:3]))

    # Baselines: a model that knows nothing (uniform) and a bigram count model (next char given previous char).
    counts = torch.ones(V, V)  # add-one smoothing
    counts.index_put_((train[:-1], train[1:]), torch.ones(len(train) - 1), accumulate=True)
    bigram_logp = (counts / counts.sum(1, keepdim=True)).log()
    bigram_loss = -bigram_logp[val[:-1], val[1:]].mean().item()
    print(f"\nbaselines on validation text: uniform loss ln({V}) = {math.log(V):.3f} nats/char, "
          f"bigram loss = {bigram_loss:.3f}")
    floor = None if args.text_file else entropy_floor(text)
    if floor:
        print(f"irreducible loss of the grammar (what a perfect model would reach) = {floor:.3f} nats/char")

    model = TinyGPT(V, args.block_size, args.d_model, args.layers, args.heads)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CPU threads used by torch: {torch.get_num_threads()}")
    print(f"TinyGPT: {args.layers} layers, d_model {args.d_model}, {args.heads} heads, context {args.block_size} "
          f"-> {n_params:,} parameters ({n_params * 4 / 2**20:.2f} MiB in fp32)")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def batch(split):
        d = train if split == "train" else val
        ix = torch.randint(len(d) - args.block_size - 1, (args.batch,))
        x = torch.stack([d[i:i + args.block_size] for i in ix])
        return x, torch.stack([d[i + 1:i + args.block_size + 1] for i in ix])  # targets = inputs shifted by one

    @torch.no_grad()
    def val_loss(n=20):
        model.eval()
        g = torch.Generator().manual_seed(123)
        tot = 0.0
        for _ in range(n):
            ix = torch.randint(len(val) - args.block_size - 1, (args.batch,), generator=g)
            x = torch.stack([val[i:i + args.block_size] for i in ix])
            y = torch.stack([val[i + 1:i + args.block_size + 1] for i in ix])
            tot += F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1)).item()
        model.train()
        return tot / n

    print(f"\n{'step':>5} {'time s':>7} {'train loss':>10} {'val loss':>9}")
    t0, step, warmup = time.perf_counter(), 0, 100
    while step < args.max_steps and time.perf_counter() - t0 < args.max_seconds:
        # learning rate: linear warm-up, then cosine decay toward 10% over the expected number of steps
        frac = min((time.perf_counter() - t0) / args.max_seconds, step / args.max_steps)
        lr = args.lr * min(1.0, (step + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for gr in opt.param_groups:
            gr["lr"] = lr
        x, y = batch("train")
        loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))  # next-token prediction loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 250 == 0:
            print(f"{step:5d} {time.perf_counter() - t0:7.1f} {loss.item():10.3f} {val_loss():9.3f}")
        step += 1
    train_s = time.perf_counter() - t0
    final_val = val_loss(50)
    print(f"done: {step} steps in {train_s:.1f} s ({step * args.batch * args.block_size / train_s:,.0f} tokens/s), "
          f"final val loss {final_val:.3f} nats/char = perplexity {math.exp(final_val):.2f}")

    model.eval()

    @torch.no_grad()
    def next_logits(ids):
        return model(torch.tensor([ids[-args.block_size:]]))[0, -1]   # crop to the context window

    prompt = [stoi[c] for c in ("\n" if "\n" in stoi else chars[0])]
    nl = {stoi["\n"]} if "\n" in stoi else set()
    print("\n--- samples (prompt = newline; stop token = newline) ---")
    for name, kw in [("greedy", dict(greedy=True)), ("T=0.8", dict(temperature=0.8)),
                     ("T=1.0 top-k=5", dict(top_k=5)), ("T=1.0 top-p=0.9", dict(top_p=0.9)),
                     ("T=2.0", dict(temperature=2.0))]:
        g = torch.Generator().manual_seed(1)
        out = generate(next_logits, prompt, 120, stop_ids=nl, generator=g, **kw)
        print(f"{name:16s} {''.join(chars[i] for i in out).strip()!r}")

    result = {"params": n_params, "steps": step, "train_s": train_s, "val_loss": final_val,
              "bigram_loss": bigram_loss, "uniform_loss": math.log(V), "entropy_floor": floor}
    if not args.text_file:
        print(f"\n--- validity of generated text ({args.eval_chars} chars per setting) ---")
        for name, kw in [("T=1.0", dict()), ("T=0.5", dict(temperature=0.5)), ("T=2.0", dict(temperature=2.0))]:
            g = torch.Generator().manual_seed(7)
            out = generate(next_logits, prompt, args.eval_chars, generator=g, **kw)
            lines = "".join(chars[i] for i in out).split("\n")[:-1]  # drop the last, possibly cut-off line
            res = [check_line(ln) for ln in lines]
            n_ar = sum(k == "arith" for k, _ in res)
            n_an = sum(k == "animal" for k, _ in res)
            ok_ar = sum(k == "arith" and v for k, v in res)
            ok_an = sum(k == "animal" and v for k, v in res)
            print(f"{name}: {len(lines)} lines | animal sentences valid {ok_an}/{n_an} | "
                  f"arithmetic lines fully correct {ok_ar}/{n_ar} | unparseable {len(lines) - n_ar - n_an}")
            result[f"valid_{name}"] = (ok_an + ok_ar) / max(len(lines), 1)
    if not args.no_log:
        from llmlab.measure import save_result
        path = save_result("m01_tiny_lm", result, {k: str(v) for k, v in vars(args).items()} | {
            "framework": f"torch {torch.__version__}", "device": "cpu", "precision": "fp32"})
        print(f"\nlogged to {path}")


if __name__ == "__main__":
    main()

"""Byte-level BPE (byte-pair encoding) tokenizer, trained and used from scratch.  Lesson 1.2.

The same algorithm family as GPT-2 / Llama-3 / Qwen tokenizers, minus their speed tricks:
  1. Pre-tokenize text into "words" with a regex (so merges never cross a word boundary).
  2. Start from the 256 possible byte values -> every string is representable, no <unk> ever needed.
  3. Repeatedly count adjacent pairs of symbols and merge the most frequent pair into a new symbol.
  4. Encoding applies the learned merges in the order they were learned (rank order).

Run:  python bpe_from_scratch.py --merges 300
      python bpe_from_scratch.py --text-file my_corpus.txt --merges 1000 --show 40
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

# shortcut: a simplified GPT-2 style pre-tokenizer using `re` (GPT-2/Qwen use the `regex` module with
# \p{L}/\p{N} classes and split digits differently); good enough to teach the algorithm.
PRETOKENIZE = re.compile(r"""'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d| ?[^\s\w]+|\s+(?!\S)|\s+""")

DEFAULT_CORPUS = """\
The quick brown fox jumps over the lazy dog. The dog sleeps; the fox runs away.
A language model reads text as a sequence of tokens. Tokens are pieces of words, whole words,
punctuation, spaces, or single bytes. The tokenizer turns text into token ids, and the model turns
token ids into a probability for every possible next token. Tokenization is learned from data:
frequent words become single tokens, rare words are split into several pieces.
Lower, lowest, newer, newest, wider, widest: suffixes like -er and -est are shared by many words,
so a good tokenizer learns them once and reuses them. Numbers such as 1234567 and 3.14159 are often
split digit by digit. Café, naïve, 東京, and emoji 🙂 are stored as UTF-8 bytes, which is why a byte-level
tokenizer can encode any string without an unknown token.
"""


def pretokenize(text: str) -> list[str]:
    return PRETOKENIZE.findall(text)


def train_bpe(text: str, num_merges: int, verbose: bool = False) -> list[tuple[bytes, bytes]]:
    """Return the ordered list of merges. Each merge (a, b) creates the new symbol a+b."""
    # Represent each distinct word as a tuple of single-byte symbols and remember how often it occurs.
    word_counts = Counter(pretokenize(text))
    words = {tuple(bytes([b]) for b in w.encode("utf-8")): c for w, c in word_counts.items()}
    merges: list[tuple[bytes, bytes]] = []
    for step in range(num_merges):
        pair_counts: Counter = Counter()
        for symbols, count in words.items():
            for a, b in zip(symbols, symbols[1:]):
                pair_counts[(a, b)] += count
        if not pair_counts:
            break  # every word is already a single symbol
        # Tie-break deterministically on the pair itself so results are reproducible.
        (a, b), freq = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
        if freq < 2:
            break  # merging a pair seen once learns nothing reusable
        merges.append((a, b))
        if verbose:
            print(f"merge {step:4d}: {a!r:>12} + {b!r:<12} -> {a + b!r:<16} (count {freq})")
        new_words = {}
        for symbols, count in words.items():
            out, i = [], 0
            while i < len(symbols):
                if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(symbols[i])
                    i += 1
            new_words[tuple(out)] = new_words.get(tuple(out), 0) + count
        words = new_words
    return merges


class BPETokenizer:
    def __init__(self, merges: list[tuple[bytes, bytes]]):
        self.ranks = {pair: r for r, pair in enumerate(merges)}
        # Vocabulary: ids 0..255 are raw bytes, then one id per merge, in training order.
        self.id_to_bytes = [bytes([i]) for i in range(256)] + [a + b for a, b in merges]
        self.bytes_to_id = {b: i for i, b in enumerate(self.id_to_bytes)}

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_bytes)

    def _encode_word(self, word: str) -> list[int]:
        symbols = [bytes([b]) for b in word.encode("utf-8")]
        while len(symbols) > 1:
            # Find the adjacent pair with the lowest rank (learned earliest) and merge it.
            pairs = [(self.ranks.get((a, b), float("inf")), i) for i, (a, b) in enumerate(zip(symbols, symbols[1:]))]
            rank, i = min(pairs)
            if rank == float("inf"):
                break
            symbols = symbols[:i] + [symbols[i] + symbols[i + 1]] + symbols[i + 2:]
        return [self.bytes_to_id[s] for s in symbols]

    def encode(self, text: str) -> list[int]:
        return [tid for w in pretokenize(text) for tid in self._encode_word(w)]

    def decode(self, ids: list[int]) -> str:
        # errors="replace": a slice of ids can end in the middle of a multi-byte UTF-8 character.
        return b"".join(self.id_to_bytes[i] for i in ids).decode("utf-8", errors="replace")

    def pieces(self, text: str) -> list[str]:
        return [self.id_to_bytes[i].decode("utf-8", errors="backslashreplace") for i in self.encode(text)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text-file", type=Path, help="training corpus (UTF-8). Default: a built-in paragraph")
    ap.add_argument("--merges", type=int, default=300, help="number of merges to learn (vocab = 256 + merges)")
    ap.add_argument("--show", type=int, default=15, help="print the first N merges")
    ap.add_argument("--sample", default="The newest tokenizer splits 1234567 and naïve 東京 🙂 lowest.")
    args = ap.parse_args()

    if args.text_file and not args.text_file.exists():
        raise SystemExit(f"Corpus not found: {args.text_file}")
    text = args.text_file.read_text(encoding="utf-8") if args.text_file else DEFAULT_CORPUS

    merges = train_bpe(text, args.merges)
    tok = BPETokenizer(merges)
    print(f"corpus: {len(text)} characters, {len(text.encode('utf-8'))} bytes, {len(pretokenize(text))} pre-tokens")
    print(f"learned {len(merges)} merges -> vocabulary size {tok.vocab_size}\n")
    print(f"first {min(args.show, len(merges))} merges (rank: left + right -> new token):")
    for r, (a, b) in enumerate(merges[:args.show]):
        print(f"  {r:3d}: {a!r} + {b!r} -> {a + b!r}")

    for name, t in [("training text", text), ("unseen sample", args.sample)]:
        ids = tok.encode(t)
        n_bytes = len(t.encode("utf-8"))
        print(f"\n{name}: {n_bytes} bytes -> {len(ids)} tokens ({n_bytes / len(ids):.2f} bytes/token)")
        if name == "unseen sample":
            print("  ids:   ", ids)
            print("  pieces:", tok.pieces(t))
        assert tok.decode(ids) == t, "round trip failed"
    print("\nround trip decode(encode(x)) == x: OK")


if __name__ == "__main__":
    main()

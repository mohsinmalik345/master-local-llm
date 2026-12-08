# Lesson 1.2 — Tokenization

> **Track notes:** everything runs on any track (CPU is enough): the BPE trainer is pure Python and the
> tokenizer inspection loads only tokenizer files (~7 MB), not model weights. Apple / Linux / WSL2 / Windows:
> identical commands. **Prerequisites:** Lesson 1.1. **Effort:** 2–2.5 hours.

## 1. Learning objectives

After this lesson you can:

1. Explain what a **token**, a **vocabulary** and a **token ID** are, and why LLMs use *subword* tokens rather
   than characters or whole words.
2. Train a byte-level **BPE** tokenizer from scratch and encode/decode text with it (you will run one).
3. Describe how **WordPiece** and **SentencePiece** (BPE and Unigram modes) differ from byte-level BPE, and
   recognise which one a given model uses from its files.
4. Inspect a real tokenizer (Qwen2.5): IDs, special tokens, the chat template, and how numbers, whitespace, code
   and non-English text are split — and what that costs in context length, speed and money.
5. Avoid the classic tokenization bugs: wrong chat template, double BOS, missing EOS, `vocab_size` confusion.

## 2. Conceptual explanation

A neural network computes with numbers, not text. **Tokenization** is the step that turns a string into a list of
integers, and the inverse step (**detokenization**, or decoding) turns integers back into a string.

- A **token** is one unit of text the model sees as a single symbol: a whole word (`" important"`), part of a
  word (`"ization"`), a punctuation mark, a run of spaces, or even a single byte of a multi-byte character.
- The **vocabulary** is the fixed, finite list of all tokens the model knows. Qwen2.5 has 151,643 ordinary tokens
  plus 22 special tokens.
- A **token ID** is a token's position in that list — an integer such as `12095` for `" Paris"`. The model only
  ever sees IDs; the ID indexes a row of the **embedding matrix** (Lesson 1.3), which turns it into a vector.

```
"The capital of France is"
        │ tokenizer.encode
        ▼
["The", " capital", " of", " France", " is"]      ← tokens (strings)
        ▼
[785, 6722, 315, 9625, 374]                       ← token IDs (integers 0 … 151,935)
        │ model
        ▼
next-token ID 12095  ──tokenizer.decode──►  " Paris"
```

### Why not characters, why not words?

| Unit | Vocabulary size | Tokens for an English sentence | Problem |
|---|---|---|---|
| Characters / bytes | ~100–256 | many (≈1 per character) | sequences 4–5× longer → attention cost (∝ length², Lesson 2.2) and decode time grow; model must learn spelling from scratch |
| Whole words | millions (every word form, name, typo, language) | few | embedding table explodes; any unseen word becomes `<unk>` (unknown) and is lost |
| **Subwords** | 30 k – 260 k | ~1 per 0.75 English words (*heuristic*) | the compromise everyone uses: frequent words are one token, rare words split into known pieces |

The subword algorithms below all do the same job — **learn from a corpus which pieces are worth a vocabulary
slot** — and differ in how they choose pieces and how they split new text.

### The tokenizer is part of the model

A model is trained on IDs from one specific tokenizer. Row 12095 of Qwen's embedding matrix means `" Paris"`
*only* under Qwen's tokenizer. Using a different tokenizer with the same weights produces garbage, silently.
This is why every model repository ships its tokenizer files (`tokenizer.json`, `vocab.json`, `merges.txt`,
`tokenizer_config.json`) next to the weights, and why GGUF files (Module 5) embed the tokenizer inside the file.

## 3. Internal mechanics

### 3.1 Byte-Pair Encoding (BPE)

BPE began as a compression algorithm (Gage, 1994) and was adapted to neural machine translation by Sennrich et
al. (2016). GPT-2, GPT-4 (tiktoken), Llama-3, Qwen, Mistral-Nemo and most modern LLMs use **byte-level BPE**.

**Training** (done once, by the model's creators):

1. **Pre-tokenize**: split the text into "words" with a regular expression (letters together, digits apart,
   punctuation apart, a leading space attached to the word). Merges never cross these boundaries, so `"dog."`
   can never become one token with the period.
2. Start with a vocabulary of the **256 byte values**. Every string in every language is a sequence of UTF-8
   bytes, so every string can be encoded — no `<unk>` token is ever needed. This is what *byte-level* means.
3. Count every adjacent pair of symbols across the corpus (weighted by word frequency).
4. Add the most frequent pair as a new symbol ("merge"), record it, and replace it everywhere.
5. Repeat until the vocabulary reaches the target size (e.g. 151,643 − 256 = ~151 k merges for Qwen).

**Encoding** new text: pre-tokenize, turn each word into bytes, then repeatedly merge the adjacent pair whose
merge was learned **earliest** (lowest *rank*) until no learned merge applies. **Decoding** is trivial: look up the
bytes of each ID and concatenate. Decoding a *single* ID may produce an incomplete UTF-8 character (you will see
`'ि�'` below): only the full byte sequence is guaranteed to be valid text.

```
Encoding " lowest" with merges [ (e,s)→es, (es,t)→est, (l,o)→lo, (lo,w)→low, ( ,low)→ low ]
  bytes:     [' ', 'l', 'o', 'w', 'e', 's', 't']
  rank 0:    [' ', 'l', 'o', 'w', 'es', 't']          (e,s) learned first
  rank 1:    [' ', 'l', 'o', 'w', 'est']
  rank 2:    [' ', 'lo', 'w', 'est']
  rank 3:    [' ', 'low', 'est']
  rank 4:    [' low', 'est']                         → 2 tokens
```

### 3.2 WordPiece

Used by BERT and its descendants (DistilBERT, ELECTRA). Differences from BPE:

- **Merge criterion** — instead of raw pair frequency, WordPiece merges the pair with the highest
  `count(ab) / (count(a) · count(b))`: it prefers pairs whose parts rarely occur apart (a likelihood-gain
  criterion), not merely frequent pairs.
- **Continuation marker** — pieces that continue a word carry `##`: `"tokenization"` → `["token", "##ization"]`.
- **Encoding** is greedy longest-match-first from the left over the vocabulary, not replay of merges.
- Not byte-level: characters missing from the vocabulary become `[UNK]`.
- Special tokens: `[CLS]`, `[SEP]`, `[PAD]`, `[MASK]`, `[UNK]` (encoder-style models, Lesson 2.1).

### 3.3 SentencePiece (BPE or Unigram)

SentencePiece (Kudo & Richardson, 2018) is a *library* with two algorithms, used by T5, Llama-1/2, Mistral-7B,
Gemma and many multilingual models. Its key ideas:

- **No pre-tokenization**: input is a raw character stream; the space is an ordinary symbol written `▁` (U+2581).
  This matters for languages without spaces (Chinese, Japanese, Thai) and makes detokenization lossless.
- **Unigram LM mode** (Kudo, 2018): start with a *large* candidate vocabulary and *prune* it. Each token `t` has a
  probability `p(t)`; a segmentation's score is the product of its tokens' probabilities; encoding picks the most
  probable segmentation (Viterbi search). Training alternates estimating `p(t)` (EM) and removing the tokens whose
  removal hurts likelihood least. It can also *sample* alternative segmentations (subword regularization).
- **BPE mode** with **byte fallback** (Llama-2, Mistral-7B): unknown characters fall back to `<0xE6>`-style
  byte tokens, giving BPE-like "never unknown" behaviour.

| | Byte-level BPE | WordPiece | SentencePiece-Unigram |
|---|---|---|---|
| Builds vocab by | merging up from bytes | merging up from characters | pruning down from a big set |
| Merge/choice criterion | pair frequency | `count(ab)/(count(a)count(b))` | likelihood loss when removed |
| Encoding | replay merges by rank | greedy longest match | most probable segmentation (Viterbi) |
| Unknown text | impossible (bytes) | `[UNK]` | `<unk>` unless byte fallback |
| Space marker | `Ġ` in vocab files (byte 0x20 mapped to a printable char) | none / `##` for continuations | `▁` |
| Typical models | GPT-2/4, Llama-3, Qwen, DeepSeek | BERT | T5, Llama-2, Gemma |

**How to identify which one a model uses:** open `tokenizer.json` and look at `"model": {"type": ...}`
(`"BPE"`, `"WordPiece"`, `"Unigram"`). A `merges.txt` file means BPE; a `tokenizer.model` file is a SentencePiece
protobuf; `Ġ` in the vocabulary means GPT-2-style byte-level BPE; `▁` means SentencePiece; `##` means WordPiece.

### 3.4 Special tokens and the chat template

**Special tokens** are vocabulary entries that never come from ordinary text; they carry structure:

| Qwen2.5 token | ID | Role |
|---|---|---|
| `<|endoftext|>` | 151643 | document separator in pretraining; used as **pad** token; one of the two EOS IDs |
| `<|im_start|>` | 151644 | starts a chat turn (`im` = "input message", ChatML format) |
| `<|im_end|>` | 151645 | ends a turn — **the EOS token for the instruct model** |
| `<|object_ref_start|>` … `<|box_end|>` | 151646 … | reserved for vision/grounding variants |

An **instruct** (chat) model was fine-tuned on conversations rendered in one exact text format, the
**chat template**. If you send raw text instead, the model sees a format it was not tuned on and quality drops.
The template is a Jinja program stored in `tokenizer_config.json` (or `chat_template.jinja`) and applied by
`tokenizer.apply_chat_template(messages, add_generation_prompt=True)`. `add_generation_prompt=True` appends
`<|im_start|>assistant\n` so the model's next token begins the answer.

## 4. Mathematics

**Pair statistics.** Let the pre-tokenized corpus be a multiset of words `w` with counts `c(w)`, each word a
sequence of symbols `s_1 … s_n`. The BPE pair count is

```
count(a, b) = Σ_w c(w) · #{ i : s_i = a and s_{i+1} = b in w }
```

and each training step merges `argmax_{(a,b)} count(a, b)`. This is a *greedy* compression algorithm: every merge
reduces the corpus length (in symbols) by exactly `count(a, b)`. It does not find the globally shortest encoding.

**Worked example** (the corpus from Sennrich et al.): `low ×5, lower ×2, newest ×6, widest ×3`.

| Pair | Occurs in | Count |
|---|---|---|
| e s | newest (6) + widest (3) | **9** |
| s t | newest (6) + widest (3) | **9** |
| w e | lower (2) + newest (6) | 8 |
| l o | low (5) + lower (2) | 7 |
| o w | low (5) + lower (2) | 7 |

Merge 1: `e s → es` (tie with `s t` broken by a fixed rule). Corpus length drops by 9 symbols, from 5·3 + 2·5 +
6·6 + 3·6 = 79 to 70. Now `es t` occurs 9 times → merge 2: `es t → est` (70 → 61). Then `l o` (7), then `lo w`
(7). After 4 merges `"lowest"` (never seen in training!) encodes as `low` + `est`: the tokenizer generalised.

**WordPiece score** for the same corpus after initialisation: `count(e) = 6·2 + 3 + 2 = 17` (newest has two e's,
widest and lower one each), `count(s) = 9`, `count(es) = 9` → score `9 / (17·9) = 0.059`. Compare
`count(i) = count(d) = count(id) = 3` → `3/(3·3) = 0.333`, and `count(l) = count(o) = count(lo) = 7` →
`7/(7·7) = 0.143`. WordPiece merges `i d` first, then `l o`, while `e s`, the most *frequent* pair, waits: the
criterion rewards pairs whose parts never appear apart.

**Unigram segmentation** of `x` into tokens `t_1…t_m`: `P(x) = Π_i p(t_i)`, encoding picks
`argmax over segmentations` of `Σ_i log p(t_i)` by dynamic programming in O(n·L) for length n and max token length L.

**Compression ratio** = bytes (or characters) per token. It determines how much text fits in a context window and
how many forward passes a reply costs:

```
tokens needed = characters / (characters per token)
```

Measured on Qwen2.5 below: English prose 6.5 chars/token for one sentence (≈4 is a common English average —
*heuristic*), Hindi 1.12 chars/token. The same 1,000-character answer costs ~250 decode steps in English and
~890 in Hindi: **3.6× the latency, context use and API price**, from tokenization alone.

**Embedding memory** grows linearly with vocabulary size `V` and hidden size `D`:
`bytes = V · D · bytes_per_param`. Qwen2.5-0.5B: `151,936 × 896 × 2 B = 272 MB` in bf16, **27.6 % of all
parameters** (measured in Lesson 1.3). For Llama-3-8B (`V = 128,256`, `D = 4096`, untied input and output
matrices): `2 × 128,256 × 4,096 × 2 B = 2.1 GB` — 13 % of an 8 B model. Big vocabularies are cheap per token
of text in large models but expensive in small ones.

## 5. Practical implementation

### 5.1 BPE from scratch

[`code/bpe_from_scratch.py`](code/bpe_from_scratch.py) implements training (`train_bpe`), encoding by merge rank
(`BPETokenizer._encode_word`) and decoding, about 80 lines of real logic. Read it top to bottom before running.

```bash
cd modules/01-llm-fundamentals/code
python bpe_from_scratch.py --merges 300
```

Output on the reference machine:

```
corpus: 807 characters, 816 bytes, 194 pre-tokens
learned 110 merges -> vocabulary size 366

first 15 merges (rank: left + right -> new token):
    0: b' ' + b'a' -> b' a'
    1: b' ' + b't' -> b' t'
    2: b'e' + b'n' -> b'en'
    3: b' ' + b's' -> b' s'
    4: b'r' + b'e' -> b're'
    5: b'o' + b'k' -> b'ok'
    6: b'ok' + b'en' -> b'oken'
    7: b'e' + b's' -> b'es'
    8: b'e' + b'r' -> b'er'
    9: b' ' + b'w' -> b' w'
   10: b'l' + b'e' -> b'le'
   11: b'h' + b'e' -> b'he'
   12: b'd' + b's' -> b'ds'
   13: b'o' + b'r' -> b'or'
   14: b' t' + b'oken' -> b' token'

training text: 816 bytes -> 373 tokens (2.19 bytes/token)

unseen sample: 66 bytes -> 38 tokens (1.74 bytes/token)
  ids:    [84, 267, 351, 289, 344, 259, 322, 115, 32, 49, 50, 51, 52, 53, 54, 55, 279, 291, 97, 195, 175, 314, 32, 230, 157, 177, 228, 186, 172, 32, 240, 159, 153, 130, 292, 285, 289, 46]
  pieces: ['T', 'he', ' new', 'est', ' tokenizer', ' s', 'plit', 's', ' ', '1', '2', '3', '4', '5', '6', '7', ' and', ' n', 'a', '\\xc3', '\\xaf', 've', ' ', '\\xe6', '\\x9d', '\\xb1', '\\xe4', '\\xba', '\\xac', ' ', '\\xf0', '\\x9f', '\\x99', '\\x82', ' l', 'ow', 'est', '.']

round trip decode(encode(x)) == x: OK
```

What to notice:

- Only 110 of the requested 300 merges were learned: the script stops when the best pair occurs once (merging it
  teaches nothing reusable). Real tokenizers train on hundreds of gigabytes, so this never happens to them.
- `' token'` became a single token by merge 14 because "token" is frequent in this paragraph. Frequency in the
  training corpus is the *only* thing BPE optimises.
- `newest` and `lowest` reuse `est`; the unseen word `naïve` falls back to raw bytes for `ï` (`\xc3\xaf`), and
  `東京` and `🙂` are 6 and 4 bytes. Nothing is ever unknown — that is the byte-level guarantee.
- Bytes per token is 2.19 on the training text but 1.74 on unseen text: **a tokenizer compresses best the kind of
  text it was trained on.** This is the root of the language-cost gap measured below.

### 5.2 Inspecting the real Qwen2.5 tokenizer

[`code/inspect_tokenizer.py`](code/inspect_tokenizer.py) loads only the tokenizer.

```bash
python modules/01-llm-fundamentals/code/inspect_tokenizer.py        # from the course root
```

Output on the reference machine (transformers 5.25.1):

```
tokenizer class      : Qwen2Tokenizer
len(tokenizer)       : 151665  (base vocab 151643 + 22 added tokens)
special tokens map   : {'eos_token': '<|im_end|>', 'pad_token': '<|endoftext|>'}
added (special) tokens, first 8:
    151643  '<|endoftext|>'              special=True
    151644  '<|im_start|>'               special=True
    151645  '<|im_end|>'                 special=True
    151646  '<|object_ref_start|>'       special=True
    151647  '<|object_ref_end|>'         special=True
    151648  '<|box_start|>'              special=True
    151649  '<|box_end|>'                special=True
    151650  '<|quad_start|>'             special=True
eos_token / id       : '<|im_end|>' / 151645
pad_token / id       : '<|endoftext|>' / 151643
bos_token            : None  (Qwen does not prepend a BOS token)
model_max_length     : 131072
vocab lookups        : 'hello'->14990  'Ġhello'->23811  'Hello'->9707

[english] 39 chars, 39 UTF-8 bytes -> 6 tokens (6.50 chars/token)
   ids    [3323, 2022, 374, 28292, 2989, 13]
   pieces ['Token', 'ization', 'Ġis', 'Ġsurprisingly', 'Ġimportant', '.']
   decoded one by one ['Token', 'ization', ' is', ' surprisingly', ' important', '.']
[leading space] 24 chars, 24 UTF-8 bytes -> 6 tokens (4.00 chars/token)
   ids    [14990, 21927, 220, 23811, 198, 14990]
   pieces ['hello', 'ĠHello', 'Ġ', 'Ġhello', 'Ċ', 'hello']
   decoded one by one ['hello', ' Hello', ' ', ' hello', '\n', 'hello']
[numbers] 50 chars, 50 UTF-8 bytes -> 31 tokens (1.61 chars/token)
   ids    [641, 220, 17, 15, 17, 19, 279, 3349, 16009, 504, 220, 16, 17, 18, 19, 20, 21, 22, 311, 220, 18, 13, 16, 19, 16, 20, 24, 68, 16, 15, 13]
   pieces ['In', 'Ġ', '2', '0', '2', '4', 'Ġthe', 'Ġprice', 'Ġrose', 'Ġfrom', 'Ġ', '1', '2', '3', '4', '5', '6', '7', 'Ġto', 'Ġ', '3', '.', '1', '4', '1', '5', '9', 'e', '1', '0', '.']
[code] 35 chars, 35 UTF-8 bytes -> 12 tokens (2.92 chars/token)
   pieces ['def', 'Ġf', '(x', '):Ċ', 'ĠĠĠ', 'Ġreturn', 'Ġx', '**', '2', 'Ġ', 'Ġ#', 'Ġsquare']
[german] 43 chars, 44 UTF-8 bytes -> 11 tokens (3.91 chars/token)
   decoded one by one ['Die', ' Straßen', 'b', 'ahn', 'hal', 'test', 'elle', ' ist', ' gesch', 'lossen', '.']
[hindi] 19 chars, 51 UTF-8 bytes -> 17 tokens (1.12 chars/token)
   decoded one by one ['म', 'ु', 'झ', 'े', ' ह', 'ि�', '�', 'द', 'ी', ' प', 'स', 'ं', 'द', ' ह', '�', '�', '।']
[chinese] 10 chars, 30 UTF-8 bytes -> 6 tokens (1.67 chars/token)
   decoded one by one ['大型', '语言', '模型', '很有', '用', '。']
[emoji] 12 chars, 18 UTF-8 bytes -> 5 tokens (2.40 chars/token)
   decoded one by one ['I', ' love', ' it', ' 🙂', '🚀']

chat template rendered as text (add_generation_prompt=True):
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is 2+2?<|im_end|>
<|im_start|>assistant

-> 26 token ids: [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 3838, 374, 220, 17, 10, 17, 30, 151645, 198, 151644, 77091, 198]
   of which special: [(151644, '<|im_start|>'), (151645, '<|im_end|>'), (151644, '<|im_start|>'), (151645, '<|im_end|>'), (151644, '<|im_start|>')]

without a system message the template inserts a default one:
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
What is 2+2?<|im_end|>
<|im_start|>assistant
```

(Some long `ids`/`pieces` lines are trimmed above; the script prints all of them.) Reading the output:

- **Whitespace is part of the token.** `hello`, `Ġhello` (with a leading space) and `Hello` are three unrelated
  IDs (14990, 23811, 9707). `Ġ` is how the byte 0x20 (space) is *displayed* in the vocabulary file; `Ċ` is the
  newline. A trailing space in your prompt (`"Answer: "`) forces the model to continue after a bare `Ġ` token, a
  combination rarely seen in training — a classic cause of odd outputs.
- **Numbers are split into single digits.** `2024` → `2`,`0`,`2`,`4`; `1234567` is 7 tokens. Qwen does this
  deliberately so arithmetic sees consistent digit units (Llama-3's tokenizer instead uses groups of up to 3 digits); the cost is many tokens for numeric data (31 tokens for a 50-character sentence).
- **Code** keeps indentation runs as tokens (`ĠĠĠ`) and fuses punctuation (`):Ċ`).
- **Non-English text is more expensive.** Chinese is well covered (Qwen's training data is heavily Chinese:
  `大型`, `语言`, `模型` are single tokens). German compounds split into pieces. Hindi costs ~1 token per character
  and some IDs are *partial* UTF-8 characters, shown as `�` when decoded alone — decode whole sequences, never
  token-by-token, when streaming (Module 15 shows how streaming decoders buffer incomplete bytes).
- **No BOS token.** Qwen's tokenizer does not prepend a beginning-of-sequence token; Llama-family tokenizers do
  (`<|begin_of_text|>`). Code that adds one manually *and* lets the tokenizer add one produces a double BOS.
- **The chat template** wraps each message in `<|im_start|>role\n … <|im_end|>\n`. With no system message, Qwen2.5's
  template inserts "You are Qwen, created by Alibaba Cloud…" — a 21-token system block you did not write. When you count prompt
  tokens, count the *rendered* template.
- **transformers 5 detail:** `apply_chat_template(..., tokenize=True)` (the default) now returns a `BatchEncoding`
  (a dict with `input_ids` and `attention_mask`), not a bare list; index it with `["input_ids"]`.

### 5.3 Vocabulary size vs embedding rows

`config.json` says `"vocab_size": 151936`, but `len(tokenizer)` is 151,665. The embedding matrix has **271 more
rows than there are tokens**. They are padding so the row count is a multiple of 128 (151,936 = 128 × 1,187),
which keeps matrix multiplications aligned to GPU tile sizes. The unused rows are never produced by the tokenizer;
the model can (rarely) assign them probability, which is one reason generation code should restrict sampling to
real IDs if it ever sees an ID ≥ `len(tokenizer)`. **Always size things by `config.vocab_size` for tensors and by
`len(tokenizer)` for valid tokens.**

## 6. Performance implications

| Effect | Mechanism | Magnitude (measured / computed) |
|---|---|---|
| Context capacity | a 32,768-token window holds `32,768 × chars/token` characters | ~213 k chars of prose like the English sample at 6.5 c/t vs ~37 k chars of Hindi at 1.12 c/t |
| Decode latency | one forward pass per token | the same reply in Hindi needs ~3.6× more decode steps than in English (above) |
| Prefill compute | ∝ prompt tokens (∝ tokens² for attention, Lesson 2.2) | numeric tables tokenized digit-by-digit can be 2–3× more tokens than prose |
| Embedding + output-layer memory | `V × D` params, twice if untied | 272 MB of 988 MB for Qwen2.5-0.5B bf16 |
| Output-layer compute per token | `2·V·D` FLOPs for the final projection | 2 × 151,936 × 896 = 272 MFLOPs per token, ~28 % of the 0.5B model's ~1 GFLOP/token |
| Tokenizer CPU time | Rust "fast" tokenizers, ~MB/s per core | negligible for chat; noticeable only when tokenizing GB-scale datasets |

The key engineering consequence: **all LLM costs — context limits, latency, KV-cache memory (Module 7) and API
prices — are counted in tokens, and the characters-per-token ratio depends on the language, the content type and
the tokenizer.** Measure it on your own data before planning capacity.

## 7. Experiments

1. **Vocabulary size vs compression.** Train the from-scratch BPE on a larger text (any public-domain book saved as
   UTF-8, e.g. from Project Gutenberg) with `--merges 100, 500, 2000, 5000`. Record bytes/token on held-out text.
   *Expect* steep gains for the first few hundred merges, then diminishing returns: the most frequent pairs are
   learned first, so each additional merge saves fewer symbols.
2. **Your language.** Run `inspect_tokenizer.py --text "..."` with one paragraph in each language you care about.
   Record chars/token. *Expect* English and Chinese to be cheapest on Qwen; scripts under-represented in its
   training data (Hindi, Tamil, Amharic) to be 3–5× more expensive.
3. **Leading-space trap.** Tokenize `"Answer:"` and `"Answer: "`. Note that the second ends with a lone `Ġ`
   (ID 220). Later, in Lesson 1.4, compare the model's next-token distributions for both prompts.
4. **Compare tokenizers** (downloads only tokenizer files, a few MB each):
   `AutoTokenizer.from_pretrained("openai-community/gpt2")`, `"google-bert/bert-base-uncased"`,
   `"google-t5/t5-small"`. Tokenize the same sentence; identify BPE (`Ġ`), WordPiece (`##`) and SentencePiece (`▁`).

## 8. Common mistakes

- **Prompting an instruct model without its chat template.** Quality drops sharply and the model may never emit
  `<|im_end|>`, so generation runs to `max_new_tokens`.
- **Double BOS / missing BOS** on Llama-style models when you add special tokens yourself *and* call the tokenizer
  with `add_special_tokens=True`.
- **Decoding token by token for streaming** and printing `�` for split multi-byte characters.
- **Assuming 1 token = 1 word** when sizing context or costs. Measure; numbers, code and non-English text break the
  rule badly.
- **Using `tokenizer.vocab_size` to size the embedding.** In transformers it excludes added tokens (151,643 here),
  while the matrix has `config.vocab_size` = 151,936 rows.
- **Mixing tokenizers and weights** from different models or revisions (e.g. a fine-tune that added tokens).
- **Trailing whitespace in prompts** (see Experiment 3).

## 9. Best practices

- Always build prompts with `apply_chat_template(..., add_generation_prompt=True)` for chat models, and inspect the
  rendered text once with `tokenize=False`.
- Count tokens with the model's own tokenizer, on the rendered template, never with a word count.
- Keep the tokenizer and weights from the same repository **and revision** (Module 10 pins revisions).
- For streaming, use an incremental detokenizer (e.g. transformers' `TextStreamer`/`TextIteratorStreamer`) that
  holds back incomplete UTF-8.
- When evaluating multilingual deployments, report tokens/character per language; it drives both latency and cost.

## 10. Knowledge checks

1. Why can a byte-level BPE tokenizer never produce an unknown token, while WordPiece can?
2. In the BPE worked example, why does `"lowest"` encode in two tokens though it never appeared in training?
3. Qwen's `config.json` has `vocab_size: 151936` but the tokenizer has 151,665 entries. Explain the difference and
   which number to use when (a) allocating the logits tensor, (b) validating a generated ID.
4. A product answers in Hindi with replies averaging 600 characters. Using the measured ratios, roughly how many
   decode steps does a reply cost in Hindi vs English? If decode runs at 60 tokens/s, what is the latency of each?
5. How do you tell from a model repository's files whether its tokenizer is byte-level BPE, WordPiece or SentencePiece?
6. *Implementation:* extend `BPETokenizer` with `save(path)`/`load(path)` that store merges as hex pairs, and verify
   that a loaded tokenizer encodes identically.
7. *Implementation:* compute WordPiece scores instead of raw counts in `train_bpe` (one-line change in the `max` key)
   and compare the first 15 merges with the BPE ones.

<details>
<summary>Answers</summary>

1. Its base vocabulary contains all 256 byte values, and any string is a sequence of UTF-8 bytes; in the worst case
   each byte is its own token. WordPiece's base vocabulary is a set of characters, so a character not in it maps to
   `[UNK]`.
2. Encoding applies learned merges, not whole words: `e s→es`, `es t→est`, `l o→lo`, `lo w→low` all apply inside
   "lowest", leaving `low` + `est`.
3. The extra 271 rows pad the embedding/output matrix to a multiple of 128 for efficient GPU matmuls. (a) logits
   have `config.vocab_size` = 151,936 entries (the output layer has that many rows); (b) a valid token ID is
   `< len(tokenizer)` = 151,665.
4. Hindi at 1.12 chars/token: 600 / 1.12 ≈ 536 tokens → ~8.9 s at 60 tok/s. English at ~4–6.5 chars/token:
   ~92–150 tokens → ~1.5–2.5 s. (Exact ratios depend on the text; measure yours.)
5. `tokenizer.json` → `model.type` is `BPE`, `WordPiece` or `Unigram`; `merges.txt` + `Ġ` in `vocab.json` →
   GPT-2-style byte-level BPE; `tokenizer.model` (protobuf) + `▁` → SentencePiece; `##` continuations → WordPiece.
6. Store `[(a.hex(), b.hex()) for a, b in merges]` as JSON; load with `bytes.fromhex`; assert
   `loaded.encode(t) == tok.encode(t)` for several texts.
7. Count single symbols too (`sym_counts[s] += count`) and use key `pair_counts[p] / (sym_counts[a] * sym_counts[b])`.
   You will see merges of rare-but-inseparable pairs (often parts of one specific word) appear earlier than common
   pairs such as `' t'`.
</details>

## References

- Sennrich, Haddow, Birch (2016). *Neural Machine Translation of Rare Words with Subword Units.* https://arxiv.org/abs/1508.07909
- Radford et al. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2, byte-level BPE). https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Wu et al. (2016). *Google's Neural Machine Translation System* (WordPiece in practice). https://arxiv.org/abs/1609.08144
- Kudo (2018). *Subword Regularization* (Unigram LM tokenizer). https://arxiv.org/abs/1804.10959
- Kudo & Richardson (2018). *SentencePiece.* https://arxiv.org/abs/1808.06226
- Hugging Face Tokenizers documentation. https://huggingface.co/docs/tokenizers
- Hugging Face, *Chat templates.* https://huggingface.co/docs/transformers/chat_templating
- Qwen Team (2024). *Qwen2 Technical Report* (tokenizer: byte-level BPE, 151,643 regular tokens). https://arxiv.org/abs/2407.10671
- OpenAI tiktoken (fast BPE implementation). https://github.com/openai/tiktoken

"""Inspect a real tokenizer: vocabulary, special tokens, chat template, and how tricky text is split.  Lesson 1.2.

Only the tokenizer files are loaded (a few MB), not the model weights.

Run:  python inspect_tokenizer.py
      python inspect_tokenizer.py --model Qwen/Qwen2.5-0.5B-Instruct --text "your own text"
"""
import argparse
import sys

import llmlab

SAMPLES = {
    "english": "Tokenization is surprisingly important.",
    "leading space": "hello Hello  hello\nhello",
    "numbers": "In 2024 the price rose from 1234567 to 3.14159e10.",
    "code": "def f(x):\n    return x**2  # square",
    "german": "Die Straßenbahnhaltestelle ist geschlossen.",
    "hindi": "मुझे हिंदी पसंद है।",
    "chinese": "大型语言模型很有用。",
    "emoji": "I love it 🙂🚀",
}


def show(tok, label, text):
    ids = tok.encode(text, add_special_tokens=False)
    pieces = tok.convert_ids_to_tokens(ids)
    n_bytes = len(text.encode("utf-8"))
    print(f"[{label}] {len(text)} chars, {n_bytes} UTF-8 bytes -> {len(ids)} tokens "
          f"({len(text) / len(ids):.2f} chars/token)")
    print(f"   ids    {ids}")
    # Byte-level BPE vocab entries are stored with a printable byte->unicode map: 'Ġ' = space, 'Ċ' = newline.
    print(f"   pieces {pieces}")
    print(f"   decoded one by one {[tok.decode([i]) for i in ids]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=llmlab.DEFAULT_MODEL)
    ap.add_argument("--text", help="extra text to tokenize")
    args = ap.parse_args()
    try:
        from transformers import AutoTokenizer
    except ImportError:
        sys.exit("transformers is not installed: pip install transformers")
    tok = AutoTokenizer.from_pretrained(args.model)

    print(f"tokenizer class      : {type(tok).__name__}")
    print(f"len(tokenizer)       : {len(tok)}  (base vocab {tok.vocab_size} + {len(tok) - tok.vocab_size} added tokens)")
    print(f"special tokens map   : {tok.special_tokens_map}")
    print("added (special) tokens, first 8:")
    for tid, added in list(tok.added_tokens_decoder.items())[:8]:
        print(f"   {tid:7d}  {added.content!r:28} special={added.special}")
    print(f"eos_token / id       : {tok.eos_token!r} / {tok.eos_token_id}")
    print(f"pad_token / id       : {tok.pad_token!r} / {tok.pad_token_id}")
    print(f"bos_token            : {tok.bos_token!r}  (Qwen does not prepend a BOS token)")
    print(f"model_max_length     : {tok.model_max_length}")
    print(f"vocab lookups        : 'hello'->{tok.convert_tokens_to_ids('hello')}  "
          f"'Ġhello'->{tok.convert_tokens_to_ids('Ġhello')}  'Hello'->{tok.convert_tokens_to_ids('Hello')}\n")

    for label, text in SAMPLES.items():
        show(tok, label, text)
    if args.text:
        show(tok, "yours", args.text)

    messages = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is 2+2?"}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    print("\nchat template rendered as text (add_generation_prompt=True):")
    print(prompt)
    enc = tok.apply_chat_template(messages, add_generation_prompt=True)  # transformers 5: returns a BatchEncoding
    ids = enc["input_ids"]
    print(f"-> {len(ids)} token ids: {ids}")
    print(f"   of which special: {[(i, tok.decode([i])) for i in ids if i in tok.all_special_ids or i >= tok.vocab_size]}")
    no_sys = tok.apply_chat_template(messages[1:], tokenize=False, add_generation_prompt=True)
    print("\nwithout a system message the template inserts a default one:")
    print(no_sys)


if __name__ == "__main__":
    main()

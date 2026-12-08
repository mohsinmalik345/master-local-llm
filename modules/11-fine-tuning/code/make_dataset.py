"""Generate a tiny, deterministic support-ticket triage dataset for the Lesson 11.4 SFT lab.

Task: read a customer message, answer with ONE line of strict JSON:
    {"category": "billing|shipping|technical|account", "urgency": "low|high", "product": "<product name>"}

Why synthetic: we need (1) a task whose answers can be scored exactly, (2) a house convention the base model cannot
know in advance (the exact key order / no code fences / the urgency rule), and (3) zero licence or download issues.
Held-out test products never appear in training, so the test measures generalisation, not memorisation.

Run:  python modules/11-fine-tuning/code/make_dataset.py   ->  code/data/triage_{train,test}.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SYSTEM = ("You are a support-ticket triage assistant. Reply with only a JSON object with keys "
          "\"category\" (billing, shipping, technical or account), \"urgency\" (low or high) and \"product\".")

TEMPLATES = {
    "billing": ["I was charged twice for my {p}.", "Can I get a refund for the {p} I returned last week?",
                "The invoice for my {p} shows the wrong amount.", "Why did the price of the {p} change after I paid?",
                "My card was billed but the {p} order shows as unpaid."],
    "shipping": ["My {p} still hasn't arrived.", "The tracking number for my {p} doesn't work.",
                 "The {p} arrived with a crushed box.", "Can you change the delivery address for my {p}?",
                 "The courier says my {p} was delivered but I never got it."],
    "technical": ["My {p} keeps restarting by itself.", "The {p} won't turn on after the update.",
                  "I get error E42 when I start the {p}.", "The app can't connect to my {p}.",
                  "The {p} makes a grinding noise and stops."],
    "account": ["I can't log in to manage my {p}.", "How do I change the email on the account linked to my {p}?",
                "I need to reset my password to register the {p}.", "Someone else registered my {p} to their account.",
                "Please delete my account; I no longer use the {p}."],
}
URGENT = ["This is urgent!", "I need this fixed today.", "Please help ASAP.", "This is the third time I'm asking."]
CALM = ["Thanks.", "No rush.", "Whenever you get a chance.", ""]
TRAIN_PRODUCTS = ["AeroBlend 300", "Lumo desk lamp", "TerraBoots X2", "Kestrel e-bike", "Nimbus router",
                  "PocketCam Mini", "Orchid air purifier", "Vela smartwatch", "Granite kettle", "Pixel-Pal tablet"]
TEST_PRODUCTS = ["Solace headphones", "Atlas treadmill", "Brisk coffee grinder", "Quill e-reader"]


def make(products, n, rng):
    rows = []
    for _ in range(n):
        cat = rng.choice(sorted(TEMPLATES))
        p = rng.choice(products)
        high = rng.random() < 0.4
        msg = (rng.choice(TEMPLATES[cat]).format(p=p) + " " + rng.choice(URGENT if high else CALM)).strip()
        answer = json.dumps({"category": cat, "urgency": "high" if high else "low", "product": p})
        rows.append({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg},
                                  {"role": "assistant", "content": answer}]})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-train", type=int, default=320)
    ap.add_argument("--n-test", type=int, default=80)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default=str(Path(__file__).parent / "data"))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in [("train", make(TRAIN_PRODUCTS, args.n_train, rng)), ("test", make(TEST_PRODUCTS, args.n_test, rng))]:
        path = out / f"triage_{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(f"wrote {len(rows)} rows -> {path}")
    print("example:", json.dumps(rows[0]["messages"][1:], indent=None))


if __name__ == "__main__":
    main()

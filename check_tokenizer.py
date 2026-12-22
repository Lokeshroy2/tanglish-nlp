"""Inspect how a tokenizer splits Tanglish text (UNK rate, token length)."""
import argparse

import pandas as pd
from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--model", default="google/muril-base-cased")
args = p.parse_args()

tok = AutoTokenizer.from_pretrained(args.model)
df = pd.read_csv("data/train.csv")
texts = df["text"].fillna("").tolist()

print(f"Model: {args.model} | vocab size: {tok.vocab_size}\n")
for t in texts[:5]:
    ids = tok(t)["input_ids"]
    print(t[:80])
    print("  ->", tok.convert_ids_to_tokens(ids)[:20], "\n")

sample = texts[:2000]
enc = tok(sample)["input_ids"]
n_tokens = sum(len(x) for x in enc)
n_unk = sum(x.count(tok.unk_token_id) for x in enc)
unique_inputs = len({tuple(x) for x in enc})
print(f"UNK rate: {n_unk / n_tokens:.1%} | avg tokens/comment: {n_tokens / len(enc):.1f}")
print(f"Unique tokenized inputs: {unique_inputs} / {len(enc)}")
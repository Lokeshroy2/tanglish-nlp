"""Predict Tanglish sentiment with the TF-IDF + transformer ensemble."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELS = Path("models")


class TanglishSentiment:
    def __init__(self):
        cfg = json.loads((MODELS / "ensemble_config.json").read_text())
        self.w = cfg["w_tfidf"]
        self.labels = cfg["labels"]
        self.tfidf = joblib.load(MODELS / "tfidf_lr.joblib")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(cfg["transformer"])
        self.model = (AutoModelForSequenceClassification.from_pretrained(cfg["transformer"])
                      .to(self.device).eval())
        self.order = [self.model.config.label2id[l] for l in self.labels]

    @torch.no_grad()
    def probs(self, texts):
        """Return (tfidf_probs, transformer_probs, ensemble_probs), columns = self.labels."""
        p_t = self.tfidf.predict_proba([t.lower() for t in texts])
        enc = self.tok(texts, truncation=True, max_length=128, padding=True,
                       return_tensors="pt").to(self.device)
        p_x = torch.softmax(self.model(**enc).logits.float(), -1)[:, self.order].cpu().numpy()
        return p_t, p_x, self.w * p_t + (1 - self.w) * p_x

    def predict(self, texts):
        _, _, p = self.probs(texts)
        return [(self.labels[i], float(row[i])) for row, i in zip(p, p.argmax(1))]

    def top3(self, row):
        idx = np.argsort(row)[::-1][:3]
        return ", ".join(f"{self.labels[i]} {row[i]:.2f}" for i in idx)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("texts", nargs="*", help="comments to classify")
    p.add_argument("--explain", action="store_true", help="show each model's top-3 probabilities")
    args = p.parse_args()

    clf = TanglishSentiment()
    texts = args.texts or [
        "padam vera level, thalaivar mass da",
        "worst movie, total waste of money",
        "padam semma mokka, kaasu waste",
        "first half super but second half mokka",
        "trailer eppo release aagum?",
    ]
    p_t, p_x, p_e = clf.probs(texts)
    for i, text in enumerate(texts):
        j = p_e[i].argmax()
        print(f"{clf.labels[j]:<15} {p_e[i][j]:.2f}  | {text}")
        if args.explain:
            print(f"    tfidf      : {clf.top3(p_t[i])}")
            print(f"    transformer: {clf.top3(p_x[i])}")
            print(f"    ensemble   : {clf.top3(p_e[i])}\n")


if __name__ == "__main__":
    main()
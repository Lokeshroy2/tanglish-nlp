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
    def predict(self, texts):
        p_t = self.tfidf.predict_proba([t.lower() for t in texts])
        enc = self.tok(texts, truncation=True, max_length=128, padding=True,
                       return_tensors="pt").to(self.device)
        p_x = torch.softmax(self.model(**enc).logits.float(), -1)[:, self.order].cpu().numpy()
        probs = self.w * p_t + (1 - self.w) * p_x
        return [(self.labels[i], float(p[i])) for p, i in zip(probs, probs.argmax(1))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("texts", nargs="*", help="comments to classify")
    args = p.parse_args()

    clf = TanglishSentiment()
    texts = args.texts or [
        "padam vera level, thalaivar mass da",
        "worst movie, total waste of money",
        "first half super but second half mokka",
        "trailer eppo release aagum?",
    ]
    for text, (label, conf) in zip(texts, clf.predict(texts)):
        print(f"{label:<15} {conf:.2f}  | {text}")


if __name__ == "__main__":
    main()
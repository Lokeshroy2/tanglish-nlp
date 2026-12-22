"""Stage 4: ensemble TF-IDF LR + fine-tuned transformer by weighted probability averaging."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA = Path("data")
OUT = Path("outputs")
MODELS = Path("models")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--transformer", default="models/distil_v1/best")
    return p.parse_args()


def load(split):
    df = pd.read_csv(DATA / f"{split}.csv")
    return df["text"].fillna(""), df["label_name"]


def tfidf_model():
    vec = FeatureUnion([
        ("w", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    return Pipeline([("vec", vec),
                     ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))])


@torch.no_grad()
def transformer_probs(path, texts, labels, batch=64):
    tok = AutoTokenizer.from_pretrained(path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    order = [model.config.label2id[l] for l in labels]  # align with sklearn label order
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], truncation=True, max_length=128,
                  padding=True, return_tensors="pt").to(device)
        out.append(torch.softmax(model(**enc).logits.float(), dim=-1)[:, order].cpu().numpy())
    return np.vstack(out)


def scores(y, pred):
    return {"accuracy": round(accuracy_score(y, pred), 4),
            "macro_f1": round(f1_score(y, pred, average="macro"), 4),
            "weighted_f1": round(f1_score(y, pred, average="weighted"), 4)}


def main():
    args = parse_args()
    X_tr, y_tr = load("train")
    X_val, y_val = load("validation")
    X_te, y_te = load("test")

    tfidf = tfidf_model().fit(X_tr.str.lower(), y_tr)
    labels = list(tfidf.classes_)
    p_val_t = tfidf.predict_proba(X_val.str.lower())
    p_te_t = tfidf.predict_proba(X_te.str.lower())

    p_val_x = transformer_probs(args.transformer, X_val.tolist(), labels)
    p_te_x = transformer_probs(args.transformer, X_te.tolist(), labels)

    print(f"{'w_tfidf':>8} {'val macroF1':>12} {'val wF1':>9}")
    best_w, best_f1 = 0.0, -1
    for w in np.round(np.arange(0, 1.01, 0.1), 1):
        pred = np.array(labels)[(w * p_val_t + (1 - w) * p_val_x).argmax(1)]
        s = scores(y_val, pred)
        print(f"{w:>8} {s['macro_f1']:>12.3f} {s['weighted_f1']:>9.3f}")
        if s["macro_f1"] > best_f1:
            best_w, best_f1 = float(w), s["macro_f1"]

    test_pred = np.array(labels)[(best_w * p_te_t + (1 - best_w) * p_te_x).argmax(1)]
    result = {"transformer": args.transformer, "w_tfidf": best_w,
              "val_macro_f1": best_f1, "test": scores(y_te, test_pred)}

    print(f"\nBest weight on val: w_tfidf={best_w} (transformer={1 - best_w:.1f})")
    print(f"TEST: {result['test']}\n")
    print(classification_report(y_te, test_pred, digits=3, zero_division=0))

    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    (OUT / "ensemble_results.json").write_text(json.dumps(result, indent=2))
    joblib.dump(tfidf, MODELS / "tfidf_lr.joblib")
    (MODELS / "ensemble_config.json").write_text(json.dumps(
        {"transformer": args.transformer, "w_tfidf": best_w, "labels": labels}, indent=2))
    print(f"Saved -> {OUT / 'ensemble_results.json'}, models/tfidf_lr.joblib, "
          f"models/ensemble_config.json")


if __name__ == "__main__":
    main()
"""Stage 2: classical ML baselines (TF-IDF + Logistic Regression)."""
import json
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

DATA = Path("data")
OUT = Path("outputs")


def load(split):
    df = pd.read_csv(DATA / f"{split}.csv")
    return df["text"].fillna("").str.lower(), df["label_name"]


def word_tfidf():
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def char_tfidf():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)


def lr(balanced=False):
    return LogisticRegression(max_iter=3000, class_weight="balanced" if balanced else None)


EXPERIMENTS = {
    "majority": Pipeline([("vec", word_tfidf()),
                          ("clf", DummyClassifier(strategy="most_frequent"))]),
    "word_tfidf_lr": Pipeline([("vec", word_tfidf()), ("clf", lr())]),
    "char_tfidf_lr": Pipeline([("vec", char_tfidf()), ("clf", lr())]),
    "word_char_lr": Pipeline([("vec", FeatureUnion([("w", word_tfidf()), ("c", char_tfidf())])),
                              ("clf", lr())]),
    "word_char_lr_balanced": Pipeline([("vec", FeatureUnion([("w", word_tfidf()),
                                                             ("c", char_tfidf())])),
                                       ("clf", lr(balanced=True))]),
}


def scores(y_true, y_pred):
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
            "weighted_f1": round(f1_score(y_true, y_pred, average="weighted"), 4)}


def main():
    OUT.mkdir(exist_ok=True)
    X_tr, y_tr = load("train")
    X_val, y_val = load("validation")
    X_te, y_te = load("test")

    results = {}
    print(f"{'experiment':<24} {'acc':>7} {'macroF1':>8} {'wF1':>7}   (validation)")
    for name, pipe in EXPERIMENTS.items():
        pipe.fit(X_tr, y_tr)
        s = scores(y_val, pipe.predict(X_val))
        results[name] = {"val": s}
        print(f"{name:<24} {s['accuracy']:>7.3f} {s['macro_f1']:>8.3f} {s['weighted_f1']:>7.3f}")

    best = max((n for n in results if n != "majority"),
               key=lambda n: results[n]["val"]["macro_f1"])
    best_pipe = EXPERIMENTS[best]
    test_pred = best_pipe.predict(X_te)
    results[best]["test"] = scores(y_te, test_pred)

    print(f"\nBest on val (macro F1): {best}")
    print(f"TEST: {results[best]['test']}\n")
    print(classification_report(y_te, test_pred, digits=3))

    (OUT / "baseline_results.json").write_text(json.dumps(results, indent=2))
    print(f"Saved -> {OUT / 'baseline_results.json'}")


if __name__ == "__main__":
    main()
"""Stage 3: fine-tune a multilingual transformer for Tanglish sentiment."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

DATA = Path("data")
OUT = Path("outputs")
MODELS = Path("models")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="google/muril-base-cased")
    p.add_argument("--name", default="muril_v1")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--freeze-embeddings", action="store_true",
                   help="freeze the (large) embedding layer to fit in low VRAM")
    p.add_argument("--class-weights", action="store_true",
                   help="weight the loss by inverse class frequency")
    p.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--subset", type=int, default=0,
                   help="sanity check: train AND evaluate on the first N train examples")
    return p.parse_args()


def load_split(split, label2id):
    df = pd.read_csv(DATA / f"{split}.csv")
    df["text"] = df["text"].fillna("")
    df["label"] = df["label_name"].map(label2id)
    return Dataset.from_pandas(df[["text", "label"]], preserve_index=False)


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weight = (self.class_weights.to(outputs.logits.device)
                  if self.class_weights is not None else None)
        loss = torch.nn.functional.cross_entropy(outputs.logits.float(), labels, weight=weight)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro"),
            "weighted_f1": f1_score(labels, preds, average="weighted")}


def main():
    args = parse_args()
    OUT.mkdir(exist_ok=True)

    train_df = pd.read_csv(DATA / "train.csv")
    labels = sorted(train_df["label_name"].unique())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    print(f"Labels: {labels}")

    tok = AutoTokenizer.from_pretrained(args.model)
    def tokenize(batch):
        return tok(batch["text"], truncation=True, max_length=args.max_len)

    ds = {s: load_split(s, label2id).map(tokenize, batched=True)
          for s in ("train", "validation", "test")}

    sanity = args.subset > 0
    if sanity:
        ds["train"] = ds["train"].select(range(args.subset))
        ds["validation"] = ds["train"]  # evaluate on the same examples: can it memorize?
        print(f"SANITY MODE: train + eval on {args.subset} examples")

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels), id2label=id2label, label2id=label2id)

    if args.freeze_embeddings:
        for p in model.base_model.embeddings.parameters():
            p.requires_grad = False
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: {total / 1e6:.0f}M total | {trainable / 1e6:.0f}M trainable")

    class_weights = None
    if args.class_weights:
        counts = train_df["label_name"].value_counts().reindex(labels).values
        w = len(train_df) / (len(labels) * counts)
        class_weights = torch.tensor(w, dtype=torch.float)
        print("Class weights:", {l: round(float(x), 2) for l, x in zip(labels, w)})

    use_cuda = torch.cuda.is_available()
    bf16 = args.precision == "bf16" and use_cuda and torch.cuda.is_bf16_supported()
    fp16 = args.precision == "fp16" and use_cuda
    print(f"Precision: {'bf16' if bf16 else 'fp16' if fp16 else 'fp32'}")

    steps_per_epoch = math.ceil(len(ds["train"]) / args.batch)
    training_args = TrainingArguments(
        output_dir=str(MODELS / args.name),
        eval_strategy="epoch",
        save_strategy="no" if sanity else "epoch",
        save_total_limit=1,
        load_best_model_at_end=not sanity,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch * 2,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_steps=int(0.1 * steps_per_epoch * args.epochs),
        max_grad_norm=1.0,
        bf16=bf16,
        fp16=fp16,
        logging_steps=max(1, min(50, steps_per_epoch)),
        report_to="none",
        seed=42,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
        class_weights=class_weights,
    )
    trainer.train()

    if sanity:
        res = trainer.evaluate(ds["train"])
        print(f"\nSANITY ({args.subset} train examples): "
              f"acc {res['eval_accuracy']:.3f} | macro F1 {res['eval_macro_f1']:.3f} | "
              f"loss {res['eval_loss']:.3f}")
        print("PASS: setup can learn" if res["eval_accuracy"] > 0.95
              else "FAIL: model cannot even memorize -> setup problem")
        return

    val = trainer.evaluate(ds["validation"])
    test_out = trainer.predict(ds["test"])
    test_preds = np.argmax(test_out.predictions, axis=-1)
    y_test = np.array(ds["test"]["label"])

    results = {
        "model": args.model, "freeze_embeddings": args.freeze_embeddings,
        "class_weights": args.class_weights, "precision": args.precision, "lr": args.lr,
        "val": {k.replace("eval_", ""): round(v, 4) for k, v in val.items()
                if k in ("eval_accuracy", "eval_macro_f1", "eval_weighted_f1")},
        "test": {"accuracy": round(accuracy_score(y_test, test_preds), 4),
                 "macro_f1": round(f1_score(y_test, test_preds, average="macro"), 4),
                 "weighted_f1": round(f1_score(y_test, test_preds, average="weighted"), 4)},
    }
    print(f"\n[{args.name}] VAL : {results['val']}")
    print(f"[{args.name}] TEST: {results['test']}\n")
    print(classification_report(y_test, test_preds, target_names=labels, digits=3,
                                zero_division=0))

    (OUT / f"{args.name}_results.json").write_text(json.dumps(results, indent=2))
    trainer.save_model(str(MODELS / args.name / "best"))
    tok.save_pretrained(str(MODELS / args.name / "best"))
    print(f"Saved model -> {MODELS / args.name / 'best'}")


if __name__ == "__main__":
    main()
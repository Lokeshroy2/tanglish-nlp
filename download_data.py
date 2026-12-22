"""Download the Tamil-English code-mixed sentiment dataset and save as CSV."""
import argparse
from pathlib import Path

from datasets import ClassLabel, load_dataset

OUT_DIR = Path("data")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="community-datasets/tamilmixsentiment",
                   help="Hugging Face dataset id (namespace/name)")
    return p.parse_args()


def main():
    args = parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    ds = load_dataset(args.dataset)
    print(ds, "\n")

    text_col = label_col = None
    for split, d in ds.items():
        text_col = next(c for c, f in d.features.items()
                        if getattr(f, "dtype", None) == "string")
        label_col = next(c for c, f in d.features.items() if isinstance(f, ClassLabel))
        names = d.features[label_col].names

        df = d.to_pandas()
        df["label_name"] = df[label_col].map(lambda i: names[i])
        df = df.rename(columns={text_col: "text"})[["text", label_col, "label_name"]]
        df.to_csv(OUT_DIR / f"{split}.csv", index=False)

        print(f"[{split}] {len(df)} rows")
        counts = df["label_name"].value_counts()
        for name, n in counts.items():
            print(f"  {name:<16} {n:>6}  ({n / len(df):.0%})")
        print()

    print("Sample comments (train):")
    sample = ds["train"].to_pandas().sample(8, random_state=42)
    names = ds["train"].features[label_col].names
    for _, row in sample.iterrows():
        print(f"  [{names[row[label_col]]}] {row[text_col][:100]}")

    print(f"\nSaved CSVs -> {OUT_DIR}/")


if __name__ == "__main__":
    main()
"""Stratified train/val/test splits with hashes recorded for reproducibility."""

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def make_splits(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the metadata table into stratified train/val/test sets.

    Stratifies by the `label` column so each split keeps the class
    proportions of the full dataset. Returns three DataFrames:
    (train, val, test). The same seed always produces the same split.
    """
    rest, test = train_test_split(df, test_size=test_size, random_state=seed, 
                                  stratify=df["label"])
    percentage = val_size / (1 - test_size)
    train, val = train_test_split(rest, test_size=percentage, random_state=seed, 
                                  stratify=rest["label"])

    return train, val, test

def save_splits(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    out_dir: str | Path,
    seed: int,
) -> None:
    """Write the three splits as CSV files plus a split_info.json.

    The JSON records the seed, row counts per split, per-class counts
    and the SHA-256 hash of each CSV, which serves as the dataset
    version.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train.to_csv(out_dir / 'train.csv', index=False) #Save table to file CSV
    val.to_csv(out_dir / 'val.csv', index=False)
    test.to_csv(out_dir / 'test.csv', index=False)

    train_hash = hashlib.sha256((out_dir / 'train.csv').read_bytes()).hexdigest()
    val_hash = hashlib.sha256((out_dir / 'val.csv').read_bytes()).hexdigest()
    test_hash = hashlib.sha256((out_dir / 'test.csv').read_bytes()).hexdigest()

    split_info = {
        "seed": seed,
        "sizes": {
            "train": len(train),
            "val": len(val),
            "test": len(test)
        },
        "class_counts": {
            "train": train["label"].value_counts().to_dict(),
            "val": val["label"].value_counts().to_dict(),
            "test": test["label"].value_counts().to_dict()
        },
        "hashes": {
            "train": train_hash,
            "val": val_hash,
            "test": test_hash
        }
    }
    with open(out_dir / "split_info.json", "w") as f:
        json.dump(split_info, f, indent=2)

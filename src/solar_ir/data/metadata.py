"""Metadata for the solar IR dataset.

Loads the metadata into a DataFrame.
Checks that the data is complete and correct.
"""

import json
from pathlib import Path

import pandas as pd


def load_metadata(raw_dir: str | Path) -> pd.DataFrame:
    """Load the metadata JSON and return it as a DataFrame."""
    raw_dir = Path(raw_dir)
    with open(raw_dir / "module_metadata.json") as f:
        meta = json.load(f)
    df = pd.DataFrame.from_dict(meta, orient="index")
    df = df.reset_index()
    df = df.rename(columns={
        "index": "image_id", 
        "image_filepath": "filepath", 
        "anomaly_class": "label"
        })
    df["filepath"] = df["filepath"].map(lambda p: str(raw_dir / p))
    return df

def validate_metadata(df: pd.DataFrame) -> None:
    """Check that the metadata is complete and correct."""
    empty_labels = df["label"].isna().sum() + (df["label"] == "").sum()
    if empty_labels > 0:
        raise ValueError(f"{empty_labels} labels are missing or empty.")

    if df["label"].nunique() != 12:
        raise ValueError(f"Invalid number of unique labels. {sorted(df['label'].unique())}")

    missing = df.loc[~df["filepath"].map(lambda p: Path(p).exists()), "image_id"]
    if len(missing) > 0:
        raise ValueError(f"Missing {len(missing)} files: {missing.tolist()}")
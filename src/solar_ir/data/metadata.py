"""Metadata for the solar IR dataset.
Loads the metadata into a DataFrame.
Checks that the data is complete and correct."""

import json
from pathlib import Path
import pandas as pd

def load_metadata(raw_dir):
    """Load the metadata JSON and return it as a DataFrame."""
    raw_dir = Path(raw_dir)
    with open(raw_dir / "module_metadata.json") as f:
        meta = json.load(f)
    df = pd.DataFrame.from_dict(meta, orient="index")
    df = df.reset_index()
    df = df.rename(columns={"index": "image_id", "image_filepath": "filepath", "anomaly_class": "label"})
    df["filepath"] = df["filepath"].map(lambda p: str(raw_dir / p))
    return df

def validate_metadata(df):
    """Check that the metadata is complete and correct."""
    if df["label"].isna().sum() > 0 or (df["label"] == "").sum() > 0:
        raise ValueError(f"Some labels are missing. {df.shape[0]} samples, {df['label'].nunique()} unique labels.")

    if df["label"].nunique() != 12:
        raise ValueError(f"Invalid number of unique labels. {sorted(df['label'].unique())}")

    missing = df.loc[~df["filepath"].map(lambda p: Path(p).exists()), "image_id"]
    if len(missing) > 0:
        raise ValueError(f"Missing {len(missing)} files: {missing.tolist()}")

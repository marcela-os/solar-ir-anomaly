"""Create stratified train/val/test splits in data/splits/ (run from the repo root)."""

from solar_ir.data.metadata import load_metadata, validate_metadata
from solar_ir.data.split import make_splits, save_splits

SEED = 42

if __name__ == '__main__':
    df = load_metadata("data/raw")
    validate_metadata(df)
    train, val, test = make_splits(df, seed=SEED)
    save_splits(train, val, test, "data/splits", SEED)

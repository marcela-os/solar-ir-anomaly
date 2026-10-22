"""Tests for the stratified train/val/test split."""

import pandas as pd
import pytest

from solar_ir.data.split import make_splits


def make_fake_df():
    """Build a fake metadata table with 200 rows and two balanced classes."""
    d = {
        "image_id": list(range(200)),
        "filepath": [f"fake/{i}.jpg" for i in range(200)],
        "label": ["a"] * 100 + ["b"] * 100
    }
    return pd.DataFrame(data=d)

def test_no_overlap():
    """No image_id appears in more than one split."""
    df = make_fake_df()
    train, val, test = make_splits(df)
    train_ids = set(train["image_id"])
    val_ids = set(val["image_id"])
    test_ids = set(test["image_id"])
    train_and_val = train_ids & val_ids
    train_and_test = train_ids & test_ids
    val_and_test = val_ids & test_ids
    assert train_and_val == set()
    assert train_and_test == set()
    assert val_and_test == set()

def test_each_class_in_each_split():
    """Every class is present in every split."""
    df = make_fake_df()
    train, val, test = make_splits(df)
    train_label = set(train["label"])
    val_label = set(val["label"])
    test_label = set(test["label"])
    assert train_label == {"a", "b"}
    assert val_label == {"a", "b"}
    assert test_label == {"a", "b"}

def test_proportions():
    """Split sizes are close to 70/15/15."""
    df = make_fake_df()
    train, val, test = make_splits(df)
    assert len(train) / 200 == pytest.approx(0.70, abs=0.02)
    assert len(val) / 200 == pytest.approx(0.15, abs=0.02)
    assert len(test) / 200 == pytest.approx(0.15, abs=0.02)

def test_same_seed_same_split():
    """The same seed produces identical splits."""
    df = make_fake_df()
    train, val, test = make_splits(df)
    train_copy, val_copy, test_copy = make_splits(df)
    assert train.equals(train_copy)
    assert val.equals(val_copy)
    assert test.equals(test_copy)

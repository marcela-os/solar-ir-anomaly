"""Tests for the class mapping and the PyTorch Dataset."""

from pathlib import Path

import pandas as pd
import torch

from solar_ir.data.dataset import SolarIRDataset, build_class_mapping
from solar_ir.data.transforms import build_transforms

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def make_fixture_df():
    """Build a metadata table for the three real images in tests/fixtures/."""
    d = {
        "image_id": [16999, 1883, 7386],
        "filepath": [
            str(FIXTURES_DIR / "16999.jpg"),
            str(FIXTURES_DIR / "1883.jpg"),
            str(FIXTURES_DIR / "7386.jpg"),
        ],
        "label": ["No-Anomaly", "Diode", "Cracking"],
    }
    return pd.DataFrame(data=d)

def test_class_mapping_is_alphabetical():
    """Classes are numbered in alphabetical order."""
    labels = pd.Series(["b", "a", "c", "a"])
    assert build_class_mapping(labels) == {"a": 0, "b": 1, "c": 2}

def test_class_mapping_does_not_depend_on_row_order():
    """The same classes in a different row order give the same mapping."""
    labels = pd.Series(["b", "a", "c"])
    shuffled = pd.Series(["c", "b", "a"])
    assert build_class_mapping(labels) == build_class_mapping(shuffled)

def test_dataset_returns_tensor_and_class_index():
    """Each item is an image tensor of shape 3 x 160 x 96 and the index of its class."""
    df = make_fixture_df()
    class_to_idx = build_class_mapping(df["label"])
    dataset = SolarIRDataset(df, class_to_idx, build_transforms([160, 96], train=False))
    assert len(dataset) == 3
    for i in range(len(dataset)):
        tensor, number = dataset[i]
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 160, 96)
        assert number == class_to_idx[df.iloc[i]["label"]]

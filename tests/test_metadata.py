"""Tests for metadata validation."""

import string

import pandas as pd
import pytest

from solar_ir.data.metadata import validate_metadata


def test_raises_on_empty_label():
    """Raises ValueError when a label is empty."""
    d = {"image_id": ["1"], "filepath": ["data/raw/images/1.jpg"], "label": [""]}
    df = pd.DataFrame(data=d)
    with pytest.raises(ValueError):
        validate_metadata(df)

def test_raises_on_missing_file():
    """Raises ValueError when a file is missing."""
    d = {
        "image_id": list(range(12)),
        "filepath": [f"fake/{i}.jpg" for i in range(12)],
        "label": list(string.ascii_lowercase[:12])
    }
    df = pd.DataFrame(data=d)
    with pytest.raises(ValueError):
        validate_metadata(df)

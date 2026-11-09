"""Training configuration: YAML loading, seeding and device selection."""

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

REQUIRED_KEYS = [
    "model_name",
    "img_size",
    "batch_size",
    "lr",
    "epochs",
    "patience",
    "seed",
    "use_class_weights",
    "splits_dir",
    "out_dir"
]


def load_config(path: str | Path) -> dict[str, Any]:
    """Load the YAML config and check that all required keys are present."""
    with open(path) as f:
        config = yaml.safe_load(f)
        for key in REQUIRED_KEYS:
            if key not in config:
                raise ValueError(f"Missing required key {key}")
        return config

def set_seed(seed: int) -> None:
    """Set the seed for random, numpy and torch to make runs repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def get_device() -> torch.device:
    """Return the best available device: mps, cuda or cpu."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")



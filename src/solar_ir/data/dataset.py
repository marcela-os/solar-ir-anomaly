"""Class-to-index mapping, PyTorch Dataset and class weights for the solar IR images."""
import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def build_class_mapping(labels: pd.Series) -> dict[str, int]:
    """Map each class name to an integer index in alphabetical order."""
    unique_labels = labels.unique()
    sorted_labels = sorted(unique_labels)
    class_to_idx = {}
    for number, label in enumerate(sorted_labels):
        class_to_idx[label] = number
    return class_to_idx

def save_class_mapping(class_to_idx: dict[str, int], path: str | Path) -> None:
    """Save the class-to-index mapping as a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(class_to_idx, f, indent=2)

class SolarIRDataset(Dataset):
    """Dataset returning (image tensor, class index) pairs from a metadata DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        class_to_idx: dict[str, int],
        transform: transforms.Compose,
    ) -> None:
        """Store the DataFrame, the class mapping and the transform pipeline."""
        super().__init__()
        self.df = df
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.df)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        """Load the i-th image, apply the transforms and return it with its class index."""
        row = self.df.iloc[i]
        img = Image.open(row["filepath"])
        tensor = self.transform(img)
        number = self.class_to_idx[row["label"]]
        return tensor, number


def compute_class_weights(train_df: pd.DataFrame, class_to_idx: dict[str, int]) -> torch.Tensor:
    """Compute the class weights given a DataFrame of training data."""
    counts = train_df["label"].value_counts()
    ordered_counts = []
    for label in class_to_idx:
        ordered_counts.append(counts[label])
    counts_tensor = torch.tensor(ordered_counts, dtype=torch.float32)
    weights = 1 / counts_tensor
    weights = weights / weights.mean()
    return weights

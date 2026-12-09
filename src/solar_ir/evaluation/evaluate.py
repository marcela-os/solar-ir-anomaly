"""Evaluate a trained model."""
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from solar_ir.data.dataset import SolarIRDataset


def predict_split(
    model: nn.Module,
    split_df: pd.DataFrame,
    class_to_idx: dict[str, int],
    transform: transforms.Compose,
    device: torch.device,
    batch_size: int,
) -> pd.DataFrame:
    """Run the model on every image of a split and return a table of its top-3 predictions."""
    idx_to_class = {}
    for name, number in class_to_idx.items():
        idx_to_class[number] = name
    dataset = SolarIRDataset(split_df, class_to_idx, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds = []
    probs_top1 = []
    top3 = []
    model.eval()
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            top_probs, top_idx = torch.topk(probs, 3, dim=1)
            probs_list = top_probs.cpu().tolist()
            idx_list = top_idx.cpu().tolist()
            for row_probs, row_idx in zip(probs_list, idx_list, strict=True):
                names = []
                for number in row_idx:
                    names.append(idx_to_class[number])
                preds.append(names[0])
                probs_top1.append(row_probs[0])
                top3.append("|".join(names))

    return pd.DataFrame(
        {
            "image_id": split_df["image_id"].tolist(),
            "true": split_df["label"].tolist(),
            "pred": preds,
            "prob_top1": probs_top1,
            "top3": top3,
        }
    )

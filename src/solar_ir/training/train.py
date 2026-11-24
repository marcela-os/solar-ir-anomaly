"""Full training run: data, model, epoch loop, MLflow logging and early stopping."""

import json
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from solar_ir.config import get_device, set_seed
from solar_ir.data.dataset import (
    SolarIRDataset,
    build_class_mapping,
    compute_class_weights,
    save_class_mapping,
)
from solar_ir.data.transforms import build_transforms
from solar_ir.models.factory import build_model
from solar_ir.training.loops import train_one_epoch, validate


def run_training(config: dict[str, Any]) -> None:
    """Prepare data and model, then train the model in a loop over epochs."""
    set_seed(config["seed"])
    device = get_device()
    splits_dir = Path(config["splits_dir"])
    out_dir = Path(config["out_dir"])
    train_df = pd.read_csv(splits_dir / 'train.csv')
    val_df = pd.read_csv(splits_dir / 'val.csv')

    class_to_idx = build_class_mapping(train_df["label"])
    save_class_mapping(class_to_idx, out_dir / "class_to_idx.json")

    train_transform = build_transforms(config["img_size"], train=True)
    val_transform = build_transforms(config["img_size"], train=False)

    train_dataset = SolarIRDataset(train_df, class_to_idx, train_transform)
    val_dataset = SolarIRDataset(val_df, class_to_idx, val_transform)
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)

    model = build_model(config["model_name"], len(class_to_idx))
    model = model.to(device)

    if config["use_class_weights"]:
        class_weights = compute_class_weights(train_df, class_to_idx)
        class_weights = class_weights.to(device)
        loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    else:
        loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])

    with mlflow.start_run():
        mlflow.log_params(config)
        with open(splits_dir / "split_info.json") as f:
            split_info = json.load(f)
        mlflow.log_params(split_info["hashes"])

        model_path = out_dir / "best_model.pt"
        best_f1 = 0.0
        epochs_without_improvement = 0

        for epoch in range(config["epochs"]):
            train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
            val_loss, val_f1, _ = validate(model, val_loader, loss_fn, device)
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("train_acc", train_acc, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("val_f1", val_f1, step=epoch)

            if val_f1 > best_f1:
                best_f1 = val_f1
                epochs_without_improvement = 0
                torch.save(model.state_dict(), model_path)
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= config["patience"]:
                break

        mlflow.log_artifact(str(model_path))


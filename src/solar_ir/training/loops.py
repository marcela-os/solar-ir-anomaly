"""Training and validation loops for one pass over a DataLoader."""
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Train the model for one epoch and return the mean loss and accuracy."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()
        batch_loss = loss.item()
        batch_size = labels.size(0)
        total_loss += batch_loss * batch_size
        preds = outputs.argmax(dim=1)
        matches = preds == labels
        batch_correct = matches.sum().item()
        correct += batch_correct
        total += batch_size

    return total_loss / total, correct / total

def validate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[int]]:
    """Evaluate the model without training and return the mean loss, macro-F1 and predictions."""
    model.eval()
    total_loss = 0.0
    total = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            batch_loss = loss.item()
            batch_size = labels.size(0)
            total_loss += batch_loss * batch_size
            total += batch_size
            preds = outputs.argmax(dim=1)
            preds = preds.cpu().tolist()
            labels = labels.cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return total_loss / total, macro_f1, all_preds

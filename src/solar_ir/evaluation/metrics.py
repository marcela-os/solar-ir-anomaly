"""Classification metrics, anomaly view and confusion matrix plotting."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report


def compute_metrics(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
) -> dict[str, Any]:
    """Return accuracy, macro-F1 and precision, recall and F1 for each class."""
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    macro_f1 = report["macro avg"]["f1-score"]
    per_class = {}
    for label in labels:
        per_class[label] = report[label]

    return {"accuracy": accuracy, "macro_f1": macro_f1, "per_class": per_class}

def anomaly_view(
    y_true: list[str],
    y_pred: list[str],
    normal_label: str = "No-Anomaly",
) -> dict[str, Any]:
    """Count anomalies, missed anomalies and false alarms, and return the anomaly recall."""
    missed = 0
    false_alarms = 0
    anomalies = 0
    for true, pred in zip(y_true, y_pred, strict=True):
        if true != normal_label:
            anomalies += 1
            if pred == normal_label:
                missed += 1
        else:
            if pred != normal_label:
                false_alarms += 1

    detected = anomalies - missed
    anomaly_recall = detected / anomalies
    return {
        "anomalies": anomalies,
        "missed": missed,
        "false_alarms": false_alarms,
        "anomaly_recall": anomaly_recall,
    }

def most_confused_pairs(
    cm: np.ndarray,
    labels: list[str],
    k: int = 5,
) -> list[tuple[str, str, int]]:
    """Return top k most confused pairs."""
    pairs = []
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j and cm[i][j] > 0:
                pairs.append((labels[i], labels[j], int(cm[i][j])))

    new_pairs = sorted(pairs, key=lambda pair: pair[2], reverse=True)
    return new_pairs[:k]

def plot_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    path: str | Path,
    normalize: bool = True,
) -> None:
    """Draw the confusion matrix, optionally row-normalized, and save it as a PNG to path."""
    row_sums = cm.sum(axis=1, keepdims=True)
    values = cm / row_sums if normalize else cm
    fig, ax = plt.subplots(figsize=(10, 8))
    display = ConfusionMatrixDisplay(confusion_matrix=values, display_labels=labels)
    display.plot(ax=ax, cmap="Blues", xticks_rotation=90, values_format=".2f" if normalize else "d")
    ax.set_title("Confusion Matrix")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

"""
training/evaluate.py
--------------------
Evaluation of the global model on the held-out CIFAR-10 test set.

Research note:
    Evaluation always runs on the full test set (10 000 samples) with the
    model in eval() mode (disables Dropout and fixes BatchNorm running
    stats).  torch.no_grad() prevents gradient computation during
    inference, reducing memory and compute overhead.

    Top-1 accuracy is the standard metric for CIFAR-10 in the federated
    learning literature; we also record average cross-entropy loss because
    it is needed to detect overfitting and will later be used in the
    unlearning proof quality metrics.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

if TYPE_CHECKING:
    import torchvision


def evaluate(
    model: nn.Module,
    test_dataset: torchvision.datasets.CIFAR10,
    config: dict,
) -> Tuple[float, float]:
    """
    Evaluate *model* on *test_dataset* and return accuracy and loss.

    Args:
        model:        The global model to evaluate.  Its weights are not
                      modified.
        test_dataset: Full CIFAR-10 test split with transforms applied.
        config:       Config dict.  Uses key: batch_size (int).

    Returns:
        A 2-tuple (accuracy, avg_loss):
            accuracy  — Top-1 accuracy in [0, 1] (multiply by 100 for %).
            avg_loss  — Average cross-entropy loss per sample.
    """
    model.eval()
    loader = DataLoader(
        test_dataset,
        batch_size=int(config["batch_size"]),
        shuffle=False,
    )

    criterion = nn.CrossEntropyLoss(reduction="sum")  # sum for accurate average

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

    accuracy = total_correct / total_samples
    avg_loss = total_loss / total_samples
    return accuracy, avg_loss

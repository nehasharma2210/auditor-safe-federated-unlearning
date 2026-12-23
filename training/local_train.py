"""
training/local_train.py
-----------------------
Local training loop executed by each federated client for one round.

Research note:
    Each client receives a COPY of the global model weights, trains on its
    local subset for `local_epochs` epochs, and returns the updated weights.
    The original global model is never mutated — this matches the FedAvg
    algorithm (McMahan et al., 2017) and is essential for the unlearning
    certification step: we need the pre-update global weights intact.

SGD with momentum is the standard optimiser in federated learning baselines.
Adam would converge faster but introduces per-parameter state that complicates
aggregation analysis; SGD keeps the weight update arithmetic clean.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

if TYPE_CHECKING:
    import torchvision


def local_train(
    model: nn.Module,
    dataset_indices: List[int],
    train_dataset: torchvision.datasets.CIFAR10,
    config: dict,
) -> Tuple[Dict[str, torch.Tensor], int, float]:
    """
    Train a local copy of *model* on the client's data subset.

    Args:
        model:           The current global model (read-only — a deep copy
                         is made internally before any weight updates).
        dataset_indices: List of training-set indices belonging to this client
                         (loaded from the client_N.json partition file).
        train_dataset:   The full CIFAR-10 training dataset with transforms
                         already applied.
        config:          Configuration dict from config.yaml.  Expected keys:
                         local_epochs (int), batch_size (int),
                         learning_rate (float), momentum (float).

    Returns:
        A 3-tuple:
            state_dict  — OrderedDict of updated weight tensors (CPU).
            num_samples — Number of samples trained on (used for FedAvg
                          weighted averaging).
            train_loss  — Average cross-entropy loss over the final epoch.
    """
    # Deep-copy so the global model is never mutated
    local_model = copy.deepcopy(model)
    local_model.train()

    # Build a Subset DataLoader for this client's indices only
    subset = Subset(train_dataset, dataset_indices)
    bs = int(config["batch_size"])
    drop_last = len(subset) > bs and (len(subset) % bs == 1)
    loader = DataLoader(
        subset,
        batch_size=bs,
        shuffle=True,
        drop_last=drop_last,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        local_model.parameters(),
        lr=float(config["learning_rate"]),
        momentum=float(config["momentum"]),
        weight_decay=float(config.get("weight_decay", 0.0)),
    )

    total_loss = 0.0
    total_batches = 0

    for _epoch in range(int(config["local_epochs"])):
        epoch_loss = 0.0
        epoch_batches = 0
        for images, labels in loader:
            if images.size(0) == 1:
                for m in local_model.modules():
                    if isinstance(m, nn.modules.batchnorm._BatchNorm):
                        m.eval()
            else:
                for m in local_model.modules():
                    if isinstance(m, nn.modules.batchnorm._BatchNorm):
                        m.train()
            optimizer.zero_grad()
            outputs = local_model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            epoch_batches += 1
        # Track only the last epoch loss (standard practice)
        total_loss = epoch_loss
        total_batches = epoch_batches

    avg_loss = total_loss / total_batches if total_batches > 0 else 0.0

    # Return CPU state dict so the aggregator is device-agnostic
    state_dict = {k: v.cpu() for k, v in local_model.state_dict().items()}
    return state_dict, len(dataset_indices), avg_loss

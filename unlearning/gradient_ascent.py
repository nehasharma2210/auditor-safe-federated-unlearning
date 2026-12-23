"""Second approximate federated unlearning baseline: bounded gradient ascent + recovery.

Performs gradient ascent on the deleted client's local loss starting from the
trained global model (scrubbing memorized target features), followed by brief
FedAvg recovery rounds over the remaining clients to restore retained utility.
"""

from __future__ import annotations

import copy
import time
from typing import Dict, List, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from data.partition import ClientPartition
from models.cnn import get_model
from training.evaluate import evaluate
from training.fedavg import fedavg_aggregate
from training.local_train import local_train
from utils.seed import set_seed


def gradient_ascent_unlearn(
    original_model: nn.Module,
    forget_partitions: Sequence[ClientPartition],
    remaining_partitions: Sequence[ClientPartition],
    train_dataset,
    test_dataset,
    config: dict,
    *,
    ascent_epochs: int = 2,
    ascent_lr: float = 0.005,
    grad_clip_norm: float = 1.0,
    recovery_rounds: int = 2,
    arch: str = "cnn",
) -> Dict:
    """
    Approximate federated unlearning via bounded gradient ascent on forget
    clients followed by FedAvg recovery fine-tuning on remaining clients.
    """
    start = time.perf_counter()
    set_seed(int(config.get("seed", 42)))
    num_classes = int(config.get("num_classes", 10))
    input_dim = int(config.get("input_dim", 30))
    batch_size = int(config.get("batch_size", 64))

    model = get_model(num_classes=num_classes, arch=arch, input_dim=input_dim)
    model.load_state_dict(copy.deepcopy(original_model.state_dict()))

    forget_indices = [idx for p in forget_partitions for idx in p.indices]
    if not forget_indices:
        raise ValueError("forget_partitions must contain at least one sample")
    if not remaining_partitions:
        raise ValueError("remaining_partitions must not be empty")

    # Step 1: Bounded gradient ascent on deleted client(s)
    model.train()
    loader = DataLoader(Subset(train_dataset, forget_indices), batch_size=batch_size, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=ascent_lr, momentum=0.0)

    for _ in range(ascent_epochs):
        for images, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            # Maximize loss (gradient ascent)
            (-loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()

    # Step 2: Recovery FedAvg rounds on remaining clients
    recovery_cfg = dict(config)
    recovery_cfg["local_epochs"] = int(config.get("calibration_epochs", 1))
    for _ in range(recovery_rounds):
        updates = []
        for part in remaining_partitions:
            local_sd, n_samples, _ = local_train(model, part.indices, train_dataset, recovery_cfg)
            updates.append((local_sd, n_samples))
        model.load_state_dict(fedavg_aggregate(model, updates))

    accuracy, test_loss = evaluate(model, test_dataset, config)
    elapsed = time.perf_counter() - start
    return {
        "method": "gradient_ascent_recovery",
        "deleted_clients": [p.client_id for p in forget_partitions],
        "ascent_epochs": ascent_epochs,
        "ascent_lr": ascent_lr,
        "grad_clip_norm": grad_clip_norm,
        "recovery_rounds": recovery_rounds,
        "unlearned_global_accuracy": accuracy,
        "unlearned_global_loss": test_loss,
        "runtime_seconds": elapsed,
        "model": model,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
    }

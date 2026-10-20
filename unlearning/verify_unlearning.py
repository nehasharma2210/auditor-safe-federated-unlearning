"""
unlearning/verify_unlearning.py
--------------------------------
Quantitative comparison between the original and unlearned models.

Research note:
    For exact unlearning (retrain-from-scratch), the comparison is not a
    proof — it is a sanity check.  We expect:

    1. Similar global test accuracy (the unlearned model may be slightly
       lower since it trained on fewer clients).
    2. Similar forget-set accuracy on BOTH models.  If the original model
       had genuinely memorised the forget client's data, we would expect
       it to have HIGHER forget-set accuracy than the retrained model.
       Under IID conditions with 5000 samples per client, memorisation
       is mild — the difference will be small.
    3. Non-zero weight divergence — the two models differ in weight space
       because they were initialised differently and trained on different
       data.
    4. Prediction agreement < 100% on the forget set — the two models
       make at least some different predictions on the forgotten data.

    In later steps (Step 5+), approximate unlearning methods will be
    validated against this exact-unlearning reference using stronger
    metrics (membership inference, weight similarity bounds).
"""

import json
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from data.partition import ClientPartition
from models.cnn import get_model


def compare_models(
    original_model_path: Path,
    unlearned_model_path: Path,
    test_dataset,
    forget_client_partition: ClientPartition,
    train_dataset,
    config: dict,
) -> Dict:
    """
    Compare original and unlearned models across multiple metrics.

    Args:
        original_model_path:      Path to global_model_final.pt.
        unlearned_model_path:     Path to unlearned_model_client_X.pt.
        test_dataset:             CIFAR-10 test split with transforms.
        forget_client_partition:  ClientPartition of the deleted client.
        train_dataset:            CIFAR-10 train split with transforms
                                  (used to build the forget-set loader).
        config:                   Config dict (uses batch_size).

    Returns:
        Dict with keys:
            original_global_accuracy, original_global_loss,
            unlearned_global_accuracy, unlearned_global_loss,
            original_forget_accuracy, unlearned_forget_accuracy,
            weight_divergence_mean_l2,
            prediction_agreement_forget_set,
            forget_client_id, forget_client_num_samples.
    """
    num_classes = int(config.get("num_classes", 10))
    batch_size  = int(config["batch_size"])

    # Load both models
    original_model  = get_model(num_classes=num_classes)
    unlearned_model = get_model(num_classes=num_classes)

    original_model.load_state_dict(
        torch.load(original_model_path, map_location="cpu", weights_only=True)
    )
    unlearned_model.load_state_dict(
        torch.load(unlearned_model_path, map_location="cpu", weights_only=True)
    )

    original_model.eval()
    unlearned_model.eval()

    criterion = nn.CrossEntropyLoss(reduction="sum")

    # --- Helper: evaluate on any DataLoader ---
    def _eval_loader(model, loader):
        total_loss, total_correct, total_samples = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in loader:
                out   = model(images)
                loss  = criterion(out, labels)
                preds = out.argmax(dim=1)
                total_loss    += loss.item()
                total_correct += (preds == labels).sum().item()
                total_samples += labels.size(0)
        acc  = total_correct / total_samples
        loss = total_loss    / total_samples
        return acc, loss

    # 1. Global test accuracy
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    orig_global_acc,  orig_global_loss  = _eval_loader(original_model,  test_loader)
    unl_global_acc,   unl_global_loss   = _eval_loader(unlearned_model, test_loader)

    # 2. Forget-set accuracy (only the forget client's training samples)
    forget_subset = Subset(train_dataset, forget_client_partition.indices)
    forget_loader = DataLoader(forget_subset, batch_size=batch_size, shuffle=False)
    orig_forget_acc,  _ = _eval_loader(original_model,  forget_loader)
    unl_forget_acc,   _ = _eval_loader(unlearned_model, forget_loader)

    # 3. Mean L2 weight divergence
    orig_sd = original_model.state_dict()
    unl_sd  = unlearned_model.state_dict()
    l2_distances = []
    for key in orig_sd:
        if orig_sd[key].dtype.is_floating_point:
            diff = (orig_sd[key].float() - unl_sd[key].float())
            l2_distances.append(diff.norm(p=2).item())
    mean_l2 = sum(l2_distances) / len(l2_distances) if l2_distances else 0.0

    # 4. Prediction agreement on forget set
    agree, total = 0, 0
    with torch.no_grad():
        for images, _ in forget_loader:
            orig_preds = original_model(images).argmax(dim=1)
            unl_preds  = unlearned_model(images).argmax(dim=1)
            agree += (orig_preds == unl_preds).sum().item()
            total += images.size(0)
    agreement_rate = agree / total if total > 0 else 0.0

    return {
        "forget_client_id":               forget_client_partition.client_id,
        "forget_client_num_samples":       forget_client_partition.num_samples,
        "original_global_accuracy":        orig_global_acc,
        "original_global_loss":            orig_global_loss,
        "unlearned_global_accuracy":       unl_global_acc,
        "unlearned_global_loss":           unl_global_loss,
        "original_forget_accuracy":        orig_forget_acc,
        "unlearned_forget_accuracy":       unl_forget_acc,
        "weight_divergence_mean_l2":       mean_l2,
        "prediction_agreement_forget_set": agreement_rate,
    }


def save_comparison_report(report: Dict, path: Path) -> None:
    """Save the comparison report dict as a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(report, f, indent=2)

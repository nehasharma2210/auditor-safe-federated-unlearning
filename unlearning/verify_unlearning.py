"""
unlearning/verify_unlearning.py
--------------------------------
Quantitative comparison between the original and unlearned models.

Metrics computed
----------------
Utility preservation (these do NOT prove forgetting):
  - Global test accuracy and loss on the held-out CIFAR-10 test set.
  - F1-score (macro-averaged over 10 classes) on the test set.
  - Prediction agreement on the forget set (fraction of identical predictions).

Forgetting-related measurements (these are EVIDENCE of forgetting, not proof):
  - Forget-set accuracy: how accurately each model classifies the
    forget client's training samples. Lower is better for the unlearned model
    only if the original model had significantly memorised those samples.
    Under IID with 5000 samples/client, memorisation is mild; the gap will
    be small and should not be over-interpreted.
  - Forget-set F1 (macro) on the forget client's training samples.
  - Forgetting score: delta between original and unlearned forget-set
    accuracy. Positive means the unlearned model is less accurate on the
    forget set — consistent with forgetting. Zero or negative means the
    unlearned model retained or improved on those samples.

Model-distance metric:
  - Mean L2 weight divergence: mean per-layer L2 norm of the weight
    difference between the two models. This measures how much the models
    differ in parameter space — it is NOT a privacy guarantee. A large L2
    distance from the retrain reference indicates incomplete unlearning;
    a small distance is consistent with successful unlearning but does not
    prove it.

Limitations (documented):
  - Accuracy / weight similarity do NOT prove unlearning.
  - Forgetting score near zero is expected under IID conditions — it does
    not contradict unlearning.
  - Proper unlearning certification requires membership-inference audits
    (implemented in attacks/).

Research note on verification thresholds:
    We do not hard-code pass/fail thresholds here. Threshold selection is
    a research question addressed in the certificate generation stage. The
    numbers produced by this module feed into the certificate and attack
    evaluation pipelines.
"""

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from data.partition import ClientPartition
from models.cnn import get_model


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _eval_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    num_classes: int,
) -> Tuple[float, float, float, List[int], List[int]]:
    """
    Evaluate *model* on *loader*.

    Returns:
        accuracy (float in [0,1]),
        avg_loss (float),
        macro_f1 (float in [0,1]),
        all_preds (List[int]),
        all_labels (List[int]).
    """
    total_loss, total_correct, total_samples = 0.0, 0, 0
    all_preds: List[int] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for images, labels in loader:
            out   = model(images)
            loss  = criterion(out, labels)
            preds = out.argmax(dim=1)
            total_loss    += loss.item()
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    acc  = total_correct / total_samples if total_samples > 0 else 0.0
    loss = total_loss    / total_samples if total_samples > 0 else 0.0
    f1   = _macro_f1(all_labels, all_preds, num_classes)
    return acc, loss, f1, all_preds, all_labels


def _macro_f1(labels: List[int], preds: List[int], num_classes: int) -> float:
    """
    Compute macro-averaged F1 without sklearn dependency so this module
    stays importable in any environment where sklearn is unavailable.

    Each class contributes equally to the macro average, regardless of
    support. Classes with zero support are excluded from the average
    (standard sklearn behaviour with zero_division=0).
    """
    per_class_f1: List[float] = []
    for c in range(num_classes):
        tp = sum(1 for p, l in zip(preds, labels) if p == c and l == c)
        fp = sum(1 for p, l in zip(preds, labels) if p == c and l != c)
        fn = sum(1 for p, l in zip(preds, labels) if p != c and l == c)
        support = tp + fn
        if support == 0:
            continue  # skip classes with no ground-truth samples
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if precision + recall > 0:
            per_class_f1.append(2 * precision * recall / (precision + recall))
        else:
            per_class_f1.append(0.0)
    return sum(per_class_f1) / len(per_class_f1) if per_class_f1 else 0.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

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
        unlearned_model_path:     Path to unlearned_model_client_X.pt or
                                  federaser_unlearned_client_X.pt.
        test_dataset:             CIFAR-10 test split with transforms.
        forget_client_partition:  ClientPartition of the deleted client.
        train_dataset:            CIFAR-10 train split with transforms
                                  (used to build the forget-set loader).
        config:                   Config dict (uses batch_size, num_classes).

    Returns:
        Dict with keys listed below. All accuracies and F1 scores are in
        [0, 1]. Interpretation notes are embedded in the docstring above.

        Utility:
            original_global_accuracy, original_global_loss, original_global_f1
            unlearned_global_accuracy, unlearned_global_loss, unlearned_global_f1

        Forgetting evidence:
            original_forget_accuracy, original_forget_f1
            unlearned_forget_accuracy, unlearned_forget_f1
            forgetting_score   (original_forget_acc - unlearned_forget_acc)

        Distance:
            weight_divergence_mean_l2

        Agreement:
            prediction_agreement_forget_set

        Metadata:
            forget_client_id, forget_client_num_samples
    """
    num_classes = int(config.get("num_classes", 10))
    batch_size  = int(config["batch_size"])

    # Load both models
    original_model  = get_model(num_classes=num_classes)
    unlearned_model = get_model(num_classes=num_classes)

    original_model.load_state_dict(
        torch.load(original_model_path,  map_location="cpu", weights_only=True)
    )
    unlearned_model.load_state_dict(
        torch.load(unlearned_model_path, map_location="cpu", weights_only=True)
    )

    original_model.eval()
    unlearned_model.eval()

    criterion = nn.CrossEntropyLoss(reduction="sum")

    # --- 1. Global test set metrics ---
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    orig_global_acc, orig_global_loss, orig_global_f1, _, _ = _eval_loader(
        original_model, test_loader, criterion, num_classes
    )
    unl_global_acc, unl_global_loss, unl_global_f1, _, _ = _eval_loader(
        unlearned_model, test_loader, criterion, num_classes
    )

    # --- 2. Forget-set metrics ---
    forget_subset = Subset(train_dataset, forget_client_partition.indices)
    forget_loader = DataLoader(forget_subset, batch_size=batch_size, shuffle=False)

    orig_forget_acc, _, orig_forget_f1, orig_preds_f, _ = _eval_loader(
        original_model, forget_loader, criterion, num_classes
    )
    unl_forget_acc, _, unl_forget_f1, unl_preds_f, _ = _eval_loader(
        unlearned_model, forget_loader, criterion, num_classes
    )

    # Forgetting score: positive means unlearned model is less accurate on
    # the forget set, which is consistent with (but does not prove) forgetting.
    forgetting_score = orig_forget_acc - unl_forget_acc

    # --- 3. Mean L2 weight divergence ---
    orig_sd = original_model.state_dict()
    unl_sd  = unlearned_model.state_dict()
    l2_distances: List[float] = []
    for key in orig_sd:
        if orig_sd[key].dtype.is_floating_point:
            diff = orig_sd[key].float() - unl_sd[key].float()
            l2_distances.append(diff.norm(p=2).item())
    mean_l2 = sum(l2_distances) / len(l2_distances) if l2_distances else 0.0

    # --- 4. Prediction agreement on forget set ---
    agree = sum(
        1 for p_o, p_u in zip(orig_preds_f, unl_preds_f) if p_o == p_u
    )
    total = len(orig_preds_f)
    agreement_rate = agree / total if total > 0 else 0.0

    return {
        # Metadata
        "forget_client_id":                forget_client_partition.client_id,
        "forget_client_num_samples":        forget_client_partition.num_samples,
        # Global utility
        "original_global_accuracy":         orig_global_acc,
        "original_global_loss":             orig_global_loss,
        "original_global_f1":               orig_global_f1,
        "unlearned_global_accuracy":        unl_global_acc,
        "unlearned_global_loss":            unl_global_loss,
        "unlearned_global_f1":              unl_global_f1,
        # Forget-set (forgetting evidence)
        "original_forget_accuracy":         orig_forget_acc,
        "original_forget_f1":               orig_forget_f1,
        "unlearned_forget_accuracy":        unl_forget_acc,
        "unlearned_forget_f1":              unl_forget_f1,
        "forgetting_score":                 forgetting_score,
        # Distance
        "weight_divergence_mean_l2":        mean_l2,
        # Agreement
        "prediction_agreement_forget_set":  agreement_rate,
    }


def save_comparison_report(report: Dict, path: Path) -> None:
    """Save the comparison report dict as a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(report, f, indent=2)


def append_verification_csv(report: Dict, csv_path: Path) -> None:
    """
    Append a single verification report row to a CSV file.

    Creates the CSV with a header row if it does not yet exist.
    Appending (rather than overwriting) allows multiple unlearning events
    to accumulate results in one file for downstream analysis.

    Columns written match the keys returned by compare_models(), plus an
    optional 'method' field if present in the report.
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "forget_client_id",
        "forget_client_num_samples",
        "method",
        "original_global_accuracy",
        "original_global_loss",
        "original_global_f1",
        "unlearned_global_accuracy",
        "unlearned_global_loss",
        "unlearned_global_f1",
        "original_forget_accuracy",
        "original_forget_f1",
        "unlearned_forget_accuracy",
        "unlearned_forget_f1",
        "forgetting_score",
        "weight_divergence_mean_l2",
        "prediction_agreement_forget_set",
    ]

    write_header = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        row = {k: report.get(k, "") for k in fieldnames}
        if "method" not in report:
            row["method"] = "unknown"
        writer.writerow(row)


def compute_combined_forgetting_verdict(
    *,
    unlearned_test_acc: float,
    retrain_test_acc: float,
    relative_state_distance: float,
    mia_auc_unlearned: float,
    mia_auc_retrain: float,
    canary_asr_unlearned: float,
    canary_asr_retrain: float,
    ks_pvalue: float | None = None,
    mean_js_divergence: float | None = None,
    max_utility_gap: float = 0.05,
    max_relative_distance: float = 1.25,
    max_mia_auc_gap: float = 0.10,
    max_canary_asr_gap: float = 0.10,
    min_ks_pvalue: float = 0.01,
    max_js_divergence: float = 0.20,
) -> Dict:
    """
    Aggregate empirical + statistical forgetting signals against a never-seen
    retrained reference into a structured multi-signal consistency verdict.

    Note: passing all empirical and distributional checks establishes behavioral
    and output-distribution consistency with exact retraining within tolerances,
    not an unconditional cryptographic proof of training-history erasure.
    """
    utility_gap = abs(float(unlearned_test_acc) - float(retrain_test_acc))
    mia_gap = abs(float(mia_auc_unlearned) - float(mia_auc_retrain))
    canary_gap = abs(float(canary_asr_unlearned) - float(canary_asr_retrain))
    checks: Dict[str, bool] = {
        "utility_retention": utility_gap <= max_utility_gap,
        "parameter_proximity": float(relative_state_distance) <= max_relative_distance,
        "mia_alignment": mia_gap <= max_mia_auc_gap,
        "canary_removal": canary_gap <= max_canary_asr_gap,
    }
    measured: Dict[str, float] = {
        "utility_gap": utility_gap,
        "relative_state_distance": float(relative_state_distance),
        "mia_auc_gap": mia_gap,
        "canary_asr_gap": canary_gap,
    }
    thresholds: Dict[str, float] = {
        "max_utility_gap": max_utility_gap,
        "max_relative_distance": max_relative_distance,
        "max_mia_auc_gap": max_mia_auc_gap,
        "max_canary_asr_gap": max_canary_asr_gap,
    }
    if ks_pvalue is not None:
        checks["loss_ks_indistinguishability"] = float(ks_pvalue) >= min_ks_pvalue
        measured["ks_pvalue"] = float(ks_pvalue)
        thresholds["min_ks_pvalue"] = min_ks_pvalue
    if mean_js_divergence is not None:
        checks["output_js_closeness"] = float(mean_js_divergence) <= max_js_divergence
        measured["mean_js_divergence"] = float(mean_js_divergence)
        thresholds["max_js_divergence"] = max_js_divergence

    failure_modes = [name for name, passed in checks.items() if not passed]
    return {
        "verdict": "CONSISTENT_WITH_RETRAINING" if all(checks.values()) else "DIVERGENT",
        "failure_modes": failure_modes,
        "checks": checks,
        "measured": measured,
        "thresholds": thresholds,
    }

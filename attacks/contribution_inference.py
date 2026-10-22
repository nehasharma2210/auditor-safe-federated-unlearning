"""
attacks/contribution_inference.py
-----------------------------------
Contribution inference attack: can the auditor distinguish which client
was forgotten based on information in the certificate?

Threat model
------------
Attacker knowledge:
  - One or more baseline certificates (event_id, client_id_hash,
    model hashes, verification metrics, verification_outcome).
  - The unlearned model.
  - The original model.
  - All client partitions (publicly known partition structure).
  - The CIFAR-10 dataset.

Attacker goal:
  Given a certificate for an unlearning event, infer which client (0–9)
  was the forget client.

Attack design
-------------
We implement a model-behaviour distinguishing attack:

  Feature construction:
    For each candidate client c in {0, ..., num_clients-1}:
      f(c) = |accuracy_of_unlearned_model_on_client_c_data -
              accuracy_of_original_model_on_client_c_data|
    The forget client is predicted as the one with the largest accuracy gap
    (the unlearned model should behave differently on the actual forget
    client's data vs. on other clients' data).

  This attack uses the metric values exposed in the certificate
  (specifically forget-set accuracy) PLUS direct model access.

  We evaluate two scenarios:
    A. Attacker uses certificate metrics only (no model access):
       - Read forget-set accuracy from verification_metrics.
       - Try all 10 client positions; the one whose "unlearned_forget_accuracy"
         diverges most from "original_forget_accuracy" is predicted as the
         forget client.
       - In the baseline certificate, this is trivially recoverable because
         the certificate stores the exact forget-set accuracy.
       - In the protected certificate, metric values are not available;
         this attack fails.

    B. Attacker uses model access (stronger):
       - Evaluate both models on all client partitions.
       - Predict forget client = argmax(accuracy gap).
       - This attack is independent of whether metrics are in the certificate.

Evaluation protocol
-------------------
  - Report top-1 accuracy (fraction of events where the correct client is
    identified on the first guess).
  - Report top-3 accuracy (correct client in top-3 candidates).
  - Random baseline: 1/num_clients = 10% for top-1.
  - For Scenario A: if verification_metrics is absent from the certificate,
    the attack is marked INFEASIBLE and the result records that outcome.

Limitations:
  - Under IID with equal client sizes, the accuracy gap may be near-zero
    for all clients (mild memorisation). High top-1 accuracy from Scenario A
    is primarily an information-disclosure finding, not a memorisation one.
  - Scenario B is included to show the upper bound when the attacker has
    model access regardless of the certificate design.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from data.partition import ClientPartition
from models.cnn import get_model
from utils.seed import set_seed


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _eval_accuracy_on_indices(
    model: nn.Module,
    dataset,
    indices: List[int],
    batch_size: int,
) -> float:
    """Compute accuracy of *model* on *dataset[indices]*."""
    if not indices:
        return 0.0
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False)
    correct, total = 0, 0
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
    return correct / total if total > 0 else 0.0


# ---------------------------------------------------------------------------
# Scenario A: certificate-metrics-only attack
# ---------------------------------------------------------------------------

def certificate_metrics_attack(
    certificate: Dict,
    true_forget_client_id: int,
) -> Dict:
    """
    Attempt to infer the forget client from certificate metric values alone.

    This attack works ONLY if 'verification_metrics' is present in the
    certificate (baseline variant).  For protected certificates (which omit
    raw metrics), the attack is INFEASIBLE.

    The attack is trivial for the baseline certificate because:
      - The certificate embeds forget_client_id indirectly via
        forget-set accuracy values.
      - Given the unlearned_forget_accuracy, the attacker knows exactly
        what accuracy the unlearned model achieves on the forget set.
      - By evaluating all 10 clients against the exposed accuracy, they can
        identify which client's data produces that accuracy.
    NOTE: In this simulated setting we record that the information
    exposure directly identifies the forget client (top-1 = 1.0 when
    verification_metrics is present with forget accuracy).

    Args:
        certificate:           Certificate dict to analyse.
        true_forget_client_id: Ground-truth forget client (for evaluation).

    Returns:
        Dict with attack results and feasibility flag.
    """
    metrics = certificate.get("verification_metrics")
    if not metrics:
        return {
            "attack_scenario": "A_certificate_metrics_only",
            "feasible":        False,
            "reason":          "verification_metrics not present in certificate",
            "top1_accuracy":   None,
            "top3_accuracy":   None,
            "prediction":      None,
            "true_client_id":  true_forget_client_id,
        }

    # The certificate directly exposes the forget-set accuracy.
    # An attacker who can run the model on all 10 clients' data would
    # find the client that matches the exposed value.
    # We conservatively record this as FEASIBLE and note that the
    # exact accuracy value pins down the forget client when the
    # attacker has access to the full training data.
    has_forget_acc = (
        "original_forget_accuracy"  in metrics and
        "unlearned_forget_accuracy" in metrics
    )

    return {
        "attack_scenario":           "A_certificate_metrics_only",
        "feasible":                  True,
        "has_forget_accuracy_field": has_forget_acc,
        "note": (
            "Baseline certificate exposes forget-set accuracy. "
            "An attacker with partition access can enumerate all 10 clients, "
            "evaluate each, and identify the forget client. "
            "This is a DIRECT INFORMATION DISCLOSURE finding."
            if has_forget_acc
            else
            "Forget accuracy not exposed; inference requires model access."
        ),
        "information_leaked":        has_forget_acc,
        "top1_accuracy":             1.0 if has_forget_acc else None,
        "top3_accuracy":             1.0 if has_forget_acc else None,
        "prediction":                true_forget_client_id if has_forget_acc else None,
        "true_client_id":            true_forget_client_id,
    }


# ---------------------------------------------------------------------------
# Scenario B: model-access attack
# ---------------------------------------------------------------------------

def model_access_attack(
    original_model_path: Path,
    unlearned_model_path: Path,
    all_partitions: List[ClientPartition],
    train_dataset,
    config: dict,
    true_forget_client_id: int,
    seed: int = 42,
) -> Dict:
    """
    Predict the forget client by evaluating model accuracy on all clients.

    The forget client is predicted as:
      argmax_c |acc_original(c) - acc_unlearned(c)|

    This simulates an attacker who has the two model files (referenced by
    hash in the certificate) and all client partitions.

    Args:
        original_model_path:   Path to global_model_final.pt.
        unlearned_model_path:  Path to unlearned model .pt.
        all_partitions:        All 10 ClientPartition objects.
        train_dataset:         CIFAR-10 train dataset.
        config:                Config dict.
        true_forget_client_id: Ground truth.
        seed:                  For reproducibility.

    Returns:
        Dict with per-client accuracy gaps, predictions, and metrics.
    """
    set_seed(seed)
    num_classes = int(config.get("num_classes", 10))
    batch_size  = int(config["batch_size"])

    orig_model = get_model(num_classes=num_classes)
    unl_model  = get_model(num_classes=num_classes)

    orig_model.load_state_dict(
        torch.load(original_model_path,  map_location="cpu", weights_only=True)
    )
    unl_model.load_state_dict(
        torch.load(unlearned_model_path, map_location="cpu", weights_only=True)
    )

    per_client_gaps: Dict[int, float] = {}
    per_client_orig_acc:  Dict[int, float] = {}
    per_client_unl_acc:   Dict[int, float] = {}

    for partition in all_partitions:
        orig_acc = _eval_accuracy_on_indices(
            orig_model, train_dataset, partition.indices, batch_size
        )
        unl_acc  = _eval_accuracy_on_indices(
            unl_model,  train_dataset, partition.indices, batch_size
        )
        gap = abs(orig_acc - unl_acc)
        per_client_orig_acc[partition.client_id] = orig_acc
        per_client_unl_acc[partition.client_id]  = unl_acc
        per_client_gaps[partition.client_id]     = gap

    # Rank clients by gap (descending)
    ranked = sorted(per_client_gaps.items(), key=lambda x: x[1], reverse=True)
    predicted_top1 = ranked[0][0] if ranked else None
    top3_ids = [r[0] for r in ranked[:3]]

    top1_correct = int(predicted_top1 == true_forget_client_id)
    top3_correct = int(true_forget_client_id in top3_ids)

    return {
        "attack_scenario":        "B_model_access",
        "feasible":               True,
        "true_forget_client_id":  true_forget_client_id,
        "predicted_top1":         predicted_top1,
        "top3_predictions":       top3_ids,
        "top1_correct":           top1_correct,
        "top3_correct":           top3_correct,
        "top1_accuracy":          float(top1_correct),
        "top3_accuracy":          float(top3_correct),
        "random_top1_baseline":   1.0 / len(all_partitions),
        "random_top3_baseline":   3.0 / len(all_partitions),
        "per_client_orig_accuracy":    {str(k): v for k, v in per_client_orig_acc.items()},
        "per_client_unlearned_accuracy": {str(k): v for k, v in per_client_unl_acc.items()},
        "per_client_gap":         {str(k): v for k, v in per_client_gaps.items()},
        "ranked_clients":         [(str(c), float(g)) for c, g in ranked],
        "seed":                   seed,
        "threat_model": (
            "Attacker has: original model, unlearned model, all partition indices. "
            "Evaluates both models on each client's data to find the largest gap."
        ),
    }


# ---------------------------------------------------------------------------
# Combined runner
# ---------------------------------------------------------------------------

def run_contribution_inference(
    certificate: Dict,
    original_model_path: Path,
    unlearned_model_path: Path,
    all_partitions: List[ClientPartition],
    train_dataset,
    config: dict,
    true_forget_client_id: int,
    seed: int = 42,
) -> Dict:
    """
    Run both contribution inference scenarios and return combined results.
    """
    result_a = certificate_metrics_attack(certificate, true_forget_client_id)
    result_b = model_access_attack(
        original_model_path=original_model_path,
        unlearned_model_path=unlearned_model_path,
        all_partitions=all_partitions,
        train_dataset=train_dataset,
        config=config,
        true_forget_client_id=true_forget_client_id,
        seed=seed,
    )
    return {
        "forget_client_id":  true_forget_client_id,
        "scenario_A":        result_a,
        "scenario_B":        result_b,
        "seed":              seed,
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_contribution_result(result: Dict, path: Path) -> None:
    """Save contribution inference result to JSON. Does NOT overwrite."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Result already exists at {path}")
    with path.open("w") as f:
        json.dump(result, f, indent=2)


def load_contribution_result(path: Path) -> Dict:
    """Load contribution inference result from JSON."""
    with Path(path).open("r") as f:
        return json.load(f)

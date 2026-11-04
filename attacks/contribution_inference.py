"""
attacks/contribution_inference.py
-----------------------------------
Contribution inference attack: can the auditor distinguish which client
was forgotten using model behavior, and what raw metrics do certificates
disclose?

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

Experiment design
-----------------
The model-behavior attack is a stronger-threat-model experiment:

  Feature construction:
    For each candidate client c in {0, ..., num_clients-1}:
      f(c) = |accuracy_of_unlearned_model_on_client_c_data -
              accuracy_of_original_model_on_client_c_data|
    The forget client is predicted as the one with the largest accuracy gap
    (the unlearned model should behave differently on the actual forget
    client's data vs. on other clients' data).

  - Evaluate both models on all client partitions.
  - Predict forget client = argmax(accuracy gap).
  - This is not a certificate-only attack.

Separately, :func:`certificate_metrics_attack` inventories certificate
fields. It does not infer client identity or report classification metrics.

Evaluation protocol
-------------------
  - Report top-1 accuracy (fraction of events where the correct client is
    identified on the first guess).
  - Report top-3 accuracy (correct client in top-3 candidates).
  - Random baseline: 1/num_clients = 10% for top-1.
Limitations:
  - Under IID with equal client sizes, the accuracy gap may be near-zero
    for all clients (mild memorisation).
  - The model-behavior experiment requires private model checkpoints and client
    partitions and must be reported separately from certificate-only results.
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
# Scenario A: certificate-assisted metric disclosure
# ---------------------------------------------------------------------------

def certificate_metrics_attack(
    certificate: Dict,
) -> Dict:
    """
    Inventory raw metric disclosure in a certificate.

    This function does not infer client identity: metric disclosure alone
    provides neither a prediction rule nor evaluation labels. Model- and
    partition-based inference is handled separately by
    :func:`model_access_attack`.
    """
    metrics = certificate.get("verification_metrics")
    if not isinstance(metrics, dict) or not metrics:
        return {
            "attack_scenario": "certificate_assisted_metric_disclosure",
            "feasible":        False,
            "reason":          "verification_metrics not present in certificate",
            "exposed_metric_fields": [],
            "has_forget_accuracy_field": False,
            "client_id_explicitly_disclosed": False,
            "raw_metrics_disclosed": False,
            "top1_accuracy":   None,
            "top3_accuracy":   None,
            "prediction":      None,
        }

    has_forget_acc = (
        "original_forget_accuracy"  in metrics and
        "unlearned_forget_accuracy" in metrics
    )

    return {
        "attack_scenario": "certificate_assisted_metric_disclosure",
        "feasible":                  True,
        "exposed_metric_fields":     sorted(metrics),
        "has_forget_accuracy_field": has_forget_acc,
        "client_id_explicitly_disclosed": "forget_client_id" in metrics,
        "raw_metrics_disclosed":     True,
        "top1_accuracy":             None,
        "top3_accuracy":             None,
        "prediction":                None,
    }


# ---------------------------------------------------------------------------
# Public-only baseline: unlearning-status inference
# ---------------------------------------------------------------------------


def infer_unlearning_status(
    certificate: Dict,
    *,
    allow_model_access: bool = False,
    original_model_path: Optional[Path] = None,
    unlearned_model_path: Optional[Path] = None,
) -> Dict:
    """
    Infer the unlearning status from certificate metadata alone.

    Threat model:
      - Public-only baseline: the attacker may read only the certificate.
      - Private model weights, client partitions, gradients, and data are
        not permitted unless the caller explicitly opts into `allow_model_access`.

    Returns a structured result with a categorical status ∈ {likely_unlearned,
    likely_not_unlearned, inconclusive}. The status is derived from the public
    verification_outcome field, and—when allowed—can be refined using model
    access. The public-only baseline is intentionally conservative and never
    reads non-public artifacts.
    """
    if original_model_path is not None or unlearned_model_path is not None:
        if not allow_model_access:
            raise ValueError(
                "Private model access is not allowed for the public-only status inference baseline. "
                "Set allow_model_access=True only for a stronger threat model."
            )

    outcome = certificate.get("verification_outcome")
    metrics = certificate.get("verification_metrics")

    if outcome == "PASS":
        status = "likely_unlearned"
        explanation = "Public certificate indicates the verification thresholds passed."
    elif outcome == "FAIL":
        status = "likely_not_unlearned"
        explanation = "Public certificate indicates the verification thresholds were not met."
    elif outcome == "INCONCLUSIVE":
        status = "inconclusive"
        explanation = "Public certificate does not support a confident status conclusion."
    else:
        status = "inconclusive"
        explanation = "Certificate lacks a public verification outcome; status remains inconclusive."

    return {
        "attack_scenario": "public_only_status_inference",
        "feasible": True,
        "allowed_private_access": allow_model_access,
        "independent_private_fact": False,
        "public_signal_used": ["verification_outcome"],
        "threat_model": (
            "Certificate-only/public baseline. No private checkpoints, gradients, partition files, "
            "or dataset contents are read unless allow_model_access=True."
        ),
        "verification_outcome": outcome,
        "status": status,
        "explanation": explanation,
        "has_public_metrics": bool(metrics),
        "derived_from_disclosed_verification": True,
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
    result_a = certificate_metrics_attack(certificate)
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

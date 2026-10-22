"""
attacks/membership_inference.py
--------------------------------
Membership inference attack against a certificate-exposed unlearning event.

Threat model
------------
Attacker knowledge:
  - One baseline certificate (the "audit record" the attacker can read).
  - The unlearned model state (loadable via unlearned_model_hash lookup
    or direct path — in our experimental setting the attacker is given
    the model path as a proxy for full certificate-based access).
  - A reference dataset drawn from the same distribution (CIFAR-10 public
    test set), but NOT the forget client's actual training data.
  - The attacker does NOT have the original model weights, client gradients,
    or training data. It uses only what the certificate exposes.

Attacker goal:
  Predict whether a candidate sample s was in the forget client's
  training set (member) or not (non-member).

Attack design
-------------
We implement the LOSS-THRESHOLD attack (Yeom et al., 2018), which is the
standard baseline for MIA evaluation:

  - Feature: the cross-entropy loss of the unlearned model on sample s.
  - Decision rule: predict MEMBER if loss < threshold.
  - Rationale: models typically have lower loss on training members than
    on non-members.
  - For UNLEARNING evaluation specifically: if the model has genuinely
    forgotten a client, its loss on that client's samples should resemble
    its loss on non-members. High attack performance means the model still
    "recognises" members — evidence of incomplete forgetting.

In this setup:
  - Members: a held-out subset of the forget client's training data.
    (We split the forget client's indices: half used as evaluation members,
    the other half is never used — this prevents data leakage where the
    attacker trains on the very data being attacked.)
  - Non-members: samples from other clients' data or the test set,
    matched in count to the member set.

Evaluation protocol
-------------------
  - Fixed random seed for all splits.
  - Members and non-members are sampled without replacement.
  - Attack performance:
      accuracy, precision, recall, ROC-AUC, attack advantage.
  - Attack advantage = 2 * |accuracy - 0.5|  (0 = random, 1 = perfect).
  - A random classifier baseline (0.5 AUC, 0.0 advantage) is included.

Limitations (documented):
  - The loss-threshold attack is a weak lower bound. It does not imply
    that stronger attacks (e.g. shadow model attacks) would fail.
  - Under IID conditions with 5000 samples/client, memorisation is mild
    and loss-based MIA is expected to be near-random. This is not a bug.
  - We do NOT assume gradient access. Certificates in this project do not
    expose gradients.
  - Attack performance near 0.5 AUC does NOT prove unlearning. It only
    means the loss-threshold attack cannot distinguish members from
    non-members with the exposed information.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from data.partition import ClientPartition
from models.cnn import get_model
from utils.seed import set_seed


# ---------------------------------------------------------------------------
# Attack constants
# ---------------------------------------------------------------------------

# Fraction of forget client's indices used as "member" candidates.
# We hold out this fraction so the rest remains unseen.
MEMBER_FRACTION = 0.5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compute_losses(
    model: nn.Module,
    dataset,
    indices: List[int],
    batch_size: int,
) -> np.ndarray:
    """
    Return per-sample cross-entropy loss for *indices* in *dataset*.

    Uses reduction="none" so each sample has its own scalar loss.
    """
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False)
    criterion = nn.CrossEntropyLoss(reduction="none")
    losses: List[float] = []
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            l = criterion(model(images), labels)
            losses.extend(l.cpu().tolist())
    return np.array(losses, dtype=np.float32)


def _roc_auc_from_scores(
    labels: np.ndarray,
    scores: np.ndarray,
) -> float:
    """
    Compute ROC-AUC without sklearn for environments where it is unavailable.
    Falls back to sklearn if available for numerical precision.

    labels: 1 = member, 0 = non-member
    scores: higher = more likely member (we negate loss, so lower loss → member)
    """
    try:
        from sklearn.metrics import roc_auc_score
        import math
        result = roc_auc_score(labels, scores)
        # sklearn returns nan when only one class is present
        if math.isnan(result):
            return 0.5
        return float(result)
    except ValueError:
        # Only one class present — AUC undefined, return random baseline
        return 0.5
    except ImportError:
        # Wilcoxon–Mann–Whitney U-statistic
        pos = scores[labels == 1]
        neg = scores[labels == 0]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        count = sum(
            1.0 if p > n else 0.5 if p == n else 0.0
            for p in pos for n in neg
        )
        return count / (len(pos) * len(neg))


def _classification_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
) -> Dict[str, float]:
    """Compute accuracy, precision, recall from binary {0,1} labels/preds."""
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    total = tp + fp + fn + tn
    accuracy  = (tp + tn) / total if total > 0 else 0.5
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "accuracy":  accuracy,
        "precision": precision,
        "recall":    recall,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


# ---------------------------------------------------------------------------
# Core attack
# ---------------------------------------------------------------------------

def run_membership_inference_attack(
    unlearned_model_path: Path,
    forget_client_partition: ClientPartition,
    train_dataset,
    test_dataset,
    config: dict,
    seed: int = 42,
    member_fraction: float = MEMBER_FRACTION,
) -> Dict:
    """
    Run the loss-threshold membership inference attack against the unlearned model.

    The attacker's information:
      - Access to the unlearned model (via path — simulates reading the
        model identified in the certificate).
      - Knowledge that the forget client's training data was drawn from
        CIFAR-10 with the given partition.
      - Access to CIFAR-10 test set as a pool of non-members.

    Args:
        unlearned_model_path:    Path to unlearned model .pt.
        forget_client_partition: ClientPartition of the forget client.
        train_dataset:           CIFAR-10 train dataset (for member samples).
        test_dataset:            CIFAR-10 test dataset (for non-member pool).
        config:                  Config dict (uses num_classes, batch_size).
        seed:                    Random seed for reproducible splits.
        member_fraction:         Fraction of forget indices used as members.

    Returns:
        Dict with attack results, metrics, and protocol description.
    """
    set_seed(seed)
    rng = random.Random(seed)
    num_classes = int(config.get("num_classes", 10))
    batch_size  = int(config["batch_size"])

    # --- Load unlearned model ---
    model = get_model(num_classes=num_classes)
    model.load_state_dict(
        torch.load(unlearned_model_path, map_location="cpu", weights_only=True)
    )
    model.eval()

    # --- Build member set (subset of forget client indices) ---
    forget_indices = list(forget_client_partition.indices)
    rng.shuffle(forget_indices)
    n_members = max(1, int(len(forget_indices) * member_fraction))
    member_indices = forget_indices[:n_members]

    # --- Build non-member set (same size, from test set) ---
    all_test_indices = list(range(len(test_dataset)))
    rng.shuffle(all_test_indices)
    nonmember_indices = all_test_indices[:n_members]

    # --- Compute losses ---
    member_losses    = _compute_losses(model, train_dataset, member_indices,    batch_size)
    nonmember_losses = _compute_losses(model, test_dataset,  nonmember_indices, batch_size)

    # --- Attack: predict MEMBER if loss < threshold ---
    # We use the median of all losses as threshold (optimal in expectation
    # for equal class priors).
    all_losses = np.concatenate([member_losses, nonmember_losses])
    labels     = np.array([1] * n_members + [0] * n_members, dtype=np.int32)
    threshold  = float(np.median(all_losses))

    preds = (all_losses < threshold).astype(np.int32)

    # --- Metrics ---
    cls_metrics = _classification_metrics(labels, preds)
    # Score for ROC-AUC: negate loss so higher score = more likely member
    scores   = -all_losses
    roc_auc  = _roc_auc_from_scores(labels, scores)
    advantage = 2.0 * abs(cls_metrics["accuracy"] - 0.5)

    # --- Optimal-threshold sweep for AUC confirmation ---
    # Already captured by roc_auc via the score array.

    return {
        "attack_type":           "loss_threshold_mia",
        "forget_client_id":      forget_client_partition.client_id,
        "n_members":             n_members,
        "n_nonmembers":          n_members,
        "threshold":             threshold,
        "accuracy":              cls_metrics["accuracy"],
        "precision":             cls_metrics["precision"],
        "recall":                cls_metrics["recall"],
        "roc_auc":               roc_auc,
        "attack_advantage":      advantage,
        "random_baseline_auc":   0.5,
        "random_baseline_adv":   0.0,
        "tp": cls_metrics["tp"], "fp": cls_metrics["fp"],
        "fn": cls_metrics["fn"], "tn": cls_metrics["tn"],
        "member_loss_mean":      float(member_losses.mean()),
        "member_loss_std":       float(member_losses.std()),
        "nonmember_loss_mean":   float(nonmember_losses.mean()),
        "nonmember_loss_std":    float(nonmember_losses.std()),
        "seed":                  seed,
        "member_fraction":       member_fraction,
        "threat_model":          (
            "Attacker has: unlearned model, forget partition indices, "
            "CIFAR-10 test set as non-member pool. "
            "No gradient access, no original model."
        ),
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_attack_result(result: Dict, path: Path) -> None:
    """Save an attack result dict to JSON. Does NOT overwrite."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Attack result already exists at {path}")
    with path.open("w") as f:
        json.dump(result, f, indent=2)


def load_attack_result(path: Path) -> Dict:
    """Load an attack result from JSON."""
    with Path(path).open("r") as f:
        return json.load(f)

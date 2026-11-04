"""
attacks/composition_attack.py
------------------------------
Multi-event model-access composition experiment (stronger threat model).

Research question
-----------------
Does an auditor with access to unlearned models and certificates perform
better as the number of unlearning events grows? This is not certificate-only.

Experimental design
-------------------
We simulate multiple unlearning events by treating each of the 10 CIFAR-10
clients as a distinct forget client in turn. Each event produces one
certificate (baseline or protected). We then evaluate the attack at
n = 1, 2, 3, 5, 10 certificates.

For MIA (primary leakage metric):
  - The composed attacker's view at n events includes n unlearned models and
    their certificates.
  - We evaluate MIA on each forget client's member/non-member split as
    before, but now the attacker also uses the accumulated certificates as
    prior information.
  - Non-adaptive variant: the attacker uses the SAME fixed attack procedure
    (loss-threshold) on each event, independent of prior results.
  - Adaptive variant: the attacker uses the average loss distribution from
    all prior certificates to calibrate a new threshold.

For contribution inference (Scenario A):
  - If certificates expose metric values, a single certificate is enough for
    top-1 identification. We check whether the advantage is also preserved
    with n certificates (should remain 1.0 for baseline certificates).

Cumulative leakage metric L(n)
------------------------------
We define L(n) as the mean attack advantage across n events:

    L(n) = mean_{i=1}^{n} advantage(event_i)

where advantage = 2 * |accuracy - 0.5| for MIA.

We also track ROC-AUC per event as a secondary metric.

Confound controls
-----------------
  - When comparing n=1 vs n=k, the attack protocol is held fixed.
  - The evaluation population (member/non-member indices) is the same
    for each event across all n values.
  - Random seeds are fixed per event.

Adaptive auditor (non-adaptive vs adaptive comparison)
------------------------------------------------------
Non-adaptive: threshold = median of local event losses only.
Adaptive:     threshold = median of ALL accumulated losses from
              events 1 … i-1, then applied to event i.
              (Attacker updates global loss statistics using all prior
              certificates before attacking each new event.)
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from attacks.membership_inference import (
    run_membership_inference_attack,
    _compute_losses,
    _roc_auc_from_scores,
    _classification_metrics,
    MEMBER_FRACTION,
)
from attacks.contribution_inference import certificate_metrics_attack
from data.partition import ClientPartition
from models.cnn import get_model
from utils.seed import set_seed

import random
import torch
from torch.utils.data import DataLoader, Subset
import torch.nn as nn


# ---------------------------------------------------------------------------
# Event descriptor
# ---------------------------------------------------------------------------

class UnlearningEvent:
    """
    Lightweight container for one unlearning event's artifacts.

    Attributes:
        client_id:              The forget client id (0-indexed).
        unlearned_model_path:   Path to the unlearned model .pt.
        certificate:            Certificate dict (baseline or protected).
        event_index:            Position in the sequence (0-indexed).
        seed:                   Seed used for this event's attack split.
    """

    def __init__(
        self,
        client_id: int,
        unlearned_model_path: Path,
        certificate: Dict,
        event_index: int,
        seed: int = 42,
        include_client_id_in_results: bool = False,
        public_event_id: Optional[str] = None,
    ):
        self.client_id            = client_id
        self.unlearned_model_path = Path(unlearned_model_path)
        self.certificate          = certificate
        self.event_index          = event_index
        self.seed                 = seed
        self.include_client_id_in_results = include_client_id_in_results
        self.public_event_id      = public_event_id


# ---------------------------------------------------------------------------
# Non-adaptive MIA on a single event
# ---------------------------------------------------------------------------

def _attack_single_event(
    event: UnlearningEvent,
    forget_partition: ClientPartition,
    train_dataset,
    test_dataset,
    config: dict,
    prior_loss_stats: Optional[Dict] = None,  # for adaptive variant
) -> Dict:
    """
    Run MIA on a single unlearning event.

    If prior_loss_stats is provided, use accumulated statistics to set the
    threshold (adaptive mode). Otherwise use the local median (non-adaptive).

    Returns per-event metrics dict.
    """
    rng = random.Random(event.seed)
    num_classes = int(config.get("num_classes", 10))
    batch_size  = int(config["batch_size"])

    model = get_model(num_classes=num_classes)
    model.load_state_dict(
        torch.load(event.unlearned_model_path, map_location="cpu", weights_only=True)
    )
    model.eval()

    # Member / non-member split (same as standalone MIA)
    forget_indices = list(forget_partition.indices)
    rng.shuffle(forget_indices)
    n_members = max(1, int(len(forget_indices) * MEMBER_FRACTION))
    member_indices    = forget_indices[:n_members]
    all_test_indices  = list(range(len(test_dataset)))
    rng.shuffle(all_test_indices)
    nonmember_indices = all_test_indices[:n_members]

    member_losses    = _compute_losses(model, train_dataset, member_indices,    batch_size)
    nonmember_losses = _compute_losses(model, test_dataset,  nonmember_indices, batch_size)
    all_losses       = np.concatenate([member_losses, nonmember_losses])
    labels           = np.array([1] * n_members + [0] * n_members, dtype=np.int32)

    if prior_loss_stats is not None and prior_loss_stats.get("count", 0) > 0:
        # Adaptive: use accumulated global mean as threshold
        threshold = float(prior_loss_stats["mean"])
    else:
        # Non-adaptive: local median
        threshold = float(np.median(all_losses))

    preds       = (all_losses < threshold).astype(np.int32)
    cls_metrics = _classification_metrics(labels, preds)
    roc_auc     = _roc_auc_from_scores(labels, -all_losses)
    advantage   = 2.0 * abs(cls_metrics["accuracy"] - 0.5)

    result = {
        "event_index":        event.event_index,
        "n_members":          n_members,
        "threshold":          threshold,
        "accuracy":           cls_metrics["accuracy"],
        "precision":          cls_metrics["precision"],
        "recall":             cls_metrics["recall"],
        "roc_auc":            roc_auc,
        "attack_advantage":   advantage,
        "member_loss_mean":   float(member_losses.mean()),
        "nonmember_loss_mean":float(nonmember_losses.mean()),
        "member_losses_raw":  member_losses.tolist(),     # kept for adaptive calibration
        "nonmember_losses_raw": nonmember_losses.tolist(),
    }
    if event.include_client_id_in_results:
        result["client_id"] = event.client_id
    if event.public_event_id is not None:
        result["event_id"] = event.public_event_id
    return result


def _update_prior_stats(stats: Dict, event_result: Dict) -> Dict:
    """Update running mean/count using member + non-member losses from event."""
    all_losses = (
        event_result["member_losses_raw"] +
        event_result["nonmember_losses_raw"]
    )
    n_new  = len(all_losses)
    n_old  = stats.get("count", 0)
    mu_old = stats.get("mean", 0.0)
    # Online mean update
    mu_new = (mu_old * n_old + sum(all_losses)) / (n_old + n_new)
    return {"count": n_old + n_new, "mean": mu_new}


# ---------------------------------------------------------------------------
# Composition experiment
# ---------------------------------------------------------------------------

def run_composition_experiment(
    events: List[UnlearningEvent],
    forget_partitions: Dict[int, ClientPartition],  # client_id -> partition
    train_dataset,
    test_dataset,
    config: dict,
    n_values: Optional[List[int]] = None,
) -> Dict:
    """
    Run the multi-certificate composition experiment.

    Evaluates:
      - Non-adaptive MIA at each n in n_values.
      - Adaptive MIA at each n.
      - Contribution inference (Scenario A) for each certificate.
      - Cumulative leakage curve L(n).

    Args:
        events:            Ordered list of UnlearningEvent objects.
        forget_partitions: Maps client_id to its ClientPartition.
        train_dataset:     CIFAR-10 train dataset.
        test_dataset:      CIFAR-10 test dataset.
        config:            Config dict.
        n_values:          Certificate counts to evaluate at.
                           Default: [1, 2, 3, 5, min(10, len(events))].

    Returns:
        Full composition experiment result dict.
    """
    if not events:
        raise ValueError("events list is empty.")

    if n_values is None:
        max_n = len(events)
        n_values_raw = [1, 2, 3, 5, 10]
        n_values = sorted(set(v for v in n_values_raw if v <= max_n) | {max_n})

    # --- Per-event attack (non-adaptive and adaptive in one pass) ---
    per_event_results_nonadaptive: List[Dict] = []
    per_event_results_adaptive:    List[Dict] = []
    prior_stats: Dict = {"count": 0, "mean": 0.0}

    for event in events:
        partition = forget_partitions.get(event.client_id)
        if partition is None:
            raise ValueError(f"No partition found for client_id={event.client_id}")

        # Non-adaptive (no prior)
        res_na = _attack_single_event(
            event, partition, train_dataset, test_dataset, config,
            prior_loss_stats=None,
        )
        per_event_results_nonadaptive.append(res_na)

        # Adaptive (use prior)
        res_ad = _attack_single_event(
            event, partition, train_dataset, test_dataset, config,
            prior_loss_stats=prior_stats if prior_stats["count"] > 0 else None,
        )
        per_event_results_adaptive.append(res_ad)

        # Update prior using the non-adaptive result's loss data
        prior_stats = _update_prior_stats(prior_stats, res_na)

    # --- Contribution inference (Scenario A per event) ---
    contrib_results: List[Dict] = []
    for event in events:
        ca = certificate_metrics_attack(event.certificate)
        contribution_result = {
            "event_index":   event.event_index,
            "scenario_A":    ca,
        }
        if event.include_client_id_in_results:
            contribution_result["client_id"] = event.client_id
        if event.public_event_id is not None:
            contribution_result["event_id"] = event.public_event_id
        contrib_results.append(contribution_result)

    # --- L(n) curves ---
    def _leakage_curve(per_event: List[Dict], metric: str = "attack_advantage") -> Dict[int, Dict]:
        curve = {}
        for n in n_values:
            subset = per_event[:n]
            vals   = [r[metric] for r in subset]
            curve[n] = {
                "n":     n,
                "mean":  float(np.mean(vals)),
                "std":   float(np.std(vals)) if len(vals) > 1 else 0.0,
                "min":   float(np.min(vals)),
                "max":   float(np.max(vals)),
                "values": vals,
            }
        return curve

    leakage_advantage_nonadaptive = _leakage_curve(per_event_results_nonadaptive, "attack_advantage")
    leakage_auc_nonadaptive       = _leakage_curve(per_event_results_nonadaptive, "roc_auc")
    leakage_advantage_adaptive    = _leakage_curve(per_event_results_adaptive,    "attack_advantage")
    leakage_auc_adaptive          = _leakage_curve(per_event_results_adaptive,    "roc_auc")

    # Strip raw loss arrays from final output (large + not needed for analysis)
    def _clean(results: List[Dict]) -> List[Dict]:
        cleaned = []
        for r in results:
            c = {k: v for k, v in r.items()
                 if k not in ("member_losses_raw", "nonmember_losses_raw")}
            cleaned.append(c)
        return cleaned

    return {
        "threat_model":                    "stronger_model_access",
        "n_events":                        len(events),
        "n_values_evaluated":              n_values,
        "per_event_nonadaptive":           _clean(per_event_results_nonadaptive),
        "per_event_adaptive":              _clean(per_event_results_adaptive),
        "contribution_inference":          contrib_results,
        "leakage_advantage_nonadaptive":   {str(k): v for k, v in leakage_advantage_nonadaptive.items()},
        "leakage_auc_nonadaptive":         {str(k): v for k, v in leakage_auc_nonadaptive.items()},
        "leakage_advantage_adaptive":      {str(k): v for k, v in leakage_advantage_adaptive.items()},
        "leakage_auc_adaptive":            {str(k): v for k, v in leakage_auc_adaptive.items()},
        "random_baseline_advantage":       0.0,
        "random_baseline_auc":             0.5,
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_composition_result(result: Dict, path: Path) -> None:
    """Save composition experiment result to JSON. Does NOT overwrite."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Result already exists at {path}")
    # Strip raw arrays before saving (they can be huge)
    with path.open("w") as f:
        json.dump(result, f, indent=2)


def load_composition_result(path: Path) -> Dict:
    """Load composition experiment result from JSON."""
    with Path(path).open("r") as f:
        return json.load(f)

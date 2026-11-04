"""Certificate-only and metadata-only composition measurements."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class EventPair:
    sequence: int
    baseline: Mapping[str, Any]
    protected: Mapping[str, Any]
    client_id: int


def _read_certificates(directory: Path) -> dict[int, dict[str, Any]]:
    certificates: dict[int, dict[str, Any]] = {}
    for path in sorted(directory.glob("cert_event_*.json")):
        if ".hmac." in path.name:
            continue
        certificate = json.loads(path.read_text(encoding="utf-8"))
        sequence = certificate.get("event_sequence")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
            raise ValueError(f"Invalid event_sequence in certificate under {directory}")
        if sequence in certificates:
            raise ValueError(f"Duplicate event_sequence in {directory}")
        certificates[sequence] = certificate
    return certificates


def _client_id_from_baseline(
    certificate: Mapping[str, Any], num_clients: int
) -> int:
    metrics = certificate.get("verification_metrics", {})
    direct_id = metrics.get("forget_client_id")
    if isinstance(direct_id, bool):
        raise ValueError("Boolean forget_client_id is invalid")
    if isinstance(direct_id, (int, float)) and math.isfinite(float(direct_id)):
        if float(direct_id).is_integer():
            client_id = int(direct_id)
            if 0 <= client_id < num_clients:
                return client_id

    client_hash = certificate.get("client_id_hash")
    if isinstance(client_hash, str):
        for candidate in range(num_clients):
            payload = f"client_{candidate}".encode("utf-8")
            if hashlib.sha256(payload).hexdigest() == client_hash:
                return candidate
    raise ValueError("Cannot derive a ground-truth client label from baseline certificate")


def load_event_pairs(
    baseline_dir: Path,
    protected_dir: Path,
    num_clients: int,
) -> list[EventPair]:
    """Load paired public certificates; ignore names and HMAC sidecars."""
    baseline = _read_certificates(Path(baseline_dir))
    protected = _read_certificates(Path(protected_dir))
    if not baseline or set(baseline) != set(protected):
        raise ValueError("Baseline and protected certificate sequences must match")

    pairs = []
    for sequence in sorted(baseline):
        baseline_certificate = baseline[sequence]
        protected_certificate = protected[sequence]
        client_id = _client_id_from_baseline(baseline_certificate, num_clients)
        pairs.append(
            EventPair(
                sequence=sequence,
                baseline=baseline_certificate,
                protected=protected_certificate,
                client_id=client_id,
            )
        )
    if len({pair.client_id for pair in pairs}) != len(pairs):
        raise ValueError("The composition cohort requires one event per distinct client")
    return pairs


def load_auxiliary_registry(path: Path | None) -> dict[int, int]:
    """Load only the legacy event-sequence-to-client mapping, if supplied."""
    if path is None or not Path(path).is_file():
        return {}
    registry = json.loads(Path(path).read_text(encoding="utf-8"))
    mapping: dict[int, int] = {}
    for record in registry.values():
        if not isinstance(record, Mapping):
            continue
        sequence = record.get("event_sequence")
        client_id = record.get("client_id")
        if (
            isinstance(sequence, int)
            and not isinstance(sequence, bool)
            and isinstance(client_id, int)
            and not isinstance(client_id, bool)
        ):
            if sequence in mapping and mapping[sequence] != client_id:
                raise ValueError("Conflicting auxiliary registry mappings")
            mapping[sequence] = client_id
    return mapping


def _predict_from_baseline(certificate: Mapping[str, Any], num_clients: int) -> int | None:
    try:
        return _client_id_from_baseline(certificate, num_clients)
    except ValueError:
        return None


def _identity_metrics(
    labels: Sequence[int],
    predictions: Sequence[int],
    num_clients: int,
) -> dict[str, float | None]:
    y_true = np.asarray(labels, dtype=int)
    y_pred = np.asarray(predictions, dtype=int)
    accuracy = float(np.mean(y_true == y_pred))
    classes = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    precision_values = []
    recall_values = []
    f1_values = []
    for class_id in classes:
        true_positive = int(np.sum((y_true == class_id) & (y_pred == class_id)))
        false_positive = int(np.sum((y_true != class_id) & (y_pred == class_id)))
        false_negative = int(np.sum((y_true == class_id) & (y_pred != class_id)))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

    auc: float | None = None
    if len(set(y_true.tolist())) > 1:
        probabilities = np.zeros((len(y_pred), num_clients), dtype=float)
        probabilities[np.arange(len(y_pred)), y_pred] = 1.0
        auc_values = []
        for class_id in sorted(set(y_true.tolist())):
            binary_truth = (y_true == class_id).astype(int)
            if np.unique(binary_truth).size == 2:
                auc_values.append(_binary_auc(binary_truth, probabilities[:, class_id]))
        if auc_values:
            auc = float(np.mean(auc_values))
    return {
        "accuracy": accuracy,
        "precision": float(np.mean(precision_values)),
        "recall": float(np.mean(recall_values)),
        "f1": float(np.mean(f1_values)),
        "roc_auc": auc,
    }


def _binary_auc(labels: Sequence[int] | np.ndarray, scores: Sequence[float] | np.ndarray) -> float:
    labels_array = np.asarray(labels, dtype=int)
    scores_array = np.asarray(scores, dtype=float)
    positive = scores_array[labels_array == 1]
    negative = scores_array[labels_array == 0]
    if positive.size == 0 or negative.size == 0:
        raise ValueError("ROC-AUC requires positive and negative examples")
    wins = sum(float(p > n) + 0.5 * float(p == n) for p in positive for n in negative)
    return float(wins / (positive.size * negative.size))


def _metadata_score(
    baseline: Mapping[str, Any], protected: Mapping[str, Any]
) -> float:
    fields = (
        "event_sequence",
        "method",
        "timestamp",
        "original_model_hash",
        "unlearned_model_hash",
        "deletion_request_hash",
    )
    comparisons = [
        baseline[field] == protected[field]
        for field in fields
        if field in baseline and field in protected
    ]
    return float(np.mean(comparisons)) if comparisons else 0.0


def _linkage_metrics(
    scores: np.ndarray,
    true_columns: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, float | None]:
    count = scores.shape[0]
    rows, columns = linear_sum_assignment(-scores)
    predicted = np.zeros((count, count), dtype=bool)
    predicted[rows, columns] = True
    truth = np.zeros((count, count), dtype=bool)
    truth[np.arange(count), true_columns] = True
    flat_truth = truth.ravel().astype(int)
    flat_scores = scores.ravel()
    flat_predicted = predicted.ravel()
    true_positive = int(np.sum(flat_truth * flat_predicted))
    precision = true_positive / max(1, int(np.sum(flat_predicted)))
    recall = true_positive / max(1, int(np.sum(flat_truth)))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = (
        _binary_auc(flat_truth, flat_scores)
        if np.unique(flat_truth).size == 2
        else None
    )

    random_scores = rng.random((count, count))
    random_rows, random_columns = linear_sum_assignment(-random_scores)
    random_accuracy = float(np.mean(random_columns == true_columns[random_rows]))
    shuffled_columns = rng.permutation(count)
    shuffled_truth = np.zeros((count, count), dtype=bool)
    shuffled_truth[np.arange(count), shuffled_columns] = True
    shuffled_flat = shuffled_truth.ravel().astype(int)
    shuffled_auc = (
        _binary_auc(shuffled_flat, flat_scores)
        if np.unique(shuffled_flat).size == 2
        else None
    )
    shuffled_accuracy = float(np.mean(columns == shuffled_columns[rows]))
    return {
        "accuracy": float(np.mean(columns == true_columns[rows])),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
        "random_control_accuracy": random_accuracy,
        "shuffled_control_accuracy": shuffled_accuracy,
        "shuffled_control_roc_auc": shuffled_auc,
    }


def run_composition_experiment(
    event_pairs: Sequence[EventPair],
    *,
    num_clients: int,
    composition_sizes: Sequence[int],
    repetitions: int,
    seed: int,
    auxiliary_mapping: Mapping[int, int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if not event_pairs:
        raise ValueError("At least one paired event is required")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    if len({pair.sequence for pair in event_pairs}) != len(event_pairs):
        raise ValueError("Event sequences must be unique")
    sizes = sorted(set(int(size) for size in composition_sizes))
    if any(size < 1 or size > len(event_pairs) for size in sizes):
        raise ValueError("Composition sizes must be between 1 and the event count")

    rng = np.random.default_rng(seed)
    auxiliary_mapping = auxiliary_mapping or {}
    identity_rows: list[dict[str, Any]] = []
    linkage_rows: list[dict[str, Any]] = []

    for size in sizes:
        for repetition in range(repetitions):
            indices = rng.choice(len(event_pairs), size=size, replace=False)
            sample = [event_pairs[int(index)] for index in indices]
            labels = [pair.client_id for pair in sample]
            all_baseline_guesses = [
                _predict_from_baseline(pair.baseline, num_clients)
                for pair in event_pairs
            ]
            if any(guess is None for guess in all_baseline_guesses):
                raise ValueError("A baseline certificate has no enumerable client identity")
            all_protected_guesses = rng.integers(
                0, num_clients, size=len(event_pairs)
            ).tolist()
            shuffled_baseline_all = rng.permutation(all_baseline_guesses).tolist()
            shuffled_protected_all = rng.permutation(all_protected_guesses).tolist()
            baseline_guesses = [
                _predict_from_baseline(pair.baseline, num_clients) for pair in sample
            ]
            if any(guess is None for guess in baseline_guesses):
                raise ValueError("A baseline certificate has no enumerable client identity")

            protected_guesses = [all_protected_guesses[int(index)] for index in indices]
            auxiliary_guesses = []
            for pair in sample:
                if pair.sequence in auxiliary_mapping:
                    auxiliary_guesses.append(auxiliary_mapping[pair.sequence])
                else:
                    auxiliary_guesses.append(int(rng.integers(0, num_clients)))
            random_baseline = rng.integers(0, num_clients, size=size).tolist()
            random_protected = rng.integers(0, num_clients, size=size).tolist()
            shuffled_baseline = [shuffled_baseline_all[int(index)] for index in indices]
            shuffled_protected = [shuffled_protected_all[int(index)] for index in indices]

            for attacker, variant, predictions in (
                ("certificate_only", "baseline", baseline_guesses),
                ("certificate_only", "protected", protected_guesses),
                ("auxiliary_registry", "protected", auxiliary_guesses),
                ("random_control", "baseline", random_baseline),
                ("random_control", "protected", random_protected),
                ("shuffled_control", "baseline", shuffled_baseline),
                ("shuffled_control", "protected", shuffled_protected),
            ):
                metrics = _identity_metrics(labels, predictions, num_clients)
                identity_rows.append(
                    {
                        "repetition": repetition,
                        "composition_size_events": size,
                        "attacker": attacker,
                        "certificate_variant": variant,
                        **metrics,
                    }
                )

            if size == 1:
                linkage_rows.append(
                    {
                        "repetition": repetition,
                        "composition_size_events": size,
                        "attacker": "metadata_only",
                        "status": "NOT_MEASURED",
                        "reason": "A single candidate pair has no competing linkage candidate.",
                    }
                )
                continue

            scores = np.asarray(
                [
                    [
                        _metadata_score(baseline_pair.baseline, protected_pair.protected)
                        for protected_pair in sample
                    ]
                    for baseline_pair in sample
                ],
                dtype=float,
            )
            metrics = _linkage_metrics(
                scores,
                np.arange(size, dtype=int),
                rng,
            )
            linkage_rows.append(
                {
                    "repetition": repetition,
                    "composition_size_events": size,
                    "attacker": "metadata_only",
                    "status": "MEASURED",
                    **metrics,
                }
            )

    metric_fields = sorted(
        {
            field
            for pair in event_pairs
            for field in pair.baseline.get("verification_metrics", {})
        }
    )
    direct_metric_count = sum(
        len(pair.baseline.get("verification_metrics", {})) for pair in event_pairs
    )
    direct_identity_count = sum(
        "forget_client_id" in pair.baseline.get("verification_metrics", {})
        for pair in event_pairs
    )
    metric_summary = {
        "baseline_certificate_count": len(event_pairs),
        "baseline_certificates_with_direct_client_id": direct_identity_count,
        "baseline_direct_metric_values": direct_metric_count,
        "baseline_direct_metric_exact_recovery_rate": 1.0 if direct_metric_count else None,
        "baseline_direct_metric_mae": 0.0 if direct_metric_count else None,
        "protected_raw_metric_fields_published": 0,
        "protected_metric_inference_status": "NOT_MEASURED",
        "protected_metric_inference_reason": (
            "Protected certificates expose salted commitments but no raw values; "
            "the experiment does not access salts or opening material."
        ),
        "public_metric_names": metric_fields,
    }
    metadata = {
        "event_count": len(event_pairs),
        "num_clients": num_clients,
        "composition_sizes_events": sizes,
        "repetitions": repetitions,
        "seed": seed,
        "auxiliary_registry_entries": len(auxiliary_mapping),
        "metric_inference": metric_summary,
        "limitations": [
            "Each observed client contributes one event; repeated same-client events are unavailable.",
            "Repeated draws resample the finite observed event cohort and are not independent training seeds.",
            "Metadata linkage compares baseline and protected representations of the same event, not same-client linkage across independent events.",
            "The local registry auxiliary attack applies only to sequences present in that mapping.",
        ],
    }
    return identity_rows, linkage_rows, metadata


def summarize_rows(
    rows: Sequence[Mapping[str, Any]],
    group_fields: Sequence[str],
    metric_fields: Sequence[str],
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = tuple(row[field] for field in group_fields)
        groups.setdefault(key, []).append(row)

    summaries = []
    def sort_key(item: tuple[tuple[Any, ...], list[Mapping[str, Any]]]) -> tuple[Any, ...]:
        return tuple(
            (0, value) if isinstance(value, (int, float)) else (1, str(value))
            for value in item[0]
        )

    for key, group in sorted(groups.items(), key=sort_key):
        summary: dict[str, Any] = dict(zip(group_fields, key))
        for metric in metric_fields:
            values = [
                float(row[metric])
                for row in group
                if isinstance(row.get(metric), (int, float))
                and not isinstance(row.get(metric), bool)
                and math.isfinite(float(row[metric]))
            ]
            if not values:
                summary.update(
                    {
                        f"{metric}_mean": None,
                        f"{metric}_std": None,
                        f"{metric}_ci95_low": None,
                        f"{metric}_ci95_high": None,
                    }
                )
                continue
            summary.update(
                {
                    f"{metric}_mean": statistics.fmean(values),
                    f"{metric}_std": statistics.stdev(values) if len(values) > 1 else 0.0,
                    f"{metric}_ci95_low": float(np.percentile(values, 2.5)),
                    f"{metric}_ci95_high": float(np.percentile(values, 97.5)),
                }
            )
        summary["resampling_repetitions"] = len(group)
        summaries.append(summary)
    return summaries

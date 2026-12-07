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


def evaluate_stripped_baseline_and_commitment_audit(
    event_pairs: Sequence[EventPair],
    *,
    num_clients: int = 10,
    repetitions: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Evaluate non-trivial baseline attacks (with `forget_client_id` removed),
    commitment enumeration resistance without the salt, and cross-format
    metadata linkage before vs. after metadata hardening.
    """
    import hmac
    import os
    from certificates.protected_certificate import harden_protected_certificate_metadata

    rng = np.random.default_rng(seed)

    # 1. Non-trivial baseline: strip forget_client_id, rely solely on SHA-256(client_i)
    hash_enum_hits = 0
    for pair in event_pairs:
        stripped = dict(pair.baseline)
        stripped_metrics = dict(stripped.get("verification_metrics", {}))
        stripped_metrics.pop("forget_client_id", None)
        stripped["verification_metrics"] = stripped_metrics
        # Enumerate client_0..client_{N-1} against client_id_hash only
        recovered = None
        client_hash = stripped.get("client_id_hash")
        for candidate in range(num_clients):
            if hashlib.sha256(f"client_{candidate}".encode("utf-8")).hexdigest() == client_hash:
                recovered = candidate
                break
        if recovered == pair.client_id:
            hash_enum_hits += 1

    # 2. Protected commitment audit: attempt unkeyed/wrong-salt enumeration on real certs
    unkeyed_enum_hits = 0
    wrong_salt_enum_hits = 0
    all_commitments: list[str] = []
    for pair in event_pairs:
        c_commit = str(pair.protected.get("client_commitment", ""))
        if c_commit:
            all_commitments.append(c_commit)
        for m_val in pair.protected.get("metric_commitments", {}).values():
            if isinstance(m_val, str):
                all_commitments.append(m_val)
        # Unkeyed SHA-256 enumeration and random-salt HMAC enumeration
        wrong_salt = os.urandom(32)
        for candidate in range(num_clients):
            if hashlib.sha256(f"client_{candidate}".encode("utf-8")).hexdigest() == c_commit:
                unkeyed_enum_hits += 1
            if hmac.new(wrong_salt, f"client_{candidate}".encode("utf-8"), hashlib.sha256).hexdigest() == c_commit:
                wrong_salt_enum_hits += 1

    # Bit-balance check across all real 256-bit commitments (expected ~0.500)
    bit_ones = sum(bin(int(c, 16)).count("1") for c in all_commitments)
    bit_total = len(all_commitments) * 256
    bit_fraction_ones = bit_ones / bit_total if bit_total else 0.0

    # 3. Cross-format metadata linkage BEFORE vs. AFTER metadata hardening
    hardened_pairs = []
    for pair in event_pairs:
        salt_hex = os.urandom(32).hex()
        hardened_prot = harden_protected_certificate_metadata(pair.protected, salt_hex)
        hardened_pairs.append((pair.baseline, hardened_prot))

    def _linkage_accuracy_over_k(pairs_list, k: int, use_hardened: bool) -> float:
        accs = []
        for _ in range(repetitions):
            idx = rng.choice(len(pairs_list), size=k, replace=False)
            if use_hardened:
                sub = [pairs_list[int(i)] for i in idx]
                scores = np.asarray(
                    [
                        [
                            _metadata_score(b_cert, p_cert)
                            for _, p_cert in sub
                        ]
                        for b_cert, _ in sub
                    ],
                    dtype=float,
                )
            else:
                sub_p = [event_pairs[int(i)] for i in idx]
                scores = np.asarray(
                    [
                        [
                            _metadata_score(bp.baseline, pp.protected)
                            for pp in sub_p
                        ]
                        for bp in sub_p
                    ],
                    dtype=float,
                )
            # Break exact ties uniformly at random so identical scores do not leak index order
            perm = rng.permutation(k)
            permuted_scores = scores[:, perm]
            rows, cols = linear_sum_assignment(-permuted_scores)
            predicted_orig_cols = perm[cols]
            accs.append(float(np.mean(predicted_orig_cols == rows)))
        return float(np.mean(accs))

    linkage_comparison = {}
    for k in (2, 3, 5, 10):
        if k <= len(event_pairs):
            linkage_comparison[str(k)] = {
                "standard_protected_linkage_accuracy": _linkage_accuracy_over_k(
                    event_pairs, k, use_hardened=False
                ),
                "hardened_protected_linkage_accuracy": _linkage_accuracy_over_k(
                    hardened_pairs, k, use_hardened=True
                ),
            }

    # 4. Fully stripped baseline (no forget_client_id AND no client_id_hash):
    # check whether the remaining 14 raw numeric metrics still uniquely fingerprint each event.
    metric_vectors = []
    metric_triples = []
    for pair in event_pairs:
        vm = {
            k: v
            for k, v in pair.baseline.get("verification_metrics", {}).items()
            if k != "forget_client_id"
        }
        metric_vectors.append(tuple(sorted((k, round(float(v), 8)) for k, v in vm.items())))
        metric_triples.append(
            (
                round(float(vm.get("original_forget_accuracy", 0.0)), 6),
                round(float(vm.get("unlearned_forget_accuracy", 0.0)), 6),
                round(float(vm.get("prediction_agreement_forget_set", 0.0)), 6),
            )
        )

    return {
        "event_count": len(event_pairs),
        "stripped_baseline_sha256_enumeration_hits": hash_enum_hits,
        "stripped_baseline_sha256_enumeration_rate": hash_enum_hits / len(event_pairs),
        "fully_stripped_baseline_unique_metric_vectors": len(set(metric_vectors)),
        "fully_stripped_baseline_unique_forget_triples": len(set(metric_triples)),
        "protected_raw_metric_vectors_exposed": 0,
        "protected_unkeyed_enumeration_hits": unkeyed_enum_hits,
        "protected_wrong_salt_enumeration_hits": wrong_salt_enum_hits,
        "total_commitments_audited": len(all_commitments),
        "unique_commitments_audited": len(set(all_commitments)),
        "commitment_bit_ones_fraction": bit_fraction_ones,
        "metadata_linkage_before_vs_after_hardening": linkage_comparison,
    }


def evaluate_ml_linkage_on_sequential_corpus(
    sequential_records: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Train LogisticRegression and RandomForest same-client pairwise linkage
    classifiers on a genuine sequential repeated-client certificate corpus,
    comparing v2.0-protected against v2.1-protected-hardened views.

    Each item in sequential_records must contain:
      - "client_id": int (ground truth, held out from attacker features)
      - "protected_v2": dict
      - "hardened_v21": dict
    """
    from itertools import combinations
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    def _pair_features(a: Mapping[str, Any], b: Mapping[str, Any], hardened: bool) -> list[float]:
        same_method = float(a.get("method") == b.get("method"))
        same_outcome = float(a.get("verification_outcome") == b.get("verification_outcome"))
        same_client_commit = float(a.get("client_commitment") == b.get("client_commitment"))
        len_diff = abs(len(json.dumps(dict(a))) - len(json.dumps(dict(b))))
        if hardened:
            same_day = float(a.get("timestamp_bucket") == b.get("timestamp_bucket"))
            art_a = a.get("artifact_commitments", {})
            art_b = b.get("artifact_commitments", {})
            same_orig = float(
                bool(art_a.get("original_model_hash"))
                and art_a.get("original_model_hash") == art_b.get("original_model_hash")
            )
            seq_gap = 0.0
            ts_gap = 0.0
        else:
            same_day = float(str(a.get("timestamp", ""))[:10] == str(b.get("timestamp", ""))[:10])
            same_orig = float(a.get("original_model_hash") == b.get("original_model_hash"))
            seq_gap = float(abs(int(a.get("event_sequence", 0)) - int(b.get("event_sequence", 0))))
            ts_gap = float(abs(
                np.datetime64(str(a.get("timestamp", "2026-01-01T00:00:00"))[:19]).astype("datetime64[s]").astype(int)
                - np.datetime64(str(b.get("timestamp", "2026-01-01T00:00:00"))[:19]).astype("datetime64[s]").astype(int)
            ))
        return [same_method, same_outcome, same_client_commit, same_day, same_orig, seq_gap, ts_gap, float(len_diff)]

    results: dict[str, Any] = {"event_count": len(sequential_records)}
    for label, key, is_hardened in (
        ("protected_v2", "protected_v2", False),
        ("hardened_v21", "hardened_v21", True),
    ):
        X_list, y_list = [], []
        for r1, r2 in combinations(sequential_records, 2):
            X_list.append(_pair_features(r1[key], r2[key], is_hardened))
            y_list.append(int(r1["client_id"] == r2["client_id"]))
        X = np.asarray(X_list, dtype=float)
        y = np.asarray(y_list, dtype=int)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        clf_metrics: dict[str, Any] = {}
        for clf_name, make_clf in (
            ("logistic_regression", lambda: LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
            ("random_forest", lambda: RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=seed)),
        ):
            bal_accs, aucs = [], []
            for train_idx, test_idx in skf.split(X, y):
                clf = make_clf()
                clf.fit(X[train_idx], y[train_idx])
                preds = clf.predict(X[test_idx])
                probs = clf.predict_proba(X[test_idx])[:, 1]
                bal_accs.append(float(balanced_accuracy_score(y[test_idx], preds)))
                if len(set(y[test_idx].tolist())) == 2:
                    aucs.append(float(roc_auc_score(y[test_idx], probs)))
            clf_metrics[clf_name] = {
                "mean_balanced_accuracy": float(np.mean(bal_accs)),
                "std_balanced_accuracy": float(np.std(bal_accs, ddof=1)),
                "mean_roc_auc": float(np.mean(aucs)) if aucs else 0.5,
            }
        results[label] = {
            "total_pairs": int(len(y)),
            "positive_same_client_pairs": int(y.sum()),
            "classifiers": clf_metrics,
        }
    return results

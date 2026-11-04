import json
from pathlib import Path

import pytest

from attacks.certificate_composition import (
    load_auxiliary_registry,
    load_event_pairs,
    run_composition_experiment,
    summarize_rows,
)


def _write_certificate(path: Path, certificate: dict) -> None:
    path.write_text(json.dumps(certificate), encoding="utf-8")


def _make_pair_directories(root: Path, count: int = 3) -> tuple[Path, Path]:
    baseline_dir = root / "baseline"
    protected_dir = root / "protected"
    baseline_dir.mkdir()
    protected_dir.mkdir()
    for sequence in range(1, count + 1):
        identity = sequence - 1
        baseline = {
            "event_sequence": sequence,
            "event_id": f"baseline-{sequence}",
            "timestamp": f"2026-01-0{sequence}T00:00:00Z",
            "method": "federaser",
            "original_model_hash": "shared-original",
            "unlearned_model_hash": f"model-{sequence}",
            "deletion_request_hash": f"request-{sequence}",
            "client_id_hash": f"hash-{identity}",
            "verification_metrics": {
                "forget_client_id": identity,
                "forget_accuracy": 0.5 + identity / 10,
            },
        }
        protected = {
            "event_sequence": sequence,
            "event_id": f"opaque-{sequence}",
            "timestamp": f"2026-01-0{sequence}T00:00:00Z",
            "method": "federaser",
            "original_model_hash": "shared-original",
            "unlearned_model_hash": f"model-{sequence}",
            "deletion_request_hash": f"request-{sequence}",
            "client_commitment": f"commitment-{sequence}",
            "metric_commitments": {"forget_accuracy": f"metric-{sequence}"},
        }
        _write_certificate(
            baseline_dir / f"cert_event_{sequence}_client_{identity}.json",
            baseline,
        )
        _write_certificate(
            protected_dir / f"cert_event_{sequence}.json",
            protected,
        )
        _write_certificate(
            baseline_dir / f"cert_event_{sequence}_client_{identity}.json.hmac.json",
            {"event_sequence": sequence},
        )
    return baseline_dir, protected_dir


def test_load_pairs_ignores_hmac_sidecars_and_uses_payload_labels(tmp_path):
    baseline_dir, protected_dir = _make_pair_directories(tmp_path)
    pairs = load_event_pairs(baseline_dir, protected_dir, num_clients=3)
    assert len(pairs) == 3
    assert [pair.client_id for pair in pairs] == [0, 1, 2]


def test_load_pairs_rejects_mismatched_event_sequences(tmp_path):
    baseline_dir, protected_dir = _make_pair_directories(tmp_path)
    (protected_dir / "cert_event_3.json").unlink()
    with pytest.raises(ValueError, match="sequences must match"):
        load_event_pairs(baseline_dir, protected_dir, num_clients=3)


def test_auxiliary_registry_mapping_is_loaded_without_output_side_effects(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text(
        json.dumps({"event_1": {"event_sequence": 1, "client_id": 0}}),
        encoding="utf-8",
    )
    assert load_auxiliary_registry(path) == {1: 0}
    assert load_auxiliary_registry(tmp_path / "missing.json") == {}


def test_composition_results_have_random_controls_without_labels(tmp_path):
    baseline_dir, protected_dir = _make_pair_directories(tmp_path)
    pairs = load_event_pairs(baseline_dir, protected_dir, num_clients=3)
    identity, linkage, metadata = run_composition_experiment(
        pairs,
        num_clients=3,
        composition_sizes=[1, 2, 3],
        repetitions=5,
        seed=17,
        auxiliary_mapping={1: 0},
    )
    assert len(identity) == 5 * 3 * 7
    assert len(linkage) == 5 * 3
    assert all("client_id" not in row for row in identity)
    assert all("event_sequence" not in row for row in identity)
    baseline_rows = [
        row
        for row in identity
        if row["attacker"] == "certificate_only"
        and row["certificate_variant"] == "baseline"
    ]
    assert all(row["accuracy"] == 1.0 for row in baseline_rows)
    shuffled_rows = [
        row
        for row in identity
        if row["attacker"] == "shuffled_control"
        and row["certificate_variant"] == "baseline"
    ]
    assert any(row["accuracy"] < 1.0 for row in shuffled_rows)
    measured_linkage = [
        row for row in linkage if row["status"] == "MEASURED"
    ]
    assert measured_linkage
    assert all(row["accuracy"] == 1.0 for row in measured_linkage)
    assert metadata["metric_inference"]["baseline_direct_metric_exact_recovery_rate"] == 1.0
    assert metadata["metric_inference"]["baseline_certificates_with_direct_client_id"] == 3
    assert metadata["metric_inference"]["protected_metric_inference_status"] == "NOT_MEASURED"


def test_summary_includes_resampling_interval(tmp_path):
    baseline_dir, protected_dir = _make_pair_directories(tmp_path)
    pairs = load_event_pairs(baseline_dir, protected_dir, num_clients=3)
    identity, _, _ = run_composition_experiment(
        pairs,
        num_clients=3,
        composition_sizes=[2],
        repetitions=5,
        seed=1,
    )
    rows = summarize_rows(
        identity,
        ("composition_size_events", "attacker", "certificate_variant"),
        ("accuracy",),
    )
    assert rows
    assert all("accuracy_ci95_low" in row for row in rows)

from __future__ import annotations

from pathlib import Path

from scripts.benchmark_certificate_registry import (
    _run_repetition,
    _summarize,
    _synthetic_certificate,
)


def test_synthetic_certificate_has_valid_opening():
    from certificates.commitments import verify_complete_opening

    certificate, salt_hex, client_id, metrics = _synthetic_certificate(1, 1)

    result = verify_complete_opening(
        certificate,
        client_id=client_id,
        metrics=metrics,
        salt_hex=salt_hex,
    )

    assert result["valid"]


def test_registry_benchmark_repetition_verifies_and_records_storage(tmp_path: Path):
    row = _run_repetition(2, 1, tmp_path)

    assert row["event_count"] == 2
    assert row["registry_append_seconds"] >= 0
    assert row["registry_verification_seconds"] >= 0
    assert row["certificate_bytes"] > 0
    assert row["signature_sidecar_bytes"] > 0
    assert row["registry_bytes"] > 0
    assert row["checkpoint_bytes"] > 0
    assert (tmp_path / "events-2-1.jsonl").is_file()
    assert (tmp_path / "events-2-1.jsonl.checkpoint.json").is_file()


def test_benchmark_summary_reports_median_and_iqr():
    rows = [
        {"event_count": 1, "repeat": 1, "registry_append_seconds": 1.0},
        {"event_count": 1, "repeat": 2, "registry_append_seconds": 3.0},
    ]

    summary = _summarize(rows)

    assert summary[0]["repeat_count"] == 2
    assert summary[0]["registry_append_seconds_median"] == 2.0
    assert summary[0]["registry_append_seconds_q1"] == 1.5
    assert summary[0]["registry_append_seconds_q3"] == 2.5

from __future__ import annotations

import csv

import pytest

from scripts.summarize_mia_results import (
    METRICS,
    load_and_summarize,
    summarize_event_values,
)


def test_event_interval_is_student_t_and_descriptive():
    summary = summarize_event_values([0.4, 0.6])

    assert summary["n_event_rows"] == 2
    assert summary["mean"] == pytest.approx(0.5)
    assert summary["sample_sd"] == pytest.approx(2**0.5 / 10)
    assert summary["ci_low"] < 0.5 < summary["ci_high"]


def test_event_interval_rejects_nonfinite_values():
    with pytest.raises(ValueError, match="finite"):
        summarize_event_values([0.5, float("nan")])


def test_mia_summary_binds_input_and_declares_sample_unit(tmp_path):
    source = tmp_path / "mia.csv"
    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=METRICS)
        writer.writeheader()
        writer.writerow(
            {
                "accuracy": 0.4,
                "precision": 0.5,
                "recall": 0.3,
                "roc_auc": 0.45,
                "attack_advantage": 0.1,
            }
        )
        writer.writerow(
            {
                "accuracy": 0.6,
                "precision": 0.7,
                "recall": 0.5,
                "roc_auc": 0.55,
                "attack_advantage": 0.2,
            }
        )

    result = load_and_summarize(source)

    assert result["input_row_count"] == 2
    assert len(result["input_sha256"]) == 64
    assert result["sample_unit"] == "event row, not independent training seed"
    assert result["metrics"]["accuracy"]["mean"] == pytest.approx(0.5)

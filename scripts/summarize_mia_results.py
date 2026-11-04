#!/usr/bin/env python3
"""Summarize event-level membership-inference results without seed claims."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import scipy
from scipy.stats import t

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "logs"
    / "auditor_privacy_master"
    / "membership_inference.csv"
)
METRICS = ("accuracy", "precision", "recall", "roc_auc", "attack_advantage")


def summarize_event_values(
    values: Sequence[float], *, confidence_level: float = 0.95
) -> dict[str, float | int]:
    if len(values) < 2:
        raise ValueError("At least two event rows are required for an interval")
    if not 0.5 < confidence_level < 1:
        raise ValueError("confidence_level must be in (0.5, 1)")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("All metric values must be finite")
    mean = statistics.mean(values)
    sample_sd = statistics.stdev(values)
    margin = float(t.ppf((1 + confidence_level) / 2, df=len(values) - 1))
    margin *= sample_sd / math.sqrt(len(values))
    return {
        "n_event_rows": len(values),
        "mean": mean,
        "sample_sd": sample_sd,
        "ci_low": mean - margin,
        "ci_high": mean + margin,
        "confidence_level": confidence_level,
    }


def load_and_summarize(path: Path) -> dict[str, object]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        missing = set(METRICS) - set(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV is missing metric columns: {sorted(missing)}")
        rows = list(reader)
    if len(rows) < 2:
        raise ValueError("At least two event rows are required")
    summaries = {
        metric: summarize_event_values(
            [float(row[metric]) for row in rows]
        )
        for metric in METRICS
    }
    return {
        "input_sha256": digest,
        "input_row_count": len(rows),
        "sample_unit": "event row, not independent training seed",
        "metrics": summaries,
        "interpretation": (
            "Student-t intervals describe event-row variability for this "
            "fixed experiment. Events are not independent full-pipeline "
            "training seeds; no hypothesis test or population-level claim "
            "is made."
        ),
    }


def _unique_output_dir(parent: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = parent / stamp
    output.mkdir(parents=True, exist_ok=False)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "logs" / "statistical_analysis",
    )
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Input CSV does not exist: {args.input}")
    summary = load_and_summarize(args.input)
    output_dir = _unique_output_dir(args.output_root)
    summary["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    summary["input_path"] = str(args.input.resolve().relative_to(PROJECT_ROOT))
    summary["scipy_version"] = scipy.__version__
    output_path = output_dir / "mia_event_summary.json"
    output_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Event-level MIA summary: {output_path}")
    print(summary["interpretation"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

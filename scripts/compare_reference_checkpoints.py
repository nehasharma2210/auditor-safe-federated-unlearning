#!/usr/bin/env python3
"""Compare an existing unlearned checkpoint with its exact-retraining reference."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from certificates.certificate import hash_model_file
from certificates.independent_verifier import compare_model_checkpoints
from data.download import load_cifar10
from data.preprocess import get_test_transform


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure an existing model against a saved retraining reference."
    )
    parser.add_argument("--client-id", type=int, default=0)
    parser.add_argument(
        "--unlearned-model",
        type=Path,
        default=Path("models/saved/federaser_unlearned_client_0.pt"),
    )
    parser.add_argument(
        "--reference-model",
        type=Path,
        default=Path(
            "models/saved/retraining_reference/retrain_excluding_client_0.pt"
        ),
    )
    parser.add_argument(
        "--provenance-report",
        type=Path,
        default=Path("logs/retraining_reference/retrain_excluding_client_0.json"),
    )
    parser.add_argument(
        "--baseline-certificate",
        type=Path,
        default=Path("certificates/baseline/cert_event_1_client_0.json"),
    )
    args = parser.parse_args()
    if args.client_id < 0:
        parser.error("--client-id must be non-negative")

    def project_path(path: Path) -> Path:
        resolved = (PROJECT_ROOT / path).resolve()
        if not resolved.is_relative_to(PROJECT_ROOT.resolve()):
            raise ValueError(f"Project artifact path escapes the repository: {path}")
        return resolved

    config_path = PROJECT_ROOT / "config" / "config.yaml"
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    unlearned_path = project_path(args.unlearned_model)
    reference_path = project_path(args.reference_model)
    provenance_path = project_path(args.provenance_report)
    baseline_path = project_path(args.baseline_certificate)
    provenance = _read_json(provenance_path)
    baseline = _read_json(baseline_path)

    excluded_clients = provenance.get("excluded_clients")
    if excluded_clients != [args.client_id]:
        raise ValueError(
            "Retraining report does not identify exactly the requested excluded client"
        )
    reported_model_path = Path(provenance["model_path"])
    if project_path(reported_model_path) != reference_path:
        raise ValueError("Reference checkpoint path differs from its report")
    if (
        baseline.get("event_sequence") != 1
        or baseline.get("verification_metrics", {}).get("forget_client_id")
        != float(args.client_id)
    ):
        raise ValueError("Baseline certificate does not describe the requested client")

    data_dir = PROJECT_ROOT / config["data_dir"].removeprefix("./")
    test_dataset = load_cifar10(
        data_dir, train=False, transform=get_test_transform()
    )
    comparison = compare_model_checkpoints(
        unlearned_path,
        reference_path,
        test_dataset,
        batch_size=int(config["batch_size"]),
        num_classes=int(config["num_classes"]),
    )
    unlearned_model_hash = hash_model_file(unlearned_path)
    reference_model_hash = hash_model_file(reference_path)

    output = {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "client_id": args.client_id,
        "comparison_status": "MEASURED",
        "reference_consistency_status": "INCONCLUSIVE",
        "inconclusive_reason": (
            "No independent multi-seed calibration or authenticated training "
            "provenance is available."
        ),
        "comparison": comparison.__dict__,
        "artifact_binding": {
            "unlearned_model_matches_baseline_certificate": (
                unlearned_model_hash == baseline.get("unlearned_model_hash")
            ),
            "reference_model_hash": reference_model_hash,
            "reference_model_bound_in_baseline_certificate": (
                reference_model_hash == baseline.get("retrain_model_hash")
            ),
            "baseline_retrain_model_hash": baseline.get("retrain_model_hash"),
        },
        "reference_provenance": {
            "report": str(provenance_path.relative_to(PROJECT_ROOT)),
            "report_excluded_clients": excluded_clients,
            "report_num_rounds": provenance.get("num_rounds"),
            "report_final_global_accuracy": provenance.get(
                "final_global_accuracy"
            ),
            "report_training_time_seconds": provenance.get(
                "training_time_seconds"
            ),
            "authenticated": False,
            "limitation": (
                "The report states that the target client was excluded, but the "
                "training process is not independently attested."
            ),
        },
    }

    report_path = (
        PROJECT_ROOT
        / "logs"
        / "research_runs"
        / (
            f"{dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
            f"_reference_client_{args.client_id}.json"
        )
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(f"Reference comparison report: {report_path}")
    print("No model training was launched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

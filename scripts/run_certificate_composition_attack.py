#!/usr/bin/env python3
"""Run certificate-only, metadata-only, and auxiliary composition checks."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from attacks.certificate_composition import (
    load_auxiliary_registry,
    load_event_pairs,
    run_composition_experiment,
    summarize_rows,
)

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "composition_attack.yaml"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty results file: {path.name}")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _plot_results(
    output_dir: Path,
    identity_summary: list[dict[str, Any]],
    linkage_summary: list[dict[str, Any]],
) -> None:
    fig, axis = plt.subplots(figsize=(8, 5))
    identity_series = (
        ("certificate_only", "baseline", "Baseline certificate-only"),
        ("certificate_only", "protected", "Protected certificate-only (random guess)"),
        ("auxiliary_registry", "protected", "Protected + local registry auxiliary"),
        ("shuffled_control", "baseline", "Shuffled baseline control"),
        ("random_control", "protected", "Random protected control"),
    )
    for attacker, variant, label in identity_series:
        rows = [
            row
            for row in identity_summary
            if row["attacker"] == attacker and row["certificate_variant"] == variant
        ]
        rows.sort(key=lambda row: row["composition_size_events"])
        if rows:
            axis.plot(
                [row["composition_size_events"] for row in rows],
                [row["accuracy_mean"] for row in rows],
                marker="o",
                label=label,
            )
    axis.set(
        xlabel="Composition size (distinct event records)",
        ylabel="Client identity accuracy",
        ylim=(-0.03, 1.03),
        title="Identity recovery by certificate access model",
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / "identity_recovery.png", dpi=180)
    plt.close(fig)

    rows = sorted(
        (
            row
            for row in linkage_summary
            if row["attacker"] == "metadata_only" and row.get("accuracy_mean") is not None
        ),
        key=lambda row: row["composition_size_events"],
    )
    fig, axis = plt.subplots(figsize=(7, 4.5))
    if rows:
        x = [row["composition_size_events"] for row in rows]
        axis.plot(x, [row["accuracy_mean"] for row in rows], marker="o", label="Metadata linkage")
        axis.plot(
            x,
            [row["random_control_accuracy_mean"] for row in rows],
            marker="x",
            linestyle="--",
            label="Random assignment control",
        )
        axis.plot(
            x,
            [row["shuffled_control_accuracy_mean"] for row in rows],
            marker="s",
            linestyle=":",
            label="Shuffled-label control",
        )
    axis.set(
        xlabel="Composition size (distinct event pairs)",
        ylabel="One-to-one linkage accuracy",
        ylim=(-0.03, 1.03),
        title="Cross-format metadata linkage",
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / "metadata_linkage.png", dpi=180)
    plt.close(fig)


def _write_report(
    path: Path,
    metadata: dict[str, Any],
    identity_summary: list[dict[str, Any]],
    linkage_summary: list[dict[str, Any]],
) -> None:
    identity_rows = [
        row
        for row in identity_summary
        if row["attacker"] in {"certificate_only", "auxiliary_registry"}
    ]
    lines = [
        "# Multi-event certificate composition experiment",
        "",
        "## Protocol",
        "",
        f"- Paired baseline/protected event records: {metadata['event_count']}.",
        f"- Baseline payloads with an explicit client-ID metric: {metadata['metric_inference']['baseline_certificates_with_direct_client_id']} of {metadata['metric_inference']['baseline_certificate_count']}. HMAC sidecars are excluded.",
        f"- Distinct-client label domain: {metadata['num_clients']}.",
        f"- Sampling repetitions per size: {metadata['repetitions']}.",
        f"- Composition sizes: {', '.join(map(str, metadata['composition_sizes_events']))} distinct event records.",
        "- Certificate-only inputs are parsed from JSON payloads; filenames and HMAC sidecars are excluded.",
        "- Baseline identity predictions use a public `forget_client_id` metric, falling back to enumeration of the documented SHA-256 client hash.",
        "- Protected-certificate-only predictions use a uniform random guess because the public certificate contains no identity or salt.",
        "- The metadata-only attacker ranks baseline/protected event pairs using fields visible in both payloads; event IDs themselves are not assumed equal.",
        "- The auxiliary attacker is given only the local legacy registry's event-sequence/client mapping.",
        "",
        "The 95% intervals in the summary tables are empirical percentiles across repeated random event-subset/guess draws from this fixed artifact corpus. They quantify resampling/guess variability; they are not independent-training-seed confidence intervals and do not support generalization beyond these records.",
        "",
        "## Client identity recovery",
        "",
        "| k events | Attacker | Variant | Accuracy (mean) | SD | 95% resampling interval | Precision | Recall | F1 | ROC-AUC |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in identity_rows:
        def display(field: str) -> str:
            value = row.get(field)
            return "NA" if value is None else f"{value:.4f}"

        lines.append(
            f"| {row['composition_size_events']} | {row['attacker']} | "
            f"{row['certificate_variant']} | {display('accuracy_mean')} | "
            f"{display('accuracy_std')} | [{display('accuracy_ci95_low')}, "
            f"{display('accuracy_ci95_high')}] | {display('precision_mean')} | "
            f"{display('recall_mean')} | {display('f1_mean')} | {display('roc_auc_mean')} |"
        )
    lines.extend(
        [
            "",
            "The baseline result is a direct disclosure measurement, not a learned attack. An exact identity field in an individual certificate leaves no additional recovery gain to attribute to composition. Protected-only identity recovery is not inferred from commitments; its random-guess results are a negative control.",
            "",
            "## Metadata-only event linkage",
            "",
            "| k event pairs | Status | Link accuracy | Precision | Recall | F1 | ROC-AUC | Random control | Shuffled control |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in linkage_summary:
        if row["attacker"] != "metadata_only":
            continue
        def display_link(field: str) -> str:
            value = row.get(field)
            return "NA" if value is None else f"{value:.4f}"

        lines.append(
            f"| {row['composition_size_events']} | {row['status']} | "
            f"{display_link('accuracy_mean')} | {display_link('precision_mean')} | "
            f"{display_link('recall_mean')} | {display_link('f1_mean')} | "
            f"{display_link('roc_auc_mean')} | "
            f"{display_link('random_control_accuracy_mean')} | "
            f"{display_link('shuffled_control_accuracy_mean')} |"
        )
    metric = metadata["metric_inference"]
    lines.extend(
        [
            "",
            "## Metric inference",
            "",
            f"- Baseline raw metric fields directly expose {metric['baseline_direct_metric_values']} event/metric values; extracting them exactly gives MAE 0 and exact recovery rate 1.0. All {metric['baseline_certificates_with_direct_client_id']} of {metric['baseline_certificate_count']} baseline payloads directly expose a client-ID metric. This is direct disclosure, not inference.",
            "- Protected metric inference is `NOT_MEASURED`: no salt, opening material, or privileged model access was used. The output contains commitments but no raw metric predictions.",
            "",
            "## Auxiliary-information case",
            "",
            f"The local auxiliary registry contains {metadata['auxiliary_registry_entries']} event-sequence/client mapping(s). Its results apply only to those mapped events; the mapping itself is not treated as generally public.",
            "",
            "## Interpretation and limitations",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in metadata["limitations"])
    lines.extend(
        [
            "- No repeated events for the same client are present, so same-client linkage across repeated unlearning events cannot be evaluated.",
            "- The observed baseline direct identity field is already visible at k=1. These measurements do not show a new multi-event inference capability beyond that direct disclosure.",
            "- A high cross-format linkage score links a baseline certificate to its protected counterpart; it is not evidence that multiple protected certificates reveal a client's identity.",
            "- No private key, commitment salt, model weight, or raw client partition is used or written by this experiment.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--repetitions", type=int)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    baseline_dir = PROJECT_ROOT / config["baseline_certificate_dir"]
    protected_dir = PROJECT_ROOT / config["protected_certificate_dir"]
    auxiliary_path_text = config.get("auxiliary_registry")
    auxiliary_path = (
        PROJECT_ROOT / auxiliary_path_text if auxiliary_path_text else None
    )
    pairs = load_event_pairs(
        baseline_dir,
        protected_dir,
        int(config["num_clients"]),
    )
    auxiliary = load_auxiliary_registry(auxiliary_path)
    seed = int(args.seed if args.seed is not None else config["seed"])
    repetitions = int(
        args.repetitions if args.repetitions is not None else config["repetitions"]
    )
    identity_rows, linkage_rows, metadata = run_composition_experiment(
        pairs,
        num_clients=int(config["num_clients"]),
        composition_sizes=config["composition_sizes"],
        repetitions=repetitions,
        seed=seed,
        auxiliary_mapping=auxiliary,
    )
    metadata["config_path"] = str(config_path.relative_to(PROJECT_ROOT))
    metadata["auxiliary_registry_path"] = (
        str(auxiliary_path.relative_to(PROJECT_ROOT))
        if auxiliary_path and auxiliary_path.is_file()
        else None
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else PROJECT_ROOT / config["output_root"] / timestamp
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    identity_summary = summarize_rows(
        identity_rows,
        ("composition_size_events", "attacker", "certificate_variant"),
        ("accuracy", "precision", "recall", "f1", "roc_auc"),
    )
    linkage_summary = summarize_rows(
        linkage_rows,
        ("composition_size_events", "attacker", "status"),
        (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "random_control_accuracy",
            "shuffled_control_accuracy",
            "shuffled_control_roc_auc",
        ),
    )
    _write_csv(output_dir / "identity_trial_results.csv", identity_rows)
    _write_csv(output_dir / "metadata_linkage_trial_results.csv", linkage_rows)
    _write_csv(output_dir / "identity_summary.csv", identity_summary)
    _write_csv(output_dir / "metadata_linkage_summary.csv", linkage_summary)
    _write_json(
        output_dir / "summary.json",
        {
            "metadata": metadata,
            "identity_summary": identity_summary,
            "metadata_linkage_summary": linkage_summary,
        },
    )
    _write_json(
        output_dir / "run_manifest.json",
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "repetitions": repetitions,
            "composition_sizes_events": metadata["composition_sizes_events"],
            "paired_event_count": metadata["event_count"],
            "auxiliary_registry_entries": metadata["auxiliary_registry_entries"],
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
    )
    _plot_results(output_dir, identity_summary, linkage_summary)
    _write_report(
        output_dir / "interpretation_report.md",
        metadata,
        identity_summary,
        linkage_summary,
    )
    print(f"Composition experiment outputs: {output_dir}")
    print(f"Paired event records: {metadata['event_count']}")
    print(f"Repetitions per size: {repetitions}")
    print("Private mappings, salts, and client labels were not written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

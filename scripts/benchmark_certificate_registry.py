#!/usr/bin/env python3
"""Benchmark synthetic certificate and signed-registry operations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cryptography

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from certificates.authentication import (
    canonical_json_bytes,
    create_signature_record,
    verify_signature_record,
)
from certificates.commitments import (
    _metric_commitment,
    commit_client_id,
    verify_complete_opening,
)
from certificates.registry_integrity import (
    append_registry_event,
    create_registry_checkpoint,
    verify_registry_checkpoint,
    verify_registry_log,
)
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

DEFAULT_EVENT_COUNTS = (1, 10, 50, 100)
DEFAULT_REPEATS = 5
RAW_FIELDS = (
    "event_count",
    "repeat",
    "certificate_generation_seconds",
    "signature_generation_seconds",
    "signature_verification_seconds",
    "commitment_verification_seconds",
    "registry_append_seconds",
    "registry_verification_seconds",
    "checkpoint_creation_seconds",
    "checkpoint_verification_seconds",
    "certificate_bytes",
    "registry_bytes",
    "checkpoint_bytes",
    "signature_sidecar_bytes",
    "current_python_traced_bytes",
    "peak_python_traced_bytes",
)


def _synthetic_certificate(
    repeat: int, sequence: int
) -> tuple[dict[str, Any], str, int, dict[str, float]]:
    salt = hashlib.sha256(f"benchmark-salt-{repeat}-{sequence}".encode()).digest()
    salt_hex = salt.hex()
    client_id = sequence % 10
    metrics = {"synthetic_utility": 0.5 + (sequence % 11) / 100.0}
    event_id = hashlib.sha256(
        f"synthetic-event-{repeat}-{sequence}".encode()
    ).hexdigest()[:32]
    certificate = {
        "schema_version": "2.0-protected",
        "event_id": event_id,
        "event_sequence": sequence,
        "timestamp": (
            datetime(2026, 1, 1, tzinfo=timezone.utc)
            + timedelta(seconds=sequence)
        ).isoformat(),
        "method": "synthetic-benchmark",
        "model_version": "synthetic-v1",
        "verification_outcome": "PASS",
        "original_model_hash": hashlib.sha256(
            f"original-{repeat}-{sequence}".encode()
        ).hexdigest(),
        "unlearned_model_hash": hashlib.sha256(
            f"unlearned-{repeat}-{sequence}".encode()
        ).hexdigest(),
        "client_commitment": commit_client_id(client_id, salt),
        "metric_commitments": {
            name: _metric_commitment(name, value, salt_hex)
            for name, value in metrics.items()
        },
    }
    return certificate, salt_hex, client_id, metrics


def _preflight() -> None:
    certificate, salt_hex, client_id, metrics = _synthetic_certificate(0, 1)
    key = Ed25519PrivateKey.generate()
    signature = create_signature_record(certificate, key)
    verify_signature_record(certificate, signature, key.public_key())
    opening = verify_complete_opening(
        certificate,
        client_id=client_id,
        metrics=metrics,
        salt_hex=salt_hex,
    )
    if not opening["valid"]:
        raise RuntimeError("Synthetic commitment correctness preflight failed")

    with tempfile.TemporaryDirectory(prefix="registry-benchmark-preflight-") as temp:
        log_path = Path(temp) / "events.jsonl"
        append_registry_event(log_path, certificate, key)
        state = verify_registry_log(
            log_path,
            key.public_key(),
            checkpoint_path=Path(f"{log_path}.checkpoint.json"),
            certificates_by_id={certificate["event_id"]: certificate},
        )
        if not state["valid"]:
            raise RuntimeError("Synthetic registry correctness preflight failed")


def _run_repetition(
    event_count: int,
    repeat: int,
    work_dir: Path,
) -> dict[str, Any]:
    key = Ed25519PrivateKey.generate()
    certificates: list[dict[str, Any]] = []
    signatures: list[dict[str, Any]] = []
    openings: list[tuple[str, int, dict[str, float]]] = []

    tracemalloc.start()
    start = time.perf_counter()
    for sequence in range(1, event_count + 1):
        certificate, salt_hex, client_id, metrics = _synthetic_certificate(
            repeat, sequence
        )
        certificates.append(certificate)
        openings.append((salt_hex, client_id, metrics))
    certificate_generation_seconds = time.perf_counter() - start

    start = time.perf_counter()
    for certificate in certificates:
        signatures.append(create_signature_record(certificate, key))
    signature_generation_seconds = time.perf_counter() - start

    start = time.perf_counter()
    for certificate, signature in zip(certificates, signatures):
        verify_signature_record(certificate, signature, key.public_key())
    signature_verification_seconds = time.perf_counter() - start

    start = time.perf_counter()
    for certificate, (salt_hex, client_id, metrics) in zip(
        certificates, openings
    ):
        result = verify_complete_opening(
            certificate,
            client_id=client_id,
            metrics=metrics,
            salt_hex=salt_hex,
        )
        if not result["valid"]:
            raise RuntimeError("Synthetic commitment verification failed")
    commitment_verification_seconds = time.perf_counter() - start

    log_path = work_dir / f"events-{event_count}-{repeat}.jsonl"
    checkpoint_path = Path(f"{log_path}.checkpoint.json")
    start = time.perf_counter()
    for certificate in certificates:
        append_registry_event(
            log_path,
            certificate,
            key,
            checkpoint_path=checkpoint_path,
        )
    registry_append_seconds = time.perf_counter() - start

    certificate_map = {
        certificate["event_id"]: certificate for certificate in certificates
    }
    start = time.perf_counter()
    state = verify_registry_log(
        log_path,
        key.public_key(),
        checkpoint_path=checkpoint_path,
        certificates_by_id=certificate_map,
    )
    registry_verification_seconds = time.perf_counter() - start
    if state["event_count"] != event_count:
        raise RuntimeError("Synthetic registry event count is incorrect")

    start = time.perf_counter()
    checkpoint = create_registry_checkpoint(log_path, key)
    checkpoint_creation_seconds = time.perf_counter() - start
    checkpoint_path.write_text(
        json.dumps(checkpoint, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    start = time.perf_counter()
    verified_checkpoint = verify_registry_checkpoint(checkpoint_path, key.public_key())
    checkpoint_verification_seconds = time.perf_counter() - start
    if verified_checkpoint["entry_count"] != event_count:
        raise RuntimeError("Synthetic checkpoint event count is incorrect")

    current_memory, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    registry_bytes = log_path.stat().st_size
    certificate_bytes = sum(len(canonical_json_bytes(item)) for item in certificates)
    signature_sidecar_bytes = sum(
        len(canonical_json_bytes(item)) for item in signatures
    )
    checkpoint_bytes = checkpoint_path.stat().st_size

    return {
        "event_count": event_count,
        "repeat": repeat,
        "certificate_generation_seconds": certificate_generation_seconds,
        "signature_generation_seconds": signature_generation_seconds,
        "signature_verification_seconds": signature_verification_seconds,
        "commitment_verification_seconds": commitment_verification_seconds,
        "registry_append_seconds": registry_append_seconds,
        "registry_verification_seconds": registry_verification_seconds,
        "checkpoint_creation_seconds": checkpoint_creation_seconds,
        "checkpoint_verification_seconds": checkpoint_verification_seconds,
        "certificate_bytes": certificate_bytes,
        "registry_bytes": registry_bytes,
        "checkpoint_bytes": checkpoint_bytes,
        "signature_sidecar_bytes": signature_sidecar_bytes,
        "current_python_traced_bytes": current_memory,
        "peak_python_traced_bytes": peak_memory,
    }


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    measurements = [
        key
        for key in rows[0]
        if key.endswith("_seconds")
        or key.endswith("_bytes")
    ]
    summaries: list[dict[str, Any]] = []
    for event_count in sorted({int(row["event_count"]) for row in rows}):
        matching = [row for row in rows if row["event_count"] == event_count]
        summary: dict[str, Any] = {
            "event_count": event_count,
            "repeat_count": len(matching),
        }
        for measurement in measurements:
            values = [float(row[measurement]) for row in matching]
            quartiles = statistics.quantiles(values, n=4, method="inclusive")
            summary[f"{measurement}_median"] = statistics.median(values)
            summary[f"{measurement}_q1"] = quartiles[0]
            summary[f"{measurement}_q3"] = quartiles[2]
            summary[f"{measurement}_mean"] = statistics.mean(values)
            summary[f"{measurement}_stdev"] = (
                statistics.stdev(values) if len(values) > 1 else 0.0
            )
        summaries.append(summary)
    return summaries


def _write_plots(summary: list[dict[str, Any]], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    event_counts = [row["event_count"] for row in summary]
    timing_metrics = (
        ("signature_generation_seconds", "Signature generation / all events"),
        ("signature_verification_seconds", "Signature verification / all events"),
        ("commitment_verification_seconds", "Commitment verification / all events"),
        ("registry_append_seconds", "Registry append / all events"),
        ("registry_verification_seconds", "Registry verification / all events"),
        ("checkpoint_verification_seconds", "Checkpoint verification"),
    )
    figure, axis = plt.subplots(figsize=(9, 5))
    for metric, label in timing_metrics:
        axis.plot(
            event_counts,
            [row[f"{metric}_median"] for row in summary],
            marker="o",
            label=label,
        )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Synthetic registry event count")
    axis.set_ylabel("Median elapsed seconds (log scale)")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "timings.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        event_counts,
        [row["certificate_bytes_median"] for row in summary],
        marker="o",
        label="Certificates",
    )
    axis.plot(
        event_counts,
        [row["registry_bytes_median"] for row in summary],
        marker="o",
        label="Signed registry",
    )
    axis.plot(
        event_counts,
        [row["checkpoint_bytes_median"] for row in summary],
        marker="o",
        label="Checkpoint",
    )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Synthetic registry event count")
    axis.set_ylabel("Median storage bytes (log scale)")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "storage.png", dpi=160)
    plt.close(figure)


def _write_report(summary: list[dict[str, Any]], output_dir: Path, repeats: int) -> None:
    rows = []
    for item in summary:
        rows.append(
            "| {event_count} | {repeat_count} | {append:.6f} [{append_q1:.6f}, {append_q3:.6f}] | "
            "{verify:.6f} [{verify_q1:.6f}, {verify_q3:.6f}] | "
            "{certificate_bytes:.0f} | {sidecar_bytes:.0f} | {registry_bytes:.0f} |".format(
                event_count=item["event_count"],
                repeat_count=item["repeat_count"],
                append=item["registry_append_seconds_median"],
                append_q1=item["registry_append_seconds_q1"],
                append_q3=item["registry_append_seconds_q3"],
                verify=item["registry_verification_seconds_median"],
                verify_q1=item["registry_verification_seconds_q1"],
                verify_q3=item["registry_verification_seconds_q3"],
                certificate_bytes=item["certificate_bytes_median"],
                sidecar_bytes=item["signature_sidecar_bytes_median"],
                registry_bytes=item["registry_bytes_median"],
            )
        )
    report = f"""# Synthetic certificate and registry benchmark

## Protocol

- Synthetic signed certificate records; no training data, client assignments,
  production keys, salts, or historical certificates are used.
- Event counts: {', '.join(str(row['event_count']) for row in summary)}.
- Independent synthetic registry constructions per size: {repeats}.
- Each timed run verifies certificate signatures and commitment openings,
  appends every event, verifies the full log against certificates and its
  signed checkpoint, and separately creates/verifies the checkpoint.
- Reported dispersion is the interquartile range across benchmark repetitions;
  this is a systems benchmark, not a population-level statistical experiment.

## Median results

| Events | Repeats | Append total, median [Q1, Q3] (s) | Verify chain, median [Q1, Q3] (s) | Certificate bytes | Signature-sidecar bytes | Registry bytes |
|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

`timings.png` and `storage.png` visualize the measured medians. These synthetic
microbenchmarks describe this machine and implementation only. They are not
model-training performance, a production workload, or a claim of scalability
beyond the tested sizes.
"""
    (output_dir / "interpretation_report.md").write_text(report, encoding="utf-8")


def _unique_output_dir(parent: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = parent / stamp
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--event-counts",
        type=int,
        nargs="+",
        default=list(DEFAULT_EVENT_COUNTS),
    )
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "logs" / "certificate_registry_benchmarks",
    )
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2 to measure dispersion")
    if not args.event_counts or any(count < 1 for count in args.event_counts):
        parser.error("event counts must be positive integers")
    if len(set(args.event_counts)) != len(args.event_counts):
        parser.error("event counts must not contain duplicates")

    started_at = datetime.now(timezone.utc)
    _preflight()
    preflight_seconds = (datetime.now(timezone.utc) - started_at).total_seconds()
    output_dir = _unique_output_dir(args.output_root)
    completed_at_start = datetime.now(timezone.utc)
    config = {
        "benchmark": "synthetic_certificate_registry",
        "event_counts": sorted(args.event_counts),
        "repeats": args.repeats,
        "timing_unit": "seconds",
        "synthetic_only": True,
    }
    _write_json(output_dir / "config.json", config)
    manifest = {
        **config,
        "status": "RUNNING",
        "started_at_utc": started_at.isoformat(),
        "correctness_preflight": "PASS",
        "correctness_preflight_seconds": preflight_seconds,
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "cryptography_version": cryptography.__version__,
    }
    manifest_path = output_dir / "run_manifest.json"
    _write_json(manifest_path, manifest)

    rows: list[dict[str, Any]] = []
    raw_path = output_dir / "benchmark_results.csv"
    current_event_count: int | None = None
    current_repeat: int | None = None
    try:
        with tempfile.TemporaryDirectory(
            prefix="b-", dir=output_dir
        ) as temporary_root, raw_path.open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            work_dir = Path(temporary_root)
            writer = csv.DictWriter(stream, fieldnames=RAW_FIELDS)
            writer.writeheader()
            for event_count in sorted(args.event_counts):
                current_event_count = event_count
                for repeat in range(1, args.repeats + 1):
                    current_repeat = repeat
                    row = _run_repetition(event_count, repeat, work_dir)
                    rows.append(row)
                    writer.writerow(row)
                    stream.flush()
                    print(
                        f"events={event_count} repeat={repeat}/{args.repeats} "
                        f"append={row['registry_append_seconds']:.4f}s "
                        f"verify={row['registry_verification_seconds']:.4f}s",
                        flush=True,
                    )
    except Exception as error:
        failed_at = datetime.now(timezone.utc)
        failure = {
            "status": "FAILED",
            "failed_at_utc": failed_at.isoformat(),
            "event_count": current_event_count,
            "repeat": current_repeat,
            "completed_repetitions": len(rows),
            "exception_type": type(error).__name__,
            "exception": str(error),
            "partial_results": raw_path.name,
        }
        _write_json(output_dir / "failure.json", failure)
        manifest.update(
            {
                "status": "FAILED",
                "completed_at_utc": failed_at.isoformat(),
                "completed_repetitions": len(rows),
                "failure": failure,
            }
        )
        _write_json(manifest_path, manifest)
        raise

    summary = _summarize(rows)
    _write_json(output_dir / "summary.json", summary)
    with (output_dir / "summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    _write_plots(summary, output_dir)
    _write_report(summary, output_dir, args.repeats)
    manifest.update(
        {
            "status": "COMPLETE",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "repetition_count": len(rows),
            "peak_python_traced_bytes_max": max(
                int(row["peak_python_traced_bytes"]) for row in rows
            ),
            "raw_results": raw_path.name,
            "summary": "summary.json",
            "plots": ["timings.png", "storage.png"],
        }
    )
    _write_json(manifest_path, manifest)
    print(f"Output: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

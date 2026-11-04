"""
scripts/run_ten_event_privacy_study.py

Create up to 10 REAL, distinct FedEraser deletion events (one per client),
generate baseline + protected certificates, then run the master privacy
evaluation.

Run from the repository root:
    python scripts/run_ten_event_privacy_study.py

The existing certified event for client 0 is preserved. Remaining clients
are processed using the repository's existing request_deletion_federaser.py
and generate_certificates.py pipelines. Existing artifacts that must be
replaced are backed up before each new run.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
CONFIG_PATH = ROOT / "config" / "config.yaml"


def run_command(command: list[str], description: str) -> None:
    print("\n" + "=" * 76)
    print(description)
    print("COMMAND:", " ".join(f'"{x}"' if " " in x else x for x in command))
    print("=" * 76)
    completed = subprocess.run(command, cwd=ROOT)
    if completed.returncode != 0:
        raise RuntimeError(
            f"{description} failed with exit code {completed.returncode}. "
            "Fix the reported error before continuing."
        )


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def certified_clients(baseline_dir: Path) -> set[int]:
    found: set[int] = set()
    pattern = re.compile(r"cert_event_\d+_client_(\d+)\.json$")
    if baseline_dir.exists():
        for path in baseline_dir.glob("cert_event_*_client_*.json"):
            match = pattern.match(path.name)
            if match:
                found.add(int(match.group(1)))
    return found


def backup_if_present(paths: list[Path], backup_dir: Path) -> None:
    for path in paths:
        if path.exists() and path.is_file():
            destination = backup_dir / path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            print(f"Backed up: {path.relative_to(ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate up to 10 real FedEraser deletion events and evaluate privacy."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="Project YAML config (default: config/config.yaml).",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=10,
        help="Target total distinct events, including already certified events (default: 10).",
    )
    parser.add_argument(
        "--no-master-evaluation",
        action="store_true",
        help="Generate deletion events and certificates but do not run the master evaluator.",
    )
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    num_clients = int(cfg["num_clients"])
    if args.max_events < 1 or args.max_events > num_clients:
        raise ValueError(
            f"--max-events must be between 1 and num_clients ({num_clients})."
        )

    model_dir = ROOT / cfg["model_save_dir"]
    request_dir = ROOT / cfg["deletion_request_dir"]
    log_dir = ROOT / cfg["unlearning_log_dir"]
    baseline_dir = ROOT / "certificates" / "baseline"
    protected_dir = ROOT / "certificates" / "protected"

    original_model = model_dir / "global_model_final.pt"
    historical_updates = ROOT / cfg["historical_updates_path"]
    required = [
        original_model,
        historical_updates,
        ROOT / cfg["partition_dir"],
        SCRIPTS / "request_deletion_federaser.py",
        SCRIPTS / "generate_certificates.py",
        SCRIPTS / "run_all_auditor_experiments.py",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required project inputs are missing:\n  - " + "\n  - ".join(missing)
            + "\nRun the federated training-with-history pipeline first."
        )

    already_certified = certified_clients(baseline_dir)
    print("\nAlready certified client IDs:", sorted(already_certified))
    print("Target number of distinct events:", args.max_events)

    # Process clients without an existing baseline certificate. Client 0's
    # existing event is retained; clients are not duplicated just to reach 10.
    pending_clients = [
        cid for cid in range(num_clients)
        if cid not in already_certified
    ][: max(0, args.max_events - len(already_certified))]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = ROOT / "logs" / "ten_event_backups" / timestamp
    backup_dir.mkdir(parents=True, exist_ok=True)

    for index, client_id in enumerate(pending_clients, start=1):
        print("\n" + "#" * 76)
        print(f"GENERATING REAL DELETION EVENT FOR CLIENT {client_id}")
        print("#" * 76)

        # The repository's deletion script writes fixed per-client paths.
        # Preserve any pre-existing run artifacts before it replaces them.
        paths_to_backup = [
            model_dir / f"federaser_unlearned_client_{client_id}.pt",
            log_dir / f"federaser_report_client_{client_id}.json",
            request_dir / f"deletion_client_{client_id}.json",
        ]
        backup_if_present(paths_to_backup, backup_dir)

        run_command(
            [
                sys.executable,
                str(SCRIPTS / "request_deletion_federaser.py"),
                "--client_id",
                str(client_id),
                "--config",
                str(config_path),
            ],
            f"FedEraser unlearning for client {client_id}",
        )

        # Fail early if the underlying pipeline did not create its artifacts.
        expected = [
            model_dir / f"federaser_unlearned_client_{client_id}.pt",
            log_dir / f"federaser_report_client_{client_id}.json",
            request_dir / f"deletion_client_{client_id}.json",
        ]
        missing_after = [str(p) for p in expected if not p.exists()]
        if missing_after:
            raise RuntimeError(
                f"Client {client_id} pipeline completed without creating:\n  - "
                + "\n  - ".join(missing_after)
            )

        report = load_json(expected[1])
        report_client = report.get("forget_client_id")
        nested_client = report.get("federaser", {}).get("forget_client_id")
        if report_client != client_id or nested_client != client_id:
            raise RuntimeError(
                f"Client ID mismatch in report for client {client_id}: "
                f"top-level={report_client}, nested={nested_client}"
            )
        print(f"Validated real FedEraser report for client {client_id}.")

    # Generate certificates only for newly processed clients. Existing event
    # certificates are left untouched. The issuer registry assigns sequences
    # and opaque protected event IDs.
    if pending_clients:
        cert_command = [
            sys.executable,
            str(SCRIPTS / "generate_certificates.py"),
            "--client_ids",
            *[str(cid) for cid in pending_clients],
        ]
        run_command(cert_command, "Generating baseline and protected certificates")

    # Confirm each newly requested event has a baseline certificate.
    after_certification = certified_clients(baseline_dir)
    missing_cert_clients = [
        cid for cid in pending_clients if cid not in after_certification
    ]
    if missing_cert_clients:
        raise RuntimeError(
            "Certificate generation did not create baseline certificates for "
            f"clients: {missing_cert_clients}"
        )

    print("\n" + "=" * 76)
    print("EVENT GENERATION SUMMARY")
    print("=" * 76)
    print("Certified client IDs:", sorted(after_certification))
    print("Distinct certified clients:", len(after_certification))
    print("Backup directory:", backup_dir.relative_to(ROOT))

    if len(after_certification) < args.max_events:
        print(
            "\nWARNING: Fewer events than requested are certified. "
            "Check the configured number of clients and existing certificates."
        )

    if not args.no_master_evaluation:
        run_command(
            [
                sys.executable,
                str(SCRIPTS / "run_all_auditor_experiments.py"),
            ],
            "Running the master auditor privacy evaluation",
        )

        results_path = ROOT / "logs" / "auditor_privacy_master" / "master_results.json"
        if not results_path.exists():
            raise RuntimeError(f"Master results file was not created: {results_path}")

        results = load_json(results_path)
        print("\n" + "=" * 76)
        print("FINAL MASTER EVALUATION SUMMARY")
        print("=" * 76)
        print("Events found:", results.get("event_count"))
        print("Event sequences:", results.get("event_sequences"))
        print(
            "Composition counts evaluated:",
            [
                row.get("n_events")
                for row in results.get("certificate_only", {}).get(
                    "certificate_only_composition_inventory", []
                )
            ],
        )
        print("Full results:", results_path)

    print("\nDONE. No synthetic or duplicate deletion events were created.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

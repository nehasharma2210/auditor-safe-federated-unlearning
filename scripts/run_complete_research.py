#!/usr/bin/env python3
"""Run safe research checks and record a non-overwriting execution manifest."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import hmac
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from certificates.authentication import verify_certificate_file
from certificates.commitments import verify_complete_opening
from certificates.registry_integrity import verify_registry_log


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _run(command: list[str], cwd: Path, log_path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        command, cwd=cwd, text=True, capture_output=True, check=False
    )
    log_path.write_text(
        completed.stdout + completed.stderr, encoding="utf-8", errors="replace"
    )
    return {
        "status": "COMPLETE" if completed.returncode == 0 else "FAILED",
        "return_code": completed.returncode,
        "command": command,
        "log": str(log_path.relative_to(PROJECT_ROOT)),
    }


def _verify_ed25519_snapshots() -> dict[str, Any]:
    signature_dir = PROJECT_ROOT / "certificates" / "signatures"
    public_key = PROJECT_ROOT / "certificates" / "public" / "ed25519_public.pem"
    records = sorted(signature_dir.glob("*.ed25519.json"))
    if not records or not public_key.exists():
        return {"status": "BLOCKED", "verified": 0, "failed": 0}
    verified = 0
    failed = 0
    for record_path in records:
        record = _read_json(record_path)
        certificate_path = PROJECT_ROOT / record["certificate_path"]
        try:
            verify_certificate_file(certificate_path, PROJECT_ROOT, public_key)
        except (OSError, ValueError, TypeError, InvalidSignature):
            failed += 1
        else:
            verified += 1
    return {
        "status": "COMPLETE" if failed == 0 else "FAILED",
        "verified": verified,
        "failed": failed,
    }


def _verify_hmac_snapshots() -> dict[str, Any]:
    key_path = PROJECT_ROOT / "certificates" / "private" / "auditor_auth.key"
    if not key_path.exists():
        return {"status": "BLOCKED", "verified": 0, "tamper_detected": 0}
    key = key_path.read_bytes()
    verified = 0
    tamper_detected = 0
    for directory in (
        PROJECT_ROOT / "certificates" / "baseline",
        PROJECT_ROOT / "certificates" / "protected",
    ):
        for certificate_path in sorted(directory.glob("*.json")):
            sidecar_path = certificate_path.with_suffix(
                certificate_path.suffix + ".hmac.json"
            )
            if not sidecar_path.exists():
                continue
            certificate = _read_json(certificate_path)
            sidecar = _read_json(sidecar_path)
            expected = hmac.new(
                key, _canonical_json(certificate), hashlib.sha256
            ).hexdigest()
            if sidecar.get("algorithm") != "HMAC-SHA256" or not hmac.compare_digest(
                expected, str(sidecar.get("signature", ""))
            ):
                continue
            verified += 1
            altered = dict(certificate)
            altered["verification_outcome"] = (
                "FAIL"
                if certificate.get("verification_outcome") != "FAIL"
                else "PASS"
            )
            altered_signature = hmac.new(
                key, _canonical_json(altered), hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(
                altered_signature, str(sidecar.get("signature", ""))
            ):
                tamper_detected += 1
    return {
        "status": "COMPLETE" if verified == tamper_detected else "FAILED",
        "verified": verified,
        "tamper_detected": tamper_detected,
    }


def _verify_commitment_openings() -> dict[str, Any]:
    database = (
        PROJECT_ROOT / "certificates" / "private" / "issuer_registry.sqlite3"
    )
    if not database.exists():
        return {"status": "BLOCKED", "available": 0, "verified": 0}
    available = 0
    verified = 0
    checked_event_ids: set[str] = set()
    errors: list[dict[str, Any]] = []
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT event_sequence, client_id, salt_hex, baseline_certificate_path,
                   protected_certificate_path
            FROM protected_events
            ORDER BY event_sequence
            """
        ).fetchall()
    for row in rows:
        baseline_path = Path(row["baseline_certificate_path"])
        protected_path = Path(row["protected_certificate_path"])
        if not baseline_path.is_absolute():
            baseline_path = PROJECT_ROOT / baseline_path
        if not protected_path.is_absolute():
            protected_path = PROJECT_ROOT / protected_path
        if not baseline_path.exists() or not protected_path.exists():
            continue
        baseline = _read_json(baseline_path)
        protected = _read_json(protected_path)
        checked_event_ids.add(str(protected.get("event_id", "")))
        metrics = baseline.get("verification_metrics")
        if not isinstance(metrics, dict) or not row["salt_hex"]:
            continue
        available += 1
        try:
            result = verify_complete_opening(
                protected,
                client_id=int(row["client_id"]),
                metrics=metrics,
                salt_hex=str(row["salt_hex"]),
            )
        except (TypeError, ValueError) as error:
            errors.append(
                {"event_sequence": int(row["event_sequence"]), "reason": str(error)}
            )
            continue
        verified += int(result["valid"])

    baseline_dir = PROJECT_ROOT / "certificates" / "baseline"
    protected_dir = PROJECT_ROOT / "certificates" / "protected"
    protected_by_id = {
        certificate.get("event_id"): certificate
        for path in protected_dir.glob("cert_event_*.json")
        if ".hmac." not in path.name
        if (certificate := _read_json(path)).get("event_id")
    }
    for baseline_path in sorted(baseline_dir.glob("cert_event_*_client_*.json")):
        baseline = _read_json(baseline_path)
        sequence = baseline.get("event_sequence")
        event_id = baseline.get("event_id")
        metrics = baseline.get("verification_metrics")
        if (
            isinstance(sequence, bool)
            or not isinstance(sequence, int)
            or not isinstance(event_id, str)
            or event_id in checked_event_ids
            or not isinstance(metrics, dict)
        ):
            continue
        protected = protected_by_id.get(event_id)
        if not isinstance(protected, dict):
            continue
        client_value = metrics.get("forget_client_id")
        if (
            isinstance(client_value, bool)
            or not isinstance(client_value, (int, float))
            or not float(client_value).is_integer()
            or client_value < 0
        ):
            continue
        candidate_path = protected_dir / (
            f"salt_event_{sequence}_client_{int(client_value)}.json"
        )
        if not candidate_path.exists():
            continue
        salt_record = _read_json(candidate_path)
        salt_hex = salt_record.get("salt_hex")
        available += 1
        if salt_record.get("event_id") != event_id or not isinstance(salt_hex, str):
            continue
        try:
            result = verify_complete_opening(
                protected,
                client_id=int(client_value),
                metrics=metrics,
                salt_hex=salt_hex,
            )
        except (TypeError, ValueError) as error:
            errors.append({"event_sequence": sequence, "reason": str(error)})
            continue
        verified += int(result["valid"])
        checked_event_ids.add(event_id)

    return {
        "status": "COMPLETE" if available == verified and not errors else "FAILED",
        "available": available,
        "verified": verified,
        "errors": errors,
    }


def _verify_registry_chain() -> dict[str, Any]:
    private_dir = PROJECT_ROOT / "certificates" / "private"
    chain_path = private_dir / "registry_chain.jsonl"
    checkpoint_path = private_dir / "registry_chain_checkpoint.json"
    public_key_path = PROJECT_ROOT / "certificates" / "public" / "ed25519_public.pem"
    if not chain_path.exists():
        return {"status": "NOT_STARTED", "verified_events": 0}
    if not checkpoint_path.exists() or not public_key_path.exists():
        return {
            "status": "BLOCKED",
            "verified_events": 0,
            "reason": "A signed checkpoint or trusted public key is missing.",
        }
    try:
        public_key = serialization.load_pem_public_key(public_key_path.read_bytes())
        if not isinstance(public_key, Ed25519PublicKey):
            raise TypeError("Registry public key is not Ed25519.")
        certificates = {
            certificate["event_id"]: certificate
            for path in (
                PROJECT_ROOT / "certificates" / "protected"
            ).glob("cert_event_*.json")
            if ".hmac." not in path.name
            if isinstance((certificate := _read_json(path)).get("event_id"), str)
        }
        state = verify_registry_log(
            chain_path,
            public_key,
            checkpoint_path=checkpoint_path,
            certificates_by_id=certificates,
        )
    except (OSError, ValueError, TypeError, InvalidSignature) as error:
        return {
            "status": "FAILED",
            "verified_events": 0,
            "reason": str(error),
        }
    return {
        "status": "COMPLETE",
        "verified_events": state["event_count"],
        "head_hash": state["head_hash"],
        "last_sequence": state["last_sequence"],
    }


def _registry_inventory() -> dict[str, Any]:
    database = (
        PROJECT_ROOT / "certificates" / "private" / "issuer_registry.sqlite3"
    )
    if not database.exists():
        return {"status": "BLOCKED", "entries": 0, "contiguous": False}
    with sqlite3.connect(database) as connection:
        rows = connection.execute(
            "SELECT event_sequence, protected_event_id FROM protected_events "
            "ORDER BY event_sequence"
        ).fetchall()
    sequences = [int(row[0]) for row in rows]
    unique_ids = len({row[1] for row in rows}) == len(rows)
    contiguous = not sequences or sequences == list(
        range(sequences[0], sequences[-1] + 1)
    )
    chain = PROJECT_ROOT / "certificates" / "private" / "registry_chain.jsonl"
    chain_present = chain.exists()
    return {
        "status": "PARTIAL" if not chain_present else "CHECK REQUIRED",
        "entries": len(rows),
        "first_sequence": sequences[0] if sequences else None,
        "last_sequence": sequences[-1] if sequences else None,
        "contiguous": contiguous,
        "unique_event_ids": unique_ids,
        "signed_chain_present": chain_present,
        "note": (
            "The private registry snapshot has no signed hash-chain witness."
            if not chain_present
            else "Verify the chain against a trusted external head checkpoint."
        ),
    }


def _torch_preflight() -> dict[str, Any]:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch; print(torch.__version__)",
        ],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode == 0:
        return {"status": "AVAILABLE", "version": completed.stdout.strip()}
    final_line = (completed.stderr or completed.stdout).strip().splitlines()
    return {
        "status": "BLOCKED",
        "error": final_line[-1] if final_line else "PyTorch import failed",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-training",
        action="store_true",
        help="Permit training only if no output/checkpoint exists and the preflight succeeds.",
    )
    parser.add_argument(
        "--full-tests",
        action="store_true",
        help="Also run the full legacy test suite, including model-dependent tests.",
    )
    args = parser.parse_args()

    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = PROJECT_ROOT / "logs" / "research_runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(PROJECT_ROOT / "config" / "config.yaml", run_dir / "config.yaml")

    manifest: dict[str, Any] = {
        "run_id": run_id,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "config_snapshot": str((run_dir / "config.yaml").relative_to(PROJECT_ROOT)),
        "tasks": {},
    }
    manifest["tasks"]["pytorch_preflight"] = _torch_preflight()
    manifest["tasks"]["ed25519_snapshots"] = _verify_ed25519_snapshots()
    manifest["tasks"]["hmac_snapshots"] = _verify_hmac_snapshots()
    manifest["tasks"]["commitment_openings"] = _verify_commitment_openings()
    manifest["tasks"]["registry_chain_validation"] = _verify_registry_chain()
    manifest["tasks"]["registry_inventory"] = _registry_inventory()

    security_report = run_dir / "security_test_results.csv"
    manifest["tasks"]["security_tests"] = _run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_security_tests.py"),
            "--report",
            str(security_report),
        ],
        PROJECT_ROOT,
        run_dir / "security_tests.log",
    )

    safe_test_command = [
        sys.executable,
        "-m",
        "pytest",
        str(PROJECT_ROOT / "tests" / "test_results_log.py"),
        str(PROJECT_ROOT / "tests" / "test_leakage_analysis.py"),
        "-q",
    ]
    manifest["tasks"]["non_model_tests"] = _run(
        safe_test_command, PROJECT_ROOT, run_dir / "non_model_tests.log"
    )

    if args.full_tests:
        manifest["tasks"]["full_legacy_tests"] = _run(
            [
                sys.executable,
                "-m",
                "pytest",
                str(PROJECT_ROOT / "tests"),
                "-q",
            ],
            PROJECT_ROOT,
            run_dir / "full_legacy_tests.log",
        )
    else:
        manifest["tasks"]["full_legacy_tests"] = {
            "status": "NOT STARTED",
            "reason": "Pass --full-tests to run model-dependent legacy tests.",
        }

    checkpoint = PROJECT_ROOT / "models" / "saved" / "global_model_final.pt"
    if checkpoint.exists():
        if manifest["tasks"]["pytorch_preflight"]["status"] == "AVAILABLE":
            manifest["tasks"]["training"] = {
                "status": "SKIPPED",
                "reason": "Existing global checkpoint found; retraining is suppressed.",
            }
        else:
            manifest["tasks"]["training"] = {
                "status": "BLOCKED",
                "reason": "Existing checkpoint is preserved; PyTorch validation is unavailable.",
            }
    elif not args.run_training:
        manifest["tasks"]["training"] = {
            "status": "NOT STARTED",
            "reason": "No checkpoint exists and --run-training was not requested.",
        }
    else:
        outputs = [
            PROJECT_ROOT / "models" / "saved" / "historical_updates.pkl",
            PROJECT_ROOT / "logs" / "training_log.json",
            PROJECT_ROOT / "logs" / "experiment_results.md",
        ]
        existing_outputs = [str(path.relative_to(PROJECT_ROOT)) for path in outputs if path.exists()]
        if existing_outputs:
            manifest["tasks"]["training"] = {
                "status": "BLOCKED",
                "reason": "Training may overwrite existing artifacts.",
                "existing_outputs": existing_outputs,
            }
        elif manifest["tasks"]["pytorch_preflight"]["status"] != "AVAILABLE":
            manifest["tasks"]["training"] = {
                "status": "BLOCKED",
                "reason": "PyTorch preflight failed; training was not launched.",
            }
        else:
            manifest["tasks"]["training"] = {
                "status": "NOT STARTED",
                "reason": "Training requires a separate reviewed run and time estimate.",
            }

    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(f"Research run manifest: {manifest_path}")
    print(
        "No model training was launched automatically; existing checkpoints and "
        "results were preserved."
    )
    failed = any(
        task.get("status") == "FAILED"
        for task in manifest["tasks"].values()
        if isinstance(task, dict)
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

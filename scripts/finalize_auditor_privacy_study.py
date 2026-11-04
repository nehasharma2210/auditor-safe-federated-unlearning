"""
FINAL AUDITOR-SAFE FEDERATED UNLEARNING STUDY RUNNER

Run from repository root:
    python scripts/finalize_auditor_privacy_study.py

What it does:
1. Runs the existing master experiment runner (unless --skip-master is supplied).
2. Discovers baseline/protected certificate pairs using the private issuer registry,
   JSON registry, and sequence-based fallback.
3. Opens protected commitments when the private salt and baseline metrics are available.
4. Creates HMAC-SHA256 authentication sidecars for the exact certificate snapshots.
5. Tests tampering on temporary copies (never edits the original certificate).
6. Evaluates ablation variants for structural sufficiency and whether the published
   fields permit independent recomputation of the verification outcome.
7. Writes one final JSON report and CSV summaries.

IMPORTANT SECURITY SEMANTICS:
- HMAC sidecars created by this script authenticate a snapshot from the moment this
  script runs. They do NOT prove that a certificate was authentic before signing.
- Keep certificates/private/auditor_auth.key secret and out of version control.
- This is symmetric authentication (HMAC), not a public-key digital signature.
- Protected metric commitments are not zero-knowledge proofs or differential privacy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BASELINE_DIR = ROOT / "certificates" / "baseline"
PROTECTED_DIR = ROOT / "certificates" / "protected"
PRIVATE_DIR = ROOT / "certificates" / "private"
REGISTRY_JSON = ROOT / "certificates" / "registry.json"
OUT_DIR = ROOT / "logs" / "auditor_privacy_final"
AUTH_KEY_PATH = PRIVATE_DIR / "auditor_auth.key"

try:
    from certificates.certificate import _check_thresholds
except Exception:
    _check_thresholds = None

try:
    from certificates.protected_certificate import (
        verify_client_commitment,
        open_metric_commitments,
        validate_protected_certificate,
    )
except Exception:
    verify_client_commitment = None
    open_metric_commitments = None
    validate_protected_certificate = None

try:
    from certificates.certificate import validate_certificate
except Exception:
    validate_certificate = None


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)


def resolve_path(value: Any) -> Path | None:
    if not value:
        return None
    p = Path(str(value))
    return p if p.is_absolute() else ROOT / p


def baseline_client_id(cert: dict) -> int | None:
    value = cert.get("client_id_hash")
    if not isinstance(value, str):
        return None
    for cid in range(100):
        digest = hashlib.sha256(f"client_{cid}".encode()).hexdigest()
        if hmac.compare_digest(digest, value):
            return cid
    return None


def registry_rows() -> list[dict]:
    candidates = [
        PRIVATE_DIR / "issuer_registry.sqlite",
        PRIVATE_DIR / "issuer_registry.sqlite3",
        PRIVATE_DIR / "issuer_registry.db",
        ROOT / "certificates" / "issuer_registry.sqlite",
        ROOT / "certificates" / "issuer_registry.sqlite3",
        ROOT / "certificates" / "issuer_registry.db",
    ]
    if PRIVATE_DIR.exists():
        candidates.extend(PRIVATE_DIR.glob("*.sqlite*"))
        candidates.extend(PRIVATE_DIR.glob("*.db"))

    for db in candidates:
        if not db.exists():
            continue
        try:
            with sqlite3.connect(str(db)) as con:
                con.row_factory = sqlite3.Row
                tables = {
                    row[0] for row in con.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
                if "protected_events" not in tables:
                    continue
                rows = [
                    dict(row) for row in con.execute(
                        "SELECT * FROM protected_events ORDER BY event_sequence"
                    )
                ]
                if rows:
                    return rows
        except sqlite3.Error:
            continue
    return []


def discover_events() -> list[dict]:
    events: dict[int, dict] = {}

    # Preferred: authoritative private issuer registry.
    for row in registry_rows():
        bp = resolve_path(row.get("baseline_certificate_path"))
        pp = resolve_path(row.get("protected_certificate_path"))
        if not bp or not bp.exists():
            continue
        try:
            b = read_json(bp)
            p = read_json(pp) if pp and pp.exists() else None
            seq = int(row.get("event_sequence") or b.get("event_sequence") or 0)
            cid = row.get("client_id")
            if cid is None:
                cid = baseline_client_id(b)
            events[seq] = {
                "sequence": seq, "client_id": int(cid) if cid is not None else None,
                "baseline_path": bp, "protected_path": pp if p is not None else None,
                "baseline": b, "protected": p, "salt_hex": row.get("salt_hex"),
                "salt_path": resolve_path(row.get("salt_path")),
                "event_id": row.get("protected_event_id") or (p or {}).get("event_id"),
            }
        except Exception:
            continue

    # Legacy JSON registry; merge, never discard SQLite events.
    if REGISTRY_JSON.exists():
        try:
            registry = read_json(REGISTRY_JSON)
            for key, item in registry.items():
                bp = resolve_path(item.get("baseline_cert_path"))
                pp = resolve_path(item.get("protected_cert_path"))
                if not bp or not bp.exists():
                    continue
                b = read_json(bp)
                p = read_json(pp) if pp and pp.exists() else None
                seq = int(item.get("event_sequence") or b.get("event_sequence") or 0)
                if seq not in events:
                    cid = item.get("client_id", baseline_client_id(b))
                    events[seq] = {
                        "sequence": seq,
                        "client_id": int(cid) if cid is not None else None,
                        "baseline_path": bp,
                        "protected_path": pp if p is not None else None,
                        "baseline": b, "protected": p, "salt_hex": None,
                        "salt_path": None, "event_id": key,
                    }
        except Exception:
            pass

    # Final fallback: pair certificate files by event_sequence.
    protected_by_seq = {}
    if PROTECTED_DIR.exists():
        for pp in PROTECTED_DIR.glob("*.json"):
            try:
                p = read_json(pp)
                protected_by_seq[int(p.get("event_sequence", -1))] = (pp, p)
            except Exception:
                pass

    if BASELINE_DIR.exists():
        for bp in BASELINE_DIR.glob("*.json"):
            try:
                b = read_json(bp)
                seq = int(b.get("event_sequence", 0))
                if seq in events:
                    # Fill a missing protected pair only; don't replace registry data.
                    if events[seq].get("protected") is None and seq in protected_by_seq:
                        pp, p = protected_by_seq[seq]
                        events[seq]["protected_path"] = pp
                        events[seq]["protected"] = p
                    continue
                pair = protected_by_seq.get(seq)
                cid = baseline_client_id(b)
                events[seq] = {
                    "sequence": seq, "client_id": cid,
                    "baseline_path": bp,
                    "protected_path": pair[0] if pair else None,
                    "baseline": b, "protected": pair[1] if pair else None,
                    "salt_hex": None, "salt_path": None,
                    "event_id": (pair[1] or {}).get("event_id") if pair else None,
                }
            except Exception:
                continue
    return [events[k] for k in sorted(events)]


def get_salt(event: dict) -> str | None:
    salt = event.get("salt_hex")
    if isinstance(salt, str) and len(salt) == 64:
        return salt
    salt_path = event.get("salt_path")
    if salt_path and salt_path.exists():
        try:
            value = read_json(salt_path).get("salt_hex")
            if isinstance(value, str) and len(value) == 64:
                return value
        except Exception:
            pass
    # Some registry versions store salt only in the DB. No guessing.
    return None


def load_or_create_auth_key() -> bytes:
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    if AUTH_KEY_PATH.exists():
        key = AUTH_KEY_PATH.read_bytes()
        if len(key) < 32:
            raise RuntimeError(f"Authentication key is invalid: {AUTH_KEY_PATH}")
        return key
    key = secrets.token_bytes(32)
    fd = os.open(str(AUTH_KEY_PATH), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key)
    return key


def canonical_bytes(obj: dict) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def signature_for(obj: dict, key: bytes) -> str:
    return hmac.new(key, canonical_bytes(obj), hashlib.sha256).hexdigest()


def authenticate_snapshot(cert_path: Path, key: bytes) -> dict:
    cert = read_json(cert_path)
    sig = signature_for(cert, key)
    sidecar = cert_path.with_suffix(cert_path.suffix + ".hmac.json")
    write_json(sidecar, {
        "algorithm": "HMAC-SHA256",
        "certificate_file": cert_path.name,
        "signature": sig,
        "signed_at_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        "scope": "exact JSON certificate snapshot",
    })
    return {"certificate": str(cert_path.relative_to(ROOT)),
            "sidecar": str(sidecar.relative_to(ROOT)), "signed": True}


def verify_snapshot(cert_path: Path, key: bytes) -> bool:
    sidecar = cert_path.with_suffix(cert_path.suffix + ".hmac.json")
    if not cert_path.exists() or not sidecar.exists():
        return False
    cert = read_json(cert_path)
    record = read_json(sidecar)
    expected = signature_for(cert, key)
    actual = record.get("signature", "")
    return (
        record.get("algorithm") == "HMAC-SHA256"
        and hmac.compare_digest(expected, actual)
    )


def tamper_test(cert_path: Path, key: bytes) -> dict:
    sidecar = cert_path.with_suffix(cert_path.suffix + ".hmac.json")
    original = read_json(cert_path)
    if not sidecar.exists():
        return {"tested": False, "detected": False, "reason": "missing_signature"}
    altered = dict(original)
    altered["verification_outcome"] = (
        "FAIL" if original.get("verification_outcome") != "FAIL" else "PASS"
    )
    # Verify a modified in-memory copy against the original signature.
    record = read_json(sidecar)
    expected = signature_for(altered, key)
    detected = not hmac.compare_digest(expected, record.get("signature", ""))
    return {
        "tested": True, "detected": detected,
        "field_modified": "verification_outcome",
        "original_outcome": original.get("verification_outcome"),
        "tampered_outcome": altered["verification_outcome"],
    }


def evaluate_commitments(event: dict) -> dict:
    p = event.get("protected")
    if not isinstance(p, dict):
        return {"available": False, "reason": "protected_certificate_missing"}
    salt = get_salt(event)
    if not salt:
        return {"available": False, "reason": "private_salt_unavailable"}
    if open_metric_commitments is None:
        return {"available": False, "reason": "project_verifier_import_failed"}

    # The baseline certificate contains the disclosed metrics for this paired event.
    metrics = event["baseline"].get("verification_metrics", {})
    metric_results = {}
    if isinstance(metrics, dict):
        try:
            metric_results = open_metric_commitments(p, metrics, salt)
        except Exception as exc:
            return {"available": False, "reason": f"opening_error: {exc}"}

    cid = event.get("client_id")
    client_ok = None
    if cid is not None and verify_client_commitment is not None:
        try:
            client_ok = verify_client_commitment(
                int(cid), p.get("client_commitment", ""), bytes.fromhex(salt)
            )
        except Exception:
            client_ok = False

    return {
        "available": True,
        "client_commitment_match": client_ok,
        "metric_commitment_count": len(p.get("metric_commitments", {})),
        "metric_commitments_opened": len(metric_results),
        "metric_commitments_all_match": (
            all(metric_results.values()) if metric_results else None
        ),
        "metric_results": metric_results,
    }


def evaluate_ablation(event: dict) -> list[dict]:
    cert = event.get("baseline") or {}
    metrics = cert.get("verification_metrics")
    thresholds = cert.get("thresholds")
    outcome = cert.get("verification_outcome")
    variants = {
        "full": set(),
        "no_metadata": {"timestamp", "event_sequence", "method"},
        "no_detailed_metrics": {"verification_metrics"},
        "hashes_only": {"verification_metrics", "thresholds"},
        "minimal": {
            "event_sequence", "timestamp", "method", "client_id_hash",
            "deletion_request_hash", "retrain_model_hash",
            "verification_metrics", "thresholds",
        },
    }
    rows = []
    for name, removed in variants.items():
        variant = {k: v for k, v in cert.items() if k not in removed}
        required = {
            "original_model_hash", "unlearned_model_hash", "verification_outcome"
        }
        structurally_sufficient = required.issubset(variant)
        can_recompute = (
            "verification_metrics" in variant
            and "thresholds" in variant
            and isinstance(metrics, dict)
            and isinstance(thresholds, dict)
            and _check_thresholds is not None
        )
        recomputed = None
        recomputation_matches = None
        if can_recompute:
            try:
                recomputed = _check_thresholds(metrics, thresholds)
                recomputation_matches = recomputed == outcome
            except Exception:
                can_recompute = False
        rows.append({
            "event_sequence": event["sequence"],
            "variant": name,
            "removed_fields": ";".join(sorted(removed)),
            "retained_bytes": len(canonical_bytes(variant)),
            "structurally_sufficient_for_hash_and_outcome_check": structurally_sufficient,
            "can_independently_recompute_outcome_from_certificate": bool(can_recompute),
            "recomputed_outcome": recomputed,
            "published_outcome": outcome,
            "recomputation_matches": recomputation_matches,
        })
    return rows


def append_gitignore_protection() -> None:
    gitignore = ROOT / ".gitignore"
    entries = [
        "certificates/private/",
        "*.hmac.json",
    ]
    existing = gitignore.read_text(encoding="utf-8") if gitignore.exists() else ""
    missing = [e for e in entries if e not in existing.splitlines()]
    if missing:
        with gitignore.open("a", encoding="utf-8") as f:
            if existing and not existing.endswith("\n"):
                f.write("\n")
            f.write("\n# Private keys and certificate authentication sidecars\n")
            f.write("\n".join(missing) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-master", action="store_true",
        help="Do not rerun scripts/run_all_auditor_experiments.py",
    )
    args = parser.parse_args()

    if not args.skip_master:
        master = ROOT / "scripts" / "run_all_auditor_experiments.py"
        if master.exists():
            print("\n[1/6] Running the existing master privacy evaluator...")
            completed = subprocess.run([sys.executable, str(master)], cwd=ROOT)
            if completed.returncode != 0:
                print("Master evaluator failed. Continuing with certificate finalization.")
        else:
            print("Master evaluator not found; continuing with finalization only.")
    else:
        print("[1/6] Skipping master evaluator as requested.")

    print("[2/6] Discovering certificate events...")
    events = discover_events()
    print(f"Events discovered: {len(events)}")
    if not events:
        print("No certificate events found. Check certificates/baseline and registry.")
        return 2

    print("[3/6] Creating/verifying HMAC authentication snapshots...")
    key = load_or_create_auth_key()
    append_gitignore_protection()
    auth_rows, tamper_rows = [], []
    signed_paths = set()
    for event in events:
        for kind in ("baseline", "protected"):
            path = event.get(f"{kind}_path")
            cert = event.get(kind)
            if not path or not path.exists() or not isinstance(cert, dict):
                continue
            resolved = str(path.resolve())
            if resolved in signed_paths:
                continue
            signed_paths.add(resolved)
            auth_rows.append(authenticate_snapshot(path, key))
            valid = verify_snapshot(path, key)
            tamper = tamper_test(path, key)
            tamper_rows.append({
                "event_sequence": event["sequence"],
                "certificate_type": kind,
                "signature_valid_after_signing": valid,
                "tamper_tested": tamper["tested"],
                "tampering_detected": tamper["detected"],
                "tamper_field": tamper.get("field_modified"),
            })

    print("[4/6] Opening protected commitments where private salts exist...")
    commitment_rows = []
    for event in events:
        result = evaluate_commitments(event)
        commitment_rows.append({
            "event_sequence": event["sequence"],
            "client_id": event.get("client_id"),
            "protected_certificate_available": event.get("protected") is not None,
            **result,
        })

    print("[5/6] Evaluating ablation verification capability...")
    ablation_rows = []
    for event in events:
        ablation_rows.extend(evaluate_ablation(event))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / "certificate_authentication.csv", auth_rows)
    write_csv(OUT_DIR / "tamper_authentication_tests.csv", tamper_rows)
    write_csv(OUT_DIR / "commitment_opening.csv", commitment_rows)
    write_csv(OUT_DIR / "ablation_verification_capability.csv", ablation_rows)

    report = {
        "study": "Auditor-Safe Proof-of-Federated-Unlearning",
        "event_count": len(events),
        "event_sequences": [e["sequence"] for e in events],
        "certificate_snapshots_authenticated": len(auth_rows),
        "tampering_tests": {
            "count": len(tamper_rows),
            "detected": sum(bool(r["tampering_detected"]) for r in tamper_rows),
            "all_detected": bool(tamper_rows) and all(
                bool(r["tampering_detected"]) for r in tamper_rows
            ),
        },
        "commitment_opening": {
            "events_with_salt": sum(bool(r.get("available")) for r in commitment_rows),
            "events_without_salt": [
                r["event_sequence"] for r in commitment_rows if not r.get("available")
            ],
            "client_commitments_matching": sum(
                r.get("client_commitment_match") is True for r in commitment_rows
            ),
            "metric_commitment_sets_all_matching": sum(
                r.get("metric_commitments_all_match") is True for r in commitment_rows
            ),
        },
        "ablation": {
            "records": len(ablation_rows),
            "variants": sorted({r["variant"] for r in ablation_rows}),
            "records_recomputable": sum(
                r["can_independently_recompute_outcome_from_certificate"]
                for r in ablation_rows
            ),
            "records_structurally_sufficient": sum(
                r["structurally_sufficient_for_hash_and_outcome_check"]
                for r in ablation_rows
            ),
        },
        "security_notes": [
            "HMAC authenticates certificate snapshots only from the time this script signs them.",
            "HMAC uses a shared secret; it is not a public-key digital signature.",
            "The authentication key must remain private and must not be committed to Git.",
            "A certificate with no historical signature cannot be proven authentic before its first signing.",
            "A protected commitment cannot be opened when the issuer's private salt is unavailable.",
            "Commitments are not zero-knowledge proofs or differential privacy.",
            "Ablation variants without raw metrics and thresholds cannot independently recompute the outcome from the certificate alone.",
        ],
        "output_directory": str(OUT_DIR.relative_to(ROOT)),
    }
    write_json(OUT_DIR / "final_study_report.json", report)

    print("[6/6] FINAL SUMMARY")
    print(f"Events: {len(events)}")
    print(f"Certificate snapshots authenticated: {len(auth_rows)}")
    print(
        f"Tampering detected: {report['tampering_tests']['detected']}/"
        f"{report['tampering_tests']['count']}"
    )
    print(
        "Protected events with private salt: "
        f"{report['commitment_opening']['events_with_salt']}/"
        f"{len(events)}"
    )
    print(f"Ablation records: {len(ablation_rows)}")
    print(f"Final report: {OUT_DIR / 'final_study_report.json'}")
    print("\nDo not share or commit certificates/private/auditor_auth.key.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

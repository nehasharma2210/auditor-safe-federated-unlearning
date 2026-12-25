"""
certificates/protected_certificate.py
--------------------------------------
Minimally disclosing protected certificate for a federated unlearning event.

Design rationale
----------------
The baseline certificate exposes:
  - Detailed per-metric floating-point values (forget-set accuracy, weight
    divergence, etc.).  These are useful to an attacker performing inference.
  - A plain SHA-256 hash of the client ID (enumerable given only 10 clients).

The protected certificate reduces disclosure by:

  1. Metric suppression: only the verification *outcome* (PASS/FAIL/
     INCONCLUSIVE) is published.  Individual metric values are omitted.
     The auditor can verify the outcome was computed correctly IF they have
     a private copy of the metrics — but those are never in the certificate.

  2. Keyed client commitment: the client_id is committed as
       HMAC-SHA256(key=salt, msg="client_{id}")
     where *salt* is a 32-byte random value generated at certificate
     creation time and kept PRIVATE by the certificate issuer (server).
     The salt is NOT embedded in the certificate.
     This prevents brute-force enumeration of the 10 possible client IDs.
     The auditor with knowledge of the salt can verify the commitment.

  3. Metric commitments: instead of publishing raw metric values, publish
       SHA-256("metric_name:{value:.6f}:{salt_hex}")
     for each metric.  The auditor who knows the salt and the alleged value
     can verify the commitment.  Without the salt and value, the commitment
     reveals nothing.

  4. Model hash: preserved from baseline (the auditor needs this to confirm
     which model version was unlearned).  This does NOT reveal model weights.

  5. No gradient, no sample, no weight information.

Limitations (clearly stated):
  - Standard v2.0 commitments are NOT zero-knowledge proofs; they prove a
    metric matches a specific value GIVEN the salt. Zero-knowledge policy
    threshold proofs (NIST P-256 Pedersen commitments + 16-bit CDS94 range
    proofs) are implemented separately in `certificates/zk_threshold_proof.py`
    and embedded via `harden_protected_certificate_metadata()` (`2.2-protected-zkp`).
  - The salt must be kept secret by the certificate issuer.  If leaked,
    metric values in v2.0/v2.1 are recoverable by brute force over a small range.
  - Attestation in v2.2 uses a software Ed25519 evaluator key rather than a
    hardware TEE enclave, and certificate protections do not hide raw weights
    from privileged attackers holding model checkpoints and client partitions.
  - This implementation does not guarantee epsilon-differential privacy.
    It reduces the surface of information that a passive certificate-reading
    attacker can access.

Certificate fields (protected variant)
---------------------------------------
  schema_version          — "2.0-protected" (legacy "1.0-protected" remains readable;
                            hardened views use "2.1-protected-hardened" / "2.2-protected-zkp")
  event_id                — random opaque ID persisted by the private issuer registry
  event_sequence          — monotonically increasing counter
  timestamp               — ISO 8601 UTC
  method                  — unlearning method label
  client_commitment       — HMAC-SHA256(salt, "client_{id}") hex
  deletion_request_hash   — SHA-256 of deletion request JSON (same as baseline)
  original_model_hash     — SHA-256 of original model state dict
  unlearned_model_hash    — SHA-256 of unlearned model state dict
  metric_commitments      — {metric_name: SHA-256 commitment}
  verification_outcome    — "PASS" | "FAIL" | "INCONCLUSIVE"
  NOTE: no raw metric values, no salt, no client_id integer
"""

import json
import os
import re
import secrets
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, Optional

from certificates.certificate import (
    _check_thresholds,
    hash_model_file,
    hash_deletion_request,
    DEFAULT_THRESHOLDS,
    MODEL_VERSION,
)
from certificates.commitments import (
    _metric_commitment,
    commit_artifact_hash,
    commit_client_id,
    open_metric_commitments as _open_metric_commitments,
    verify_artifact_commitment as verify_artifact_commitment,
    verify_client_commitment as verify_client_commitment,
    verify_metric_commitment as verify_metric_commitment,
)

LEGACY_PROTECTED_SCHEMA_VERSION = "1.0-protected"
PROTECTED_SCHEMA_VERSION = "2.0-protected"

PROTECTED_REQUIRED_FIELDS = {
    "schema_version",
    "event_id",
    "event_sequence",
    "timestamp",
    "method",
    "client_commitment",
    "deletion_request_hash",
    "original_model_hash",
    "unlearned_model_hash",
    "metric_commitments",
    "verification_outcome",
}


# ---------------------------------------------------------------------------
# Commitment helpers
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Certificate generation
# ---------------------------------------------------------------------------

def generate_protected_certificate(
    client_id: int,
    deletion_request_path: Path,
    original_model_path: Path,
    unlearned_model_path: Path,
    verification_metrics: Dict[str, float],
    method: str,
    event_sequence: int,
    thresholds: Optional[Dict] = None,
    event_id: Optional[str] = None,
    salt_hex: Optional[str] = None,
) -> tuple:
    """
    Generate a protected unlearning certificate.

    Args:
        client_id:               Zero-based client id.
        deletion_request_path:   Path to deletion_client_N.json.
        original_model_path:     Path to global_model_final.pt.
        unlearned_model_path:    Path to the unlearned model .pt file.
        verification_metrics:    Dict from compare_models().
        method:                  "retrain" | "federaser".
        event_sequence:          Monotonically increasing event counter.
        thresholds:              Override DEFAULT_THRESHOLDS.
        event_id:                Issuer-persisted ID for reissues. If omitted,
                                 a random opaque ID is generated.
        salt_hex:                Issuer-persisted commitment salt for reissues.

    Returns:
        (certificate: Dict, salt_hex: str)
        The salt_hex MUST be kept private by the certificate issuer.
        It is not included in the certificate.
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS.copy()

    # Keep reissued certificates on the same private event and commitment salt.
    if salt_hex is None:
        salt_hex = os.urandom(32).hex()
    if not re.fullmatch(r"[0-9a-f]{64}", salt_hex):
        raise ValueError("salt_hex must be a 64-character lowercase hex string")
    salt_bytes = bytes.fromhex(salt_hex)

    if event_id is None:
        event_id = secrets.token_hex(16)
    if not re.fullmatch(r"[0-9a-f]{32}", event_id):
        raise ValueError("event_id must be a 32-character lowercase hex string")

    # --- Client commitment (keyed hash, not enumerable without salt) ---
    client_commitment = commit_client_id(client_id, salt_bytes)

    # --- Artifact hashes (same as baseline — these are integrity, not privacy) ---
    orig_hash      = hash_model_file(original_model_path)
    unlearned_hash = hash_model_file(unlearned_model_path)
    deletion_hash  = hash_deletion_request(deletion_request_path)

    # --- Metric commitments (no raw values published) ---
    float_metrics = {
        k: float(v)
        for k, v in verification_metrics.items()
        if not isinstance(v, bool) and isinstance(v, Real)
    }
    metric_commitments = {
        name: _metric_commitment(name, val, salt_hex)
        for name, val in float_metrics.items()
    }

    # --- Verification outcome ---
    outcome = _check_thresholds(verification_metrics, thresholds)

    # --- Timestamp ---
    timestamp = datetime.now(tz=timezone.utc).isoformat()

    certificate = {
        "schema_version":        PROTECTED_SCHEMA_VERSION,
        "event_id":              event_id,
        "event_sequence":        event_sequence,
        "timestamp":             timestamp,
        "method":                method,
        "model_version":         MODEL_VERSION,
        "client_commitment":     client_commitment,
        "deletion_request_hash": deletion_hash,
        "original_model_hash":   orig_hash,
        "unlearned_model_hash":  unlearned_hash,
        "metric_commitments":    metric_commitments,
        "verification_outcome":  outcome,
    }

    return certificate, salt_hex


# ---------------------------------------------------------------------------
# Opening / auditor verification
# ---------------------------------------------------------------------------

def open_metric_commitments(
    certificate: Dict,
    revealed_metrics: Dict[str, float],
    salt_hex: str,
    *,
    require_complete: bool = False,
) -> Dict[str, bool]:
    """
    Verify that *revealed_metrics* match the commitments in the certificate.

    The certificate issuer provides (revealed_metrics, salt_hex) to the
    auditor to allow selective disclosure.  This function checks each
    revealed metric against its stored commitment.

    Returns:
        {metric_name: True/False} — True means commitment verified.
    """
    return _open_metric_commitments(
        certificate,
        revealed_metrics,
        salt_hex,
        require_complete=require_complete,
    )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_protected_certificate(
    certificate: Dict,
    cert_path: Path,
    salt_hex: str,
    salt_path: Path,
) -> None:
    """
    Save the protected certificate and its salt to separate files.

    IMPORTANT: The salt file must be kept private. It should NEVER be
    published alongside the certificate.

    Args:
        certificate:  Protected certificate dict.
        cert_path:    Where to write the certificate JSON (public).
        salt_hex:     Hex string of the 32-byte salt.
        salt_path:    Where to write the salt (PRIVATE — keep secure).
    """
    cert_path = Path(cert_path)
    salt_path = Path(salt_path)

    cert_path.parent.mkdir(parents=True, exist_ok=True)
    salt_path.parent.mkdir(parents=True, exist_ok=True)

    if cert_path.exists():
        raise FileExistsError(
            f"Certificate already exists at {cert_path}. "
            "Delete it first or use a different path."
        )

    with cert_path.open("w") as f:
        json.dump(certificate, f, indent=2, sort_keys=True)

    with salt_path.open("w") as f:
        json.dump({"salt_hex": salt_hex, "event_id": certificate["event_id"]}, f, indent=2)


def load_protected_certificate(path: Path) -> Dict:
    """Load a protected certificate from *path*."""
    with Path(path).open("r") as f:
        return json.load(f)


def load_salt(salt_path: Path) -> str:
    """Load the salt_hex from a salt file."""
    with Path(salt_path).open("r") as f:
        return json.load(f)["salt_hex"]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_protected_certificate(certificate: Dict) -> Dict[str, Any]:
    """
    Validate the structural integrity of a protected certificate.

    Does NOT verify commitments (salt is required for that; call
    open_metric_commitments separately).

    Returns:
        {"valid": bool, "errors": List[str], "warnings": List[str]}
    """
    errors:   List[str] = []
    warnings: List[str] = []

    missing = PROTECTED_REQUIRED_FIELDS - set(certificate.keys())
    if missing:
        errors.append(f"Missing required fields: {sorted(missing)}")

    if "schema_version" in certificate:
        if certificate["schema_version"] not in {
            PROTECTED_SCHEMA_VERSION,
            LEGACY_PROTECTED_SCHEMA_VERSION,
        }:
            errors.append(
                f"schema_version '{certificate['schema_version']}' != "
                f"supported versions "
                f"'{LEGACY_PROTECTED_SCHEMA_VERSION}' or "
                f"'{PROTECTED_SCHEMA_VERSION}'"
            )
    if "event_id" in certificate:
        event_id = certificate["event_id"]
        if (
            certificate.get("schema_version") == PROTECTED_SCHEMA_VERSION
            and (
                not isinstance(event_id, str)
                or not re.fullmatch(r"[0-9a-f]{32}", event_id)
            )
        ):
            errors.append(
                "v2 event_id must be a 32-character lowercase hex string"
            )

    if "verification_outcome" in certificate:
        allowed = {"PASS", "FAIL", "INCONCLUSIVE"}
        if certificate["verification_outcome"] not in allowed:
            errors.append(
                f"verification_outcome must be one of {allowed}, "
                f"got '{certificate['verification_outcome']}'"
            )
    if "model_version" in certificate and (
        not isinstance(certificate["model_version"], str)
        or not certificate["model_version"]
    ):
        errors.append("model_version must be a non-empty string when present")

    if "metric_commitments" in certificate:
        if not isinstance(certificate["metric_commitments"], dict):
            errors.append("metric_commitments must be a dict")
        else:
            for name, val in certificate["metric_commitments"].items():
                if not isinstance(val, str) or len(val) != 64:
                    errors.append(
                        f"metric_commitments['{name}'] must be a 64-char hex string"
                    )

    # Ensure NO raw metric values are present (would defeat the purpose)
    if "verification_metrics" in certificate:
        errors.append(
            "Protected certificate must NOT contain 'verification_metrics' "
            "(raw metric values). Use metric_commitments instead."
        )
    if "client_id_hash" in certificate:
        warnings.append(
            "'client_id_hash' found; protected certificates use "
            "'client_commitment' (keyed HMAC). Consider regenerating."
        )

    return {
        "valid":    len(errors) == 0,
        "errors":   errors,
        "warnings": warnings,
    }


def harden_protected_certificate_metadata(
    certificate: Dict[str, Any],
    salt_hex: str,
    *,
    coarsen_timestamp: bool = True,
    commit_artifacts: bool = True,
    mask_sequence: bool = True,
    strip_client_id_commitment: bool = True,
    zk_threshold_proof: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Produce a metadata-hardened protected certificate view that suppresses
    cross-format linkage fields (exact timestamp, sequence counter, and
    cleartext artifact hashes) using keyed artifact commitments, optionally
    embedding a zero-knowledge threshold-satisfaction proof (v2.2-protected-zkp).
    """
    if not re.fullmatch(r"[0-9a-f]{64}", salt_hex):
        raise ValueError("salt_hex must be a 64-character lowercase hex string")
    salt_bytes = bytes.fromhex(salt_hex)
    hardened = dict(certificate)
    hardened["schema_version"] = (
        "2.2-protected-zkp" if zk_threshold_proof is not None else "2.1-protected-hardened"
    )

    if coarsen_timestamp and isinstance(hardened.get("timestamp"), str):
        parsed = datetime.fromisoformat(hardened["timestamp"].replace("Z", "+00:00"))
        hardened["timestamp_bucket"] = parsed.astimezone(timezone.utc).strftime("%Y-%m-%d")
        hardened.pop("timestamp", None)

    if mask_sequence:
        hardened.pop("event_sequence", None)

    if commit_artifacts:
        artifact_commitments: Dict[str, str] = {}
        for field in (
            "deletion_request_hash",
            "original_model_hash",
            "unlearned_model_hash",
        ):
            digest = hardened.pop(field, None)
            if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
                artifact_commitments[field] = commit_artifact_hash(
                    field, digest, salt_bytes
                )
        hardened["artifact_commitments"] = artifact_commitments

    if strip_client_id_commitment and isinstance(hardened.get("metric_commitments"), dict):
        hardened["metric_commitments"] = {
            k: v
            for k, v in hardened["metric_commitments"].items()
            if k != "forget_client_id"
        }

    if zk_threshold_proof is not None:
        hardened["zk_threshold_proof"] = zk_threshold_proof

    return hardened

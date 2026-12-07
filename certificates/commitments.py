"""Commitment helpers that do not depend on the model runtime."""

from __future__ import annotations

import hashlib
import hmac
import math
import re
from numbers import Real
from typing import Any, Dict, Mapping


def _hmac_commit(salt_bytes: bytes, message: str) -> str:
    return hmac.new(salt_bytes, message.encode("utf-8"), hashlib.sha256).hexdigest()


def commit_client_id(client_id: int, salt_bytes: bytes) -> str:
    if isinstance(client_id, bool) or not isinstance(client_id, int) or client_id < 0:
        raise ValueError("client_id must be a non-negative integer")
    if not isinstance(salt_bytes, bytes) or len(salt_bytes) != 32:
        raise ValueError("client commitment salt must be exactly 32 bytes")
    return _hmac_commit(salt_bytes, f"client_{client_id}")


def verify_client_commitment(
    client_id: int, commitment: str, salt_bytes: bytes
) -> bool:
    if not isinstance(commitment, str) or not re.fullmatch(r"[0-9a-f]{64}", commitment):
        return False
    try:
        expected = commit_client_id(client_id, salt_bytes)
    except ValueError:
        return False
    return hmac.compare_digest(expected, commitment)


def commit_artifact_hash(
    artifact_name: str, artifact_digest: str, salt_bytes: bytes
) -> str:
    """Compute a keyed HMAC-SHA256 commitment to an artifact digest."""
    if not isinstance(artifact_name, str) or not artifact_name:
        raise ValueError("artifact_name must be a non-empty string")
    if not isinstance(artifact_digest, str) or not re.fullmatch(
        r"[0-9a-f]{64}", artifact_digest
    ):
        raise ValueError("artifact_digest must be a 64-char lowercase hex string")
    if not isinstance(salt_bytes, bytes) or len(salt_bytes) != 32:
        raise ValueError("artifact commitment salt must be exactly 32 bytes")
    return _hmac_commit(salt_bytes, f"artifact_{artifact_name}:{artifact_digest}")


def verify_artifact_commitment(
    artifact_name: str, artifact_digest: str, commitment: str, salt_bytes: bytes
) -> bool:
    """Verify a keyed artifact-digest commitment."""
    if not isinstance(commitment, str) or not re.fullmatch(r"[0-9a-f]{64}", commitment):
        return False
    try:
        expected = commit_artifact_hash(artifact_name, artifact_digest, salt_bytes)
    except ValueError:
        return False
    return hmac.compare_digest(expected, commitment)


def _metric_commitment(metric_name: str, value: float, salt_hex: str) -> str:
    if not isinstance(metric_name, str) or not metric_name:
        raise ValueError("metric_name must be a non-empty string")
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("metric value must be a finite real number")
    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise ValueError("metric value must be finite")
    payload = f"{metric_name}:{numeric_value:.8f}:{salt_hex}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_metric_commitment(
    metric_name: str, value: float, commitment: str, salt_hex: str
) -> bool:
    if not isinstance(commitment, str) or not re.fullmatch(r"[0-9a-f]{64}", commitment):
        return False
    try:
        expected = _metric_commitment(metric_name, value, salt_hex)
    except ValueError:
        return False
    return hmac.compare_digest(expected, commitment)


def open_metric_commitments(
    certificate: Mapping[str, Any],
    revealed_metrics: Mapping[str, float],
    salt_hex: str,
    *,
    require_complete: bool = False,
) -> Dict[str, bool]:
    commitments = certificate.get("metric_commitments", {})
    if not isinstance(commitments, Mapping):
        raise ValueError("certificate metric_commitments must be a mapping")
    if require_complete and set(revealed_metrics) != set(commitments):
        raise ValueError("metric opening is incomplete or contains uncommitted values")

    return {
        name: (
            name in commitments
            and verify_metric_commitment(
                name, value, commitments.get(name, ""), salt_hex
            )
        )
        for name, value in revealed_metrics.items()
    }


def verify_complete_opening(
    certificate: Mapping[str, Any],
    *,
    client_id: int,
    metrics: Mapping[str, float],
    salt_hex: str,
) -> Dict[str, Any]:
    if not isinstance(salt_hex, str) or not re.fullmatch(r"[0-9a-f]{64}", salt_hex):
        raise ValueError("salt_hex must be a 64-character lowercase hex string")
    salt_bytes = bytes.fromhex(salt_hex)
    metric_results = open_metric_commitments(
        certificate, metrics, salt_hex, require_complete=True
    )
    client_valid = verify_client_commitment(
        client_id, str(certificate.get("client_commitment", "")), salt_bytes
    )
    metrics_valid = bool(metric_results) and all(metric_results.values())
    return {
        "valid": client_valid and metrics_valid,
        "client_commitment_valid": client_valid,
        "metric_commitments_valid": metrics_valid,
        "metric_results": metric_results,
    }

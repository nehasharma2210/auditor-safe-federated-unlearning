"""
certificates/certificate.py
----------------------------
Baseline unlearning certificate for a single federated unlearning event.

Certificate design
------------------
The baseline certificate exposes the following fields:

  ALWAYS PUBLIC (auditor-visible):
    schema_version        — version string for forward-compatibility
    event_id              — deterministic UUID-like event identifier
    event_sequence        — monotonically increasing counter (set by caller)
    timestamp             — ISO 8601 UTC timestamp of certificate creation
    client_id_hash        — SHA-256 of "client_{id}" — privacy-conscious
                            representation; does not reveal the raw integer
    deletion_request_hash — SHA-256 of the JSON-serialised deletion request
    original_model_hash   — SHA-256 of the original model's state dict
    unlearned_model_hash  — SHA-256 of the unlearned model's state dict
    retrain_model_hash    — SHA-256 of the retrain reference (if available)
    verification_metrics  — dict of scalar comparison metrics
    thresholds            — configurable pass/fail thresholds per metric
    verification_outcome  — "PASS" | "FAIL" | "INCONCLUSIVE"
    method                — unlearning method label ("retrain" | "federaser")

SECURITY DISTINCTION:
  - A hash fingerprints an artifact so the auditor can confirm which exact
    file was used. It does NOT prove successful unlearning.
  - The certificate does NOT include raw model weights, client gradients,
    or training samples. Those would be a privacy violation.
  - The verification_outcome records whether the metrics cleared the
    configured thresholds. It is an integrity record, not a zero-knowledge
    proof.

Serialisation:
  - JSON, keys sorted lexicographically for deterministic output.
  - Hashes computed over the canonical JSON bytes of the artifact.
  - Model hashes computed over the sorted state-dict parameter bytes.
"""

import hashlib
import json
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from models.cnn import MODEL_VERSION


# ---------------------------------------------------------------------------
# Schema version — increment on breaking changes
# ---------------------------------------------------------------------------
CERTIFICATE_SCHEMA_VERSION = "1.0"

# ---------------------------------------------------------------------------
# Default verification thresholds
# ---------------------------------------------------------------------------
DEFAULT_THRESHOLDS = {
    # Minimum retained-data accuracy of the unlearned model.
    # Set to 0 to disable (always pass).
    "min_unlearned_global_accuracy": 0.50,
    # Maximum allowed drop in global accuracy vs. original model.
    "max_global_accuracy_drop":      0.10,
    # Maximum allowed weight divergence from original model.
    # None = no threshold (metric recorded but not checked).
    "max_weight_divergence_l2":      None,
    # Minimum prediction agreement on the forget set.
    # Lower agreement is MORE consistent with forgetting; this threshold
    # marks unusually high values that might indicate the unlearned model
    # is identical to the original — a sign of failed unlearning.
    # Set to None to disable.
    "max_prediction_agreement":      None,
}


# ---------------------------------------------------------------------------
# SHA-256 helpers
# ---------------------------------------------------------------------------

def _sha256_bytes(data: bytes) -> str:
    """Return the hex-encoded SHA-256 digest of *data*."""
    return hashlib.sha256(data).hexdigest()


def _sha256_json(obj: Any) -> str:
    """
    Return the SHA-256 of the canonical JSON serialisation of *obj*.

    Keys are sorted and separators are compact so the result is
    deterministic regardless of insertion order.
    """
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(canonical)


def hash_model_file(model_path: Path) -> str:
    """
    Compute SHA-256 of a model state dict file.

    The hash is computed over the sorted (key, flattened-bytes) pairs of
    the state dict so it is independent of tensor memory layout but
    changes if any weight changes. Integer buffers (e.g. BatchNorm
    num_batches_tracked) are included because they are part of the model
    state.

    Raises FileNotFoundError if the file does not exist.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    sd: Dict[str, torch.Tensor] = torch.load(
        model_path, map_location="cpu", weights_only=True
    )
    h = hashlib.sha256()
    for key in sorted(sd.keys()):
        h.update(key.encode("utf-8"))
        # tobytes() returns the raw tensor storage bytes, order-independent
        # of how the tensor was created in memory.
        h.update(sd[key].numpy().tobytes())
    return h.hexdigest()


def hash_deletion_request(deletion_request_path: Path) -> str:
    """
    Compute SHA-256 of a deletion request JSON file.

    The file is re-loaded and re-serialised canonically so the hash is
    independent of whitespace formatting.
    """
    deletion_request_path = Path(deletion_request_path)
    if not deletion_request_path.exists():
        raise FileNotFoundError(
            f"Deletion request file not found: {deletion_request_path}"
        )
    with deletion_request_path.open("r") as f:
        obj = json.load(f)
    return _sha256_json(obj)


def hash_client_id(client_id: int) -> str:
    """
    Return SHA-256 of the string "client_{client_id}".

    This is a privacy-conscious representation: it binds the certificate
    to the client without embedding the raw integer. Because client IDs
    are a small integer range (0–9), this is NOT cryptographically secret
    against a brute-force search — it is purely an integrity mechanism,
    not a privacy-preserving commitment.

    A genuinely private representation would require a keyed HMAC or a
    commitment scheme with randomness; that is implemented in
    certificates/protected_certificate.py.
    """
    payload = f"client_{client_id}".encode("utf-8")
    return _sha256_bytes(payload)


# ---------------------------------------------------------------------------
# Verification outcome
# ---------------------------------------------------------------------------

def _check_thresholds(metrics: Dict[str, float], thresholds: Dict) -> str:
    """
    Compare *metrics* against *thresholds*.

    Returns:
        "PASS"         — all enabled thresholds are satisfied
        "FAIL"         — at least one threshold is violated
        "INCONCLUSIVE" — metrics dict is empty or all thresholds are None
    """
    checks: List[bool] = []

    t_min_acc = thresholds.get("min_unlearned_global_accuracy")
    if t_min_acc is not None and "unlearned_global_accuracy" in metrics:
        checks.append(metrics["unlearned_global_accuracy"] >= t_min_acc)

    t_max_drop = thresholds.get("max_global_accuracy_drop")
    if (
        t_max_drop is not None
        and "original_global_accuracy" in metrics
        and "unlearned_global_accuracy" in metrics
    ):
        drop = metrics["original_global_accuracy"] - metrics["unlearned_global_accuracy"]
        checks.append(drop <= t_max_drop)

    t_max_l2 = thresholds.get("max_weight_divergence_l2")
    if t_max_l2 is not None and "weight_divergence_mean_l2" in metrics:
        checks.append(metrics["weight_divergence_mean_l2"] <= t_max_l2)

    t_max_agree = thresholds.get("max_prediction_agreement")
    if t_max_agree is not None and "prediction_agreement_forget_set" in metrics:
        checks.append(metrics["prediction_agreement_forget_set"] <= t_max_agree)

    if not checks:
        return "INCONCLUSIVE"
    return "PASS" if all(checks) else "FAIL"


# ---------------------------------------------------------------------------
# Certificate generation
# ---------------------------------------------------------------------------

def generate_certificate(
    client_id: int,
    deletion_request_path: Path,
    original_model_path: Path,
    unlearned_model_path: Path,
    verification_metrics: Dict[str, float],
    method: str,
    event_sequence: int,
    retrain_model_path: Optional[Path] = None,
    thresholds: Optional[Dict] = None,
) -> Dict:
    """
    Generate a baseline unlearning certificate for one unlearning event.

    Args:
        client_id:               Zero-based client id.
        deletion_request_path:   Path to deletion_client_N.json.
        original_model_path:     Path to global_model_final.pt.
        unlearned_model_path:    Path to the unlearned model .pt file.
        verification_metrics:    Dict from compare_models() (or subset).
        method:                  "retrain" | "federaser" | other label.
        event_sequence:          Monotonically increasing event counter.
        retrain_model_path:      Optional path to retrain reference .pt.
        thresholds:              Override DEFAULT_THRESHOLDS. None = use
                                 defaults.

    Returns:
        Certificate dict. Save with save_certificate().
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS.copy()

    # --- Deterministic event_id: hash of (client_id, event_sequence, method) ---
    event_id_input = f"{client_id}:{event_sequence}:{method}"
    event_id = _sha256_bytes(event_id_input.encode("utf-8"))[:32]

    # --- Artifact hashes ---
    orig_hash     = hash_model_file(original_model_path)
    unlearned_hash = hash_model_file(unlearned_model_path)
    deletion_hash  = hash_deletion_request(deletion_request_path)
    client_hash    = hash_client_id(client_id)

    retrain_hash: Optional[str] = None
    if retrain_model_path is not None and Path(retrain_model_path).exists():
        retrain_hash = hash_model_file(retrain_model_path)

    # --- Verification outcome ---
    outcome = _check_thresholds(verification_metrics, thresholds)

    # --- Timestamp ---
    timestamp = datetime.now(tz=timezone.utc).isoformat()

    serialisable_metrics = {
        k: float(v)
        for k, v in verification_metrics.items()
        if not isinstance(v, bool) and isinstance(v, Real)
    }

    certificate = {
        "schema_version":        CERTIFICATE_SCHEMA_VERSION,
        "event_id":              event_id,
        "event_sequence":        event_sequence,
        "timestamp":             timestamp,
        "method":                method,
        "model_version":         MODEL_VERSION,
        "client_id_hash":        client_hash,
        "deletion_request_hash": deletion_hash,
        "original_model_hash":   orig_hash,
        "unlearned_model_hash":  unlearned_hash,
        "retrain_model_hash":    retrain_hash,
        "verification_metrics":  serialisable_metrics,
        "thresholds":            {
            k: v for k, v in thresholds.items()
        },
        "verification_outcome":  outcome,
    }

    return certificate


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_certificate(certificate: Dict, path: Path) -> None:
    """Persist a certificate dict to *path* as formatted JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(
            f"Certificate already exists at {path}. "
            "Pass a different path or delete the existing file."
        )
    with path.open("w") as f:
        json.dump(certificate, f, indent=2, sort_keys=True)


def load_certificate(path: Path) -> Dict:
    """Load and return a certificate dict from *path*."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Certificate not found: {path}")
    with path.open("r") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

REQUIRED_FIELDS = {
    "schema_version",
    "event_id",
    "event_sequence",
    "timestamp",
    "method",
    "client_id_hash",
    "deletion_request_hash",
    "original_model_hash",
    "unlearned_model_hash",
    "verification_metrics",
    "thresholds",
    "verification_outcome",
}


def validate_certificate(
    certificate: Dict,
    original_model_path: Optional[Path] = None,
    unlearned_model_path: Optional[Path] = None,
    deletion_request_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Validate a certificate's structural integrity and, optionally,
    re-verify its artifact hashes against the actual files.

    Structural checks:
      - All required fields present.
      - schema_version is a known version.
      - verification_outcome is one of the allowed values.
      - event_id length matches expected format.

    Hash re-verification (only when paths are provided):
      - original_model_hash matches hash_model_file(original_model_path).
      - unlearned_model_hash matches hash_model_file(unlearned_model_path).
      - deletion_request_hash matches hash_deletion_request(...).

    Returns:
        {
          "valid": bool,
          "errors": List[str],       # empty if valid
          "warnings": List[str],     # non-fatal observations
          "hash_checks": Dict,       # "original"|"unlearned"|"deletion" -> bool|None
        }
    """
    errors:   List[str] = []
    warnings: List[str] = []
    hash_checks: Dict[str, Optional[bool]] = {
        "original":  None,
        "unlearned": None,
        "deletion":  None,
    }

    # --- Structural checks ---
    missing = REQUIRED_FIELDS - set(certificate.keys())
    if missing:
        errors.append(f"Missing required fields: {sorted(missing)}")

    if "schema_version" in certificate:
        if certificate["schema_version"] != CERTIFICATE_SCHEMA_VERSION:
            errors.append(
                f"schema_version '{certificate['schema_version']}' != "
                f"supported version '{CERTIFICATE_SCHEMA_VERSION}'"
            )

    if "verification_outcome" in certificate:
        allowed = {"PASS", "FAIL", "INCONCLUSIVE"}
        if certificate["verification_outcome"] not in allowed:
            errors.append(
                f"verification_outcome must be one of {allowed}, "
                f"got '{certificate['verification_outcome']}'"
            )

    if "event_id" in certificate:
        if not isinstance(certificate["event_id"], str) or len(certificate["event_id"]) != 32:
            errors.append(
                f"event_id must be a 32-char hex string, "
                f"got '{certificate.get('event_id')}'"
            )

    if "verification_metrics" in certificate:
        if not isinstance(certificate["verification_metrics"], dict):
            errors.append("verification_metrics must be a dict")
    if "model_version" in certificate and (
        not isinstance(certificate["model_version"], str)
        or not certificate["model_version"]
    ):
        errors.append("model_version must be a non-empty string when present")

    # --- Hash re-verification ---
    if original_model_path is not None and "original_model_hash" in certificate:
        try:
            actual = hash_model_file(original_model_path)
            match  = actual == certificate["original_model_hash"]
            hash_checks["original"] = match
            if not match:
                errors.append(
                    f"original_model_hash mismatch: "
                    f"file={actual[:16]}… cert={certificate['original_model_hash'][:16]}…"
                )
        except FileNotFoundError as e:
            warnings.append(f"Cannot verify original model hash: {e}")

    if unlearned_model_path is not None and "unlearned_model_hash" in certificate:
        try:
            actual = hash_model_file(unlearned_model_path)
            match  = actual == certificate["unlearned_model_hash"]
            hash_checks["unlearned"] = match
            if not match:
                errors.append(
                    f"unlearned_model_hash mismatch: "
                    f"file={actual[:16]}… cert={certificate['unlearned_model_hash'][:16]}…"
                )
        except FileNotFoundError as e:
            warnings.append(f"Cannot verify unlearned model hash: {e}")

    if deletion_request_path is not None and "deletion_request_hash" in certificate:
        try:
            actual = hash_deletion_request(deletion_request_path)
            match  = actual == certificate["deletion_request_hash"]
            hash_checks["deletion"] = match
            if not match:
                errors.append(
                    f"deletion_request_hash mismatch: "
                    f"file={actual[:16]}… cert={certificate['deletion_request_hash'][:16]}…"
                )
        except FileNotFoundError as e:
            warnings.append(f"Cannot verify deletion request hash: {e}")

    return {
        "valid":       len(errors) == 0,
        "errors":      errors,
        "warnings":    warnings,
        "hash_checks": hash_checks,
    }

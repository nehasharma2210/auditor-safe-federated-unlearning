"""Ed25519 authentication for complete certificate snapshots."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

SIGNATURE_DOMAIN = b"auditor-safe-federated-unlearning/certificate/v1\x00"
REGISTRY_DOMAIN = b"auditor-safe-federated-unlearning/registry/v1\x00"
SIGNATURE_SCHEMA_VERSION = "1"
SIGNED_CERTIFICATE_FIELDS = {
    "event_id",
    "event_sequence",
    "timestamp",
    "method",
    "verification_outcome",
    "original_model_hash",
    "unlearned_model_hash",
    "model_version",
}


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def public_key_id(public_key: Ed25519PublicKey) -> str:
    raw_key = public_key.public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    return hashlib.sha256(raw_key).hexdigest()


def _read_private_key(path: Path) -> Ed25519PrivateKey:
    key = serialization.load_pem_private_key(path.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise TypeError("Configured signing key is not an Ed25519 private key")
    return key


def _read_public_key(path: Path) -> Ed25519PublicKey:
    key = serialization.load_pem_public_key(path.read_bytes())
    if not isinstance(key, Ed25519PublicKey):
        raise TypeError("Configured verification key is not an Ed25519 public key")
    return key


def load_or_create_signing_key(
    private_key_path: Path, public_key_path: Path
) -> Ed25519PrivateKey:
    """Load a signing key or create one without replacing existing key files."""
    private_key_path = Path(private_key_path)
    public_key_path = Path(public_key_path)
    private_key_path.parent.mkdir(parents=True, exist_ok=True)
    public_key_path.parent.mkdir(parents=True, exist_ok=True)

    if private_key_path.exists():
        private_key = _read_private_key(private_key_path)
    elif public_key_path.exists():
        raise FileNotFoundError(
            "Public key exists but private signing key is unavailable; "
            "refusing to generate a mismatched key"
        )
    else:
        private_key = Ed25519PrivateKey.generate()
        private_bytes = private_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        try:
            descriptor = os.open(
                str(private_key_path),
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
        except FileExistsError:
            private_key = _read_private_key(private_key_path)
        else:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(private_bytes)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.chmod(private_key_path, 0o600)
            except OSError:
                pass

    expected_public = private_key.public_key()
    expected_bytes = expected_public.public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    if public_key_path.exists():
        actual_public = _read_public_key(public_key_path)
        if public_key_id(actual_public) != public_key_id(expected_public):
            raise ValueError("Configured public and private signing keys do not match")
    else:
        try:
            with public_key_path.open("xb") as stream:
                stream.write(expected_bytes)
        except FileExistsError:
            actual_public = _read_public_key(public_key_path)
            if public_key_id(actual_public) != public_key_id(expected_public):
                raise ValueError(
                    "Concurrent public-key creation produced a mismatched key"
                )
    return private_key


def _validate_signing_fields(certificate: Mapping[str, Any]) -> None:
    schema = certificate.get("schema_version")
    is_hardened = schema in {"2.1-protected-hardened", "2.2-protected-zkp"}
    if is_hardened:
        required = {
            "event_id",
            "timestamp_bucket",
            "method",
            "verification_outcome",
            "artifact_commitments",
            "model_version",
        }
        missing = required - set(certificate)
        if missing:
            raise ValueError(f"Certificate is missing signed fields: {sorted(missing)}")
    else:
        missing = SIGNED_CERTIFICATE_FIELDS - set(certificate)
        if missing:
            raise ValueError(f"Certificate is missing signed fields: {sorted(missing)}")
        if not isinstance(certificate["event_sequence"], int) or isinstance(
            certificate["event_sequence"], bool
        ):
            raise ValueError("event_sequence must be an integer")
        if certificate["event_sequence"] < 1:
            raise ValueError("event_sequence must be positive")
    if not (
        "client_commitment" in certificate or "client_id_hash" in certificate
    ):
        raise ValueError("Certificate must bind a client commitment or client hash")
    if not (
        "metric_commitments" in certificate
        or "verification_metrics" in certificate
    ):
        raise ValueError("Certificate must include metric commitments or metrics")
    if not isinstance(certificate["event_id"], str) or not re.fullmatch(
        r"[0-9a-f]{32}", certificate["event_id"]
    ):
        raise ValueError("event_id must be a 32-character lowercase hex string")
    if not isinstance(certificate["model_version"], str) or not certificate[
        "model_version"
    ]:
        raise ValueError("model_version must be a non-empty identifier")


def _signed_payload(
    certificate: Mapping[str, Any], key_id: str, signed_at_utc: str
) -> bytes:
    envelope = {
        "certificate": dict(certificate),
        "key_id": key_id,
        "signed_at_utc": signed_at_utc,
    }
    return SIGNATURE_DOMAIN + canonical_json_bytes(envelope)


def create_signature_record(
    certificate: Mapping[str, Any], private_key: Ed25519PrivateKey
) -> dict[str, Any]:
    _validate_signing_fields(certificate)
    key_id = public_key_id(private_key.public_key())
    signed_at = datetime.now(timezone.utc).isoformat()
    certificate_bytes = canonical_json_bytes(dict(certificate))
    signature = private_key.sign(_signed_payload(certificate, key_id, signed_at))
    return {
        "schema_version": SIGNATURE_SCHEMA_VERSION,
        "algorithm": "Ed25519",
        "payload_format": "canonical-json-v1",
        "certificate_sha256": hashlib.sha256(certificate_bytes).hexdigest(),
        "key_id": key_id,
        "signed_at_utc": signed_at,
        "signature_b64": base64.b64encode(signature).decode("ascii"),
    }


def verify_signature_record(
    certificate: Mapping[str, Any],
    record: Mapping[str, Any],
    public_key: Ed25519PublicKey,
) -> None:
    """Raise on malformed or invalid signatures; verify the entire certificate."""
    if record.get("algorithm") != "Ed25519":
        raise ValueError("Unsupported signature algorithm")
    if record.get("payload_format") != "canonical-json-v1":
        raise ValueError("Unsupported signature payload format")
    _validate_signing_fields(certificate)

    expected_key_id = public_key_id(public_key)
    if record.get("key_id") != expected_key_id:
        raise ValueError("Signature key identifier does not match public key")
    certificate_digest = hashlib.sha256(
        canonical_json_bytes(dict(certificate))
    ).hexdigest()
    if record.get("certificate_sha256") != certificate_digest:
        raise ValueError("Certificate digest does not match signed snapshot")

    signed_at = record.get("signed_at_utc")
    if not isinstance(signed_at, str):
        raise ValueError("Signature timestamp is missing")
    try:
        parsed_timestamp = datetime.fromisoformat(signed_at.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("Signature timestamp is invalid") from error
    if parsed_timestamp.tzinfo is None:
        raise ValueError("Signature timestamp must include a timezone")
    try:
        signature = base64.b64decode(record["signature_b64"], validate=True)
    except (KeyError, ValueError) as error:
        raise ValueError("Signature encoding is invalid") from error
    public_key.verify(
        signature, _signed_payload(certificate, expected_key_id, signed_at)
    )


def signature_path_for_certificate(
    certificate_path: Path, project_root: Path
) -> Path:
    relative_path = Path(certificate_path).resolve().relative_to(
        Path(project_root).resolve()
    )
    safe_name = hashlib.sha256(relative_path.as_posix().encode("utf-8")).hexdigest()[
        :20
    ]
    return Path(project_root) / "certificates" / "signatures" / (
        safe_name + ".ed25519.json"
    )


def sign_certificate_file(
    certificate_path: Path,
    project_root: Path,
    private_key: Ed25519PrivateKey,
) -> Path:
    certificate_path = Path(certificate_path)
    with certificate_path.open("r", encoding="utf-8") as stream:
        certificate = json.load(stream)
    if not isinstance(certificate, dict):
        raise ValueError("Certificate JSON must contain an object")

    sidecar_path = signature_path_for_certificate(certificate_path, project_root)
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    if sidecar_path.exists():
        with sidecar_path.open("r", encoding="utf-8") as stream:
            existing_record = json.load(stream)
        verify_signature_record(certificate, existing_record, private_key.public_key())
        return sidecar_path

    record = create_signature_record(certificate, private_key)
    with sidecar_path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return sidecar_path


def verify_certificate_file(
    certificate_path: Path,
    project_root: Path,
    public_key_path: Path,
) -> None:
    """Verify a new canonical sidecar or a legacy raw-snapshot sidecar."""
    certificate_path = Path(certificate_path)
    sidecar_path = signature_path_for_certificate(certificate_path, project_root)
    with certificate_path.open("rb") as stream:
        raw_certificate = stream.read()
    try:
        certificate = json.loads(raw_certificate)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Certificate file is not valid UTF-8 JSON") from error
    if not isinstance(certificate, dict):
        raise ValueError("Certificate JSON must contain an object")
    with sidecar_path.open("r", encoding="utf-8") as stream:
        record = json.load(stream)
    public_key = _read_public_key(Path(public_key_path))

    if record.get("payload_format") == "canonical-json-v1":
        verify_signature_record(certificate, record, public_key)
        return

    if record.get("algorithm") != "Ed25519":
        raise ValueError("Unsupported legacy signature algorithm")
    raw_digest = hashlib.sha256(raw_certificate).hexdigest()
    if record.get("sha256") != raw_digest:
        raise ValueError("Legacy certificate digest does not match snapshot")
    if record.get("public_key_path") not in (None, "certificates/public/ed25519_public.pem"):
        raise ValueError("Unexpected legacy public-key reference")
    signature_value = record.get("signature_b64")
    if not isinstance(signature_value, str):
        raise ValueError("Legacy signature is missing")
    try:
        signature = base64.b64decode(signature_value, validate=True)
    except ValueError as error:
        raise ValueError("Legacy signature encoding is invalid") from error
    public_key.verify(signature, raw_certificate)


def ensure_certificate_freshness(certificates: list[Mapping[str, Any]]) -> None:
    """Reject duplicate/replayed event identifiers, sequences, or regressing times."""
    seen_ids: set[str] = set()
    seen_sequences: set[int] = set()
    parsed: list[tuple[int, datetime]] = []
    for certificate in certificates:
        event_id = certificate.get("event_id")
        sequence = certificate.get("event_sequence")
        timestamp = certificate.get("timestamp")
        if not isinstance(event_id, str) or not re.fullmatch(r"[0-9a-f]{32}", event_id):
            raise ValueError("Certificate has an invalid event_id")
        if event_id in seen_ids:
            raise ValueError(f"Replayed event_id: {event_id}")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
            raise ValueError("Certificate has an invalid event_sequence")
        if sequence in seen_sequences:
            raise ValueError(f"Duplicate event_sequence: {sequence}")
        if not isinstance(timestamp, str):
            raise ValueError("Certificate timestamp is missing")
        try:
            event_time = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("Certificate timestamp is invalid") from error
        if event_time.tzinfo is None:
            raise ValueError("Certificate timestamp must include a timezone")
        seen_ids.add(event_id)
        seen_sequences.add(sequence)
        parsed.append((sequence, event_time))

    parsed.sort(key=lambda item: item[0])
    for previous, current in zip(parsed, parsed[1:]):
        if current[1] < previous[1]:
            raise ValueError("Certificate timestamps regress with event sequence")

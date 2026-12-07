"""Signed hash-chain witness for append-only certificate event logs."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Mapping

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from certificates.authentication import (
    REGISTRY_DOMAIN,
    canonical_json_bytes,
    public_key_id,
)

GENESIS_HASH = "0" * 64
CHECKPOINT_SCHEMA_VERSION = "1"
CHECKPOINT_DOMAIN = b"auditor-safe-federated-unlearning/registry-checkpoint/v1\x00"


class RegistryIntegrityError(ValueError):
    """Raised when a registry chain is incomplete, reordered, or unauthentic."""


def _event_payload(
    sequence: int,
    event_id: str,
    certificate_sha256: str,
    previous_hash: str,
) -> dict[str, Any]:
    return {
        "event_sequence": sequence,
        "event_id": event_id,
        "certificate_sha256": certificate_sha256,
        "previous_entry_hash": previous_hash,
    }


def _entry_hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(dict(payload))).hexdigest()


def _entry_signature_payload(payload: Mapping[str, Any], key_id: str) -> bytes:
    return REGISTRY_DOMAIN + canonical_json_bytes(
        {"entry": dict(payload), "key_id": key_id}
    )


def _checkpoint_signature_payload(checkpoint: Mapping[str, Any]) -> bytes:
    unsigned_checkpoint = {
        key: value for key, value in checkpoint.items() if key != "signature_b64"
    }
    return CHECKPOINT_DOMAIN + canonical_json_bytes(unsigned_checkpoint)


def _merkle_hash_pair(left_hex: str, right_hex: str) -> str:
    return hashlib.sha256(
        b"auditor-safe-fl/merkle-node/v1:" + left_hex.encode("ascii") + b":" + right_hex.encode("ascii")
    ).hexdigest()


def compute_merkle_root(leaf_digests: list[str] | tuple[str, ...]) -> str:
    """Compute a deterministic SHA-256 binary Merkle root over 64-hex digests."""
    if not leaf_digests:
        return GENESIS_HASH
    level = list(leaf_digests)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        level = [
            _merkle_hash_pair(level[i], level[i + 1]) for i in range(0, len(level), 2)
        ]
    return level[0]


def generate_merkle_inclusion_proof(
    leaf_digests: list[str] | tuple[str, ...], index: int
) -> list[dict[str, str]]:
    """Return O(log n) sibling hashes needed to prove inclusion of leaf at `index`."""
    if not leaf_digests or index < 0 or index >= len(leaf_digests):
        raise ValueError("index out of range for Merkle tree")
    proof: list[dict[str, str]] = []
    idx = index
    level = list(leaf_digests)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        sibling_idx = idx ^ 1
        position = "right" if sibling_idx > idx else "left"
        proof.append({"position": position, "hash": level[sibling_idx]})
        level = [
            _merkle_hash_pair(level[i], level[i + 1]) for i in range(0, len(level), 2)
        ]
        idx //= 2
    return proof


def verify_merkle_inclusion_proof(
    leaf_digest: str,
    proof: list[Mapping[str, str]],
    expected_root: str,
) -> bool:
    """Verify an O(log n) Merkle inclusion proof against a signed checkpoint root."""
    cur = leaf_digest
    for step in proof:
        sibling = step.get("hash", "")
        pos = step.get("position")
        if pos == "right":
            cur = _merkle_hash_pair(cur, sibling)
        elif pos == "left":
            cur = _merkle_hash_pair(sibling, cur)
        else:
            return False
    return cur == expected_root


def _checkpoint_path_for_log(path: Path) -> Path:
    return Path(f"{path}.checkpoint.json")


@contextmanager
def _exclusive_registry_lock(path: Path) -> Generator[None, None, None]:
    lock_path = Path(f"{path}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if platform.system() == "Windows":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            stream.seek(0)
            if platform.system() == "Windows":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not Path(path).exists():
        return records
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                raise RegistryIntegrityError(
                    f"Blank registry record at line {line_number}"
                )
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise RegistryIntegrityError(
                    f"Malformed registry record at line {line_number}"
                ) from error
            if not isinstance(record, dict):
                raise RegistryIntegrityError(
                    f"Registry record at line {line_number} is not an object"
                )
            records.append(record)
    return records


def _verify_record_signature(
    record: Mapping[str, Any],
    payload: Mapping[str, Any],
    public_key: Ed25519PublicKey,
    record_number: int,
) -> None:
    if record.get("key_id") != public_key_id(public_key):
        raise RegistryIntegrityError(
            f"Registry signing-key identifier is invalid at record {record_number}"
        )
    try:
        signature = base64.b64decode(record["signature_b64"], validate=True)
        public_key.verify(
            signature, _entry_signature_payload(payload, record["key_id"])
        )
    except (KeyError, TypeError, ValueError, InvalidSignature) as error:
        raise RegistryIntegrityError(
            f"Registry signature is invalid at record {record_number}"
        ) from error


def _verify_checkpoint_mapping(
    checkpoint: Mapping[str, Any], public_key: Ed25519PublicKey
) -> dict[str, Any]:
    if checkpoint.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise RegistryIntegrityError("Unsupported registry checkpoint schema")
    if checkpoint.get("algorithm") != "Ed25519":
        raise RegistryIntegrityError("Unsupported registry checkpoint algorithm")
    if checkpoint.get("key_id") != public_key_id(public_key):
        raise RegistryIntegrityError("Registry checkpoint signing key is invalid")

    created_at = checkpoint.get("created_at_utc")
    if not isinstance(created_at, str):
        raise RegistryIntegrityError("Registry checkpoint timestamp is missing")
    try:
        parsed_timestamp = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except ValueError as error:
        raise RegistryIntegrityError(
            "Registry checkpoint timestamp is invalid"
        ) from error
    if parsed_timestamp.tzinfo is None:
        raise RegistryIntegrityError(
            "Registry checkpoint timestamp must include a timezone"
        )

    entry_count = checkpoint.get("entry_count")
    if isinstance(entry_count, bool) or not isinstance(entry_count, int) or entry_count < 0:
        raise RegistryIntegrityError("Registry checkpoint entry_count is invalid")
    head_hash = checkpoint.get("head_hash")
    if not isinstance(head_hash, str) or len(head_hash) != 64:
        raise RegistryIntegrityError("Registry checkpoint head_hash is invalid")
    if any(character not in "0123456789abcdef" for character in head_hash):
        raise RegistryIntegrityError("Registry checkpoint head_hash is invalid")

    first_sequence = checkpoint.get("first_sequence")
    last_sequence = checkpoint.get("last_sequence")
    if entry_count == 0:
        if first_sequence is not None or last_sequence is not None:
            raise RegistryIntegrityError("Empty checkpoint has sequence values")
        if head_hash != GENESIS_HASH:
            raise RegistryIntegrityError("Empty checkpoint has a non-genesis head")
    elif (
        isinstance(first_sequence, bool)
        or not isinstance(first_sequence, int)
        or first_sequence < 1
        or isinstance(last_sequence, bool)
        or not isinstance(last_sequence, int)
        or last_sequence < first_sequence
        or last_sequence - first_sequence + 1 != entry_count
    ):
        raise RegistryIntegrityError("Registry checkpoint sequence range is invalid")

    try:
        signature = base64.b64decode(checkpoint["signature_b64"], validate=True)
        public_key.verify(signature, _checkpoint_signature_payload(checkpoint))
    except (KeyError, TypeError, ValueError, InvalidSignature) as error:
        raise RegistryIntegrityError("Registry checkpoint signature is invalid") from error
    return dict(checkpoint)


def verify_registry_checkpoint(
    checkpoint_path: Path, public_key: Ed25519PublicKey
) -> dict[str, Any]:
    try:
        with Path(checkpoint_path).open("r", encoding="utf-8") as stream:
            checkpoint = json.load(stream)
    except (OSError, json.JSONDecodeError) as error:
        raise RegistryIntegrityError("Cannot read registry checkpoint") from error
    if not isinstance(checkpoint, dict):
        raise RegistryIntegrityError("Registry checkpoint is not an object")
    return _verify_checkpoint_mapping(checkpoint, public_key)


def create_registry_checkpoint(
    path: Path, private_key: Ed25519PrivateKey
) -> dict[str, Any]:
    """Sign the current chain head, including its length, sequence range, and Merkle root."""
    records = _load_records(Path(path))
    state = verify_registry_log(path, private_key.public_key())
    merkle_root = compute_merkle_root([r["certificate_sha256"] for r in records])
    checkpoint: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "algorithm": "Ed25519",
        "key_id": public_key_id(private_key.public_key()),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "entry_count": len(records),
        "first_sequence": state["first_sequence"],
        "last_sequence": state["last_sequence"],
        "head_hash": state["head_hash"],
        "merkle_root": merkle_root,
    }
    checkpoint["signature_b64"] = base64.b64encode(
        private_key.sign(_checkpoint_signature_payload(checkpoint))
    ).decode("ascii")
    return checkpoint


def _sign_checkpoint_from_state(
    *,
    entry_count: int,
    first_sequence: int | None,
    last_sequence: int | None,
    head_hash: str,
    merkle_root: str | None,
    private_key: Ed25519PrivateKey,
) -> dict[str, Any]:
    checkpoint: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "algorithm": "Ed25519",
        "key_id": public_key_id(private_key.public_key()),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "entry_count": entry_count,
        "first_sequence": first_sequence,
        "last_sequence": last_sequence,
        "head_hash": head_hash,
    }
    if merkle_root is not None:
        checkpoint["merkle_root"] = merkle_root
    checkpoint["signature_b64"] = base64.b64encode(
        private_key.sign(_checkpoint_signature_payload(checkpoint))
    ).decode("ascii")
    return checkpoint


def _write_checkpoint_dict(checkpoint_path: Path, checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=checkpoint_path.parent,
            prefix=".checkpoint-",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(dict(checkpoint), stream, sort_keys=True, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(6):
            try:
                os.replace(temporary_path, checkpoint_path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return dict(checkpoint)


def _write_checkpoint(
    log_path: Path, checkpoint_path: Path, private_key: Ed25519PrivateKey
) -> dict[str, Any]:
    checkpoint = create_registry_checkpoint(log_path, private_key)
    return _write_checkpoint_dict(checkpoint_path, checkpoint)


def verify_registry_log(
    path: Path,
    public_key: Ed25519PublicKey,
    *,
    expected_head_hash: str | None = None,
    checkpoint_path: Path | None = None,
    checkpoint: Mapping[str, Any] | None = None,
    certificates_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    records = _load_records(path)
    previous_hash = GENESIS_HASH
    previous_sequence: int | None = None
    first_sequence: int | None = None
    seen_ids: set[str] = set()

    for index, record in enumerate(records):
        payload = {
            key: record.get(key)
            for key in (
                "event_sequence",
                "event_id",
                "certificate_sha256",
                "previous_entry_hash",
            )
        }
        sequence = payload["event_sequence"]
        event_id = payload["event_id"]
        certificate_digest = payload["certificate_sha256"]
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
            raise RegistryIntegrityError(f"Invalid event sequence at record {index + 1}")
        if previous_sequence is not None and sequence != previous_sequence + 1:
            raise RegistryIntegrityError("Registry sequence gap, deletion, or reordering")
        if (
            not isinstance(event_id, str)
            or len(event_id) != 32
            or any(character not in "0123456789abcdef" for character in event_id)
            or event_id in seen_ids
        ):
            raise RegistryIntegrityError("Invalid or duplicate event identifier")
        if (
            not isinstance(certificate_digest, str)
            or len(certificate_digest) != 64
            or any(character not in "0123456789abcdef" for character in certificate_digest)
        ):
            raise RegistryIntegrityError("Registry certificate digest is invalid")
        if payload["previous_entry_hash"] != previous_hash:
            raise RegistryIntegrityError("Registry hash-chain link is invalid")

        calculated_hash = _entry_hash(payload)
        if record.get("entry_hash") != calculated_hash:
            raise RegistryIntegrityError("Registry entry hash is invalid")
        _verify_record_signature(record, payload, public_key, index + 1)

        if certificates_by_id is not None:
            certificate = certificates_by_id.get(event_id)
            if certificate is None:
                raise RegistryIntegrityError(
                    f"Certificate for event {event_id} is unavailable"
                )
            if (
                certificate.get("event_id") != event_id
                or isinstance(certificate.get("event_sequence"), bool)
                or not isinstance(certificate.get("event_sequence"), int)
                or certificate.get("event_sequence") != sequence
            ):
                raise RegistryIntegrityError(
                    f"Certificate event identity differs at record {index + 1}"
                )
            actual_digest = hashlib.sha256(
                canonical_json_bytes(dict(certificate))
            ).hexdigest()
            if actual_digest != certificate_digest:
                raise RegistryIntegrityError(
                    f"Certificate digest differs at record {index + 1}"
                )

        first_sequence = sequence if first_sequence is None else first_sequence
        seen_ids.add(event_id)
        previous_hash = calculated_hash
        previous_sequence = sequence

    if expected_head_hash is not None and previous_hash != expected_head_hash:
        raise RegistryIntegrityError("Registry head differs from trusted checkpoint")

    if checkpoint_path is not None and checkpoint is not None:
        raise ValueError("Provide checkpoint_path or checkpoint, not both")
    if checkpoint_path is not None:
        checkpoint = verify_registry_checkpoint(checkpoint_path, public_key)
    if checkpoint is not None:
        checked_checkpoint = _verify_checkpoint_mapping(checkpoint, public_key)
        if (
            checked_checkpoint["entry_count"] != len(records)
            or checked_checkpoint["head_hash"] != previous_hash
            or checked_checkpoint["first_sequence"] != first_sequence
            or checked_checkpoint["last_sequence"] != previous_sequence
        ):
            raise RegistryIntegrityError(
                "Registry log differs from signed head checkpoint"
            )

    return {
        "valid": True,
        "event_count": len(records),
        "head_hash": previous_hash,
        "first_sequence": first_sequence,
        "last_sequence": previous_sequence,
    }


def _append_registry_event_locked(
    path: Path,
    certificate: Mapping[str, Any],
    private_key: Ed25519PrivateKey,
    checkpoint_path: Path,
    *,
    incremental: bool = False,
) -> dict[str, Any]:
    sequence = certificate.get("event_sequence")
    event_id = certificate.get("event_id")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
        raise ValueError("event_sequence must be a positive integer")
    if not isinstance(event_id, str) or len(event_id) != 32 or any(
        character not in "0123456789abcdef" for character in event_id
    ):
        raise ValueError("event_id must be a 32-character lowercase hex identifier")
    certificate_digest = hashlib.sha256(
        canonical_json_bytes(dict(certificate))
    ).hexdigest()
    path = Path(path)
    checkpoint_path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    public_key = private_key.public_key()
    if incremental and path.exists() and checkpoint_path.exists():
        ckpt = verify_registry_checkpoint(checkpoint_path, public_key)
        last_seq = ckpt["last_sequence"]
        if last_seq is None or sequence != last_seq + 1:
            # Fall back to full validation for idempotency or error checks
            incremental = False
        else:
            previous_hash = ckpt["head_hash"]
            payload = _event_payload(sequence, event_id, certificate_digest, previous_hash)
            key_id = public_key_id(public_key)
            record = {
                **payload,
                "entry_hash": _entry_hash(payload),
                "key_id": key_id,
                "signature_b64": base64.b64encode(
                    private_key.sign(_entry_signature_payload(payload, key_id))
                ).decode("ascii"),
            }
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
                stream.flush()
            new_ckpt = _sign_checkpoint_from_state(
                entry_count=int(ckpt["entry_count"]) + 1,
                first_sequence=ckpt["first_sequence"],
                last_sequence=sequence,
                head_hash=record["entry_hash"],
                merkle_root=None,  # Recompute via create_registry_checkpoint when batch-sealing
                private_key=private_key,
            )
            _write_checkpoint_dict(checkpoint_path, new_ckpt)
            return record

    records = _load_records(path)
    if records:
        state = verify_registry_log(
            path,
            public_key,
            checkpoint_path=checkpoint_path if checkpoint_path.exists() else None,
        )
        if sequence <= state["last_sequence"]:
            for record in records:
                if (
                    record["event_sequence"] == sequence
                    and record["event_id"] == event_id
                    and record["certificate_sha256"] == certificate_digest
                ):
                    if not checkpoint_path.exists():
                        _write_checkpoint(path, checkpoint_path, private_key)
                    return record
            raise RegistryIntegrityError("Event sequence is reused or out of order")
        if sequence != state["last_sequence"] + 1:
            raise RegistryIntegrityError("New event would create a sequence gap")
        if any(record.get("event_id") == event_id for record in records):
            raise RegistryIntegrityError("Event identifier is reused")
        previous_hash = state["head_hash"]
    else:
        previous_hash = GENESIS_HASH

    payload = _event_payload(sequence, event_id, certificate_digest, previous_hash)
    key_id = public_key_id(public_key)
    record = {
        **payload,
        "entry_hash": _entry_hash(payload),
        "key_id": key_id,
        "signature_b64": base64.b64encode(
            private_key.sign(_entry_signature_payload(payload, key_id))
        ).decode("ascii"),
    }
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    _write_checkpoint(path, checkpoint_path, private_key)
    return record


def append_registry_event(
    path: Path,
    certificate: Mapping[str, Any],
    private_key: Ed25519PrivateKey,
    *,
    checkpoint_path: Path | None = None,
    incremental: bool = False,
) -> dict[str, Any]:
    """Append one signed event and atomically refresh the signed head checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    actual_checkpoint_path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else _checkpoint_path_for_log(path)
    )
    with _exclusive_registry_lock(path):
        return _append_registry_event_locked(
            path,
            certificate,
            private_key,
            actual_checkpoint_path,
            incremental=incremental,
        )

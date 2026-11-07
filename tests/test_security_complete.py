"""Adversarial tests for certificate authentication and commitment handling."""

from __future__ import annotations

import base64
import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import torch
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from torch.utils.data import TensorDataset

from certificates.authentication import (
    create_signature_record,
    ensure_certificate_freshness,
    verify_signature_record,
)
from certificates.commitments import (
    _metric_commitment,
    commit_client_id,
    open_metric_commitments,
    verify_client_commitment,
    verify_metric_commitment,
)
from certificates.independent_verifier import (
    calibrate_reference_thresholds,
    compare_model_checkpoints,
    create_reference_attestation,
    verify_reference_evidence,
)
from certificates.registry_integrity import (
    RegistryIntegrityError,
    append_registry_event,
    verify_registry_checkpoint,
    verify_registry_log,
)

SECURITY_CASES = {
    "test_01_modified_verification_outcome": {
        "expected": "Rejected",
        "threat_model": "Certificate collector",
        "explanation": "The signature binds the published verification outcome.",
    },
    "test_02_modified_client_commitment": {
        "expected": "Rejected",
        "threat_model": "Certificate collector",
        "explanation": "The complete protected certificate is authenticated.",
    },
    "test_03_modified_metric_commitment": {
        "expected": "Rejected",
        "threat_model": "Certificate collector",
        "explanation": "A changed commitment changes the signed certificate digest.",
    },
    "test_04_modified_event_id": {
        "expected": "Rejected",
        "threat_model": "Cross-event linkage attacker",
        "explanation": "The opaque event identifier is included in the signed payload.",
    },
    "test_05_modified_event_sequence": {
        "expected": "Rejected",
        "threat_model": "Replay attacker",
        "explanation": "The monotonic event sequence is included in the signed payload.",
    },
    "test_06_modified_timestamp": {
        "expected": "Rejected",
        "threat_model": "Certificate collector",
        "explanation": "The event timestamp is part of the authenticated certificate.",
    },
    "test_07_modified_model_version": {
        "expected": "Rejected",
        "threat_model": "Malicious server",
        "explanation": "The model version is included in the authenticated certificate.",
    },
    "test_08_wrong_hmac_key": {
        "expected": "Rejected",
        "threat_model": "Commitment verifier with an incorrect key",
        "explanation": "A client commitment cannot be opened with a different salt.",
    },
    "test_09_wrong_ed25519_public_key": {
        "expected": "Rejected",
        "threat_model": "Independent auditor",
        "explanation": "A signature is accepted only under its matching public key.",
    },
    "test_10_invalid_ed25519_signature": {
        "expected": "Rejected",
        "threat_model": "Certificate collector",
        "explanation": "An invalid detached signature raises InvalidSignature.",
    },
    "test_11_replayed_certificate": {
        "expected": "Rejected",
        "threat_model": "Replay attacker",
        "explanation": "Event identifiers and sequence numbers must be unique.",
    },
    "test_12_duplicate_event_sequence": {
        "expected": "Rejected",
        "threat_model": "Malicious server",
        "explanation": "Two certificates cannot claim the same event sequence.",
    },
    "test_13_deleted_registry_entry": {
        "expected": "Rejected",
        "threat_model": "Registry modifier",
        "explanation": "A missing entry breaks the chain or trusted-head checkpoint.",
    },
    "test_14_reordered_events": {
        "expected": "Rejected",
        "threat_model": "Registry modifier",
        "explanation": "Reordering breaks the sequence, chain link, and signature.",
    },
    "test_15_incorrect_client_opening": {
        "expected": "Rejected",
        "threat_model": "Commitment opener",
        "explanation": "A commitment opened for a different client does not match.",
    },
    "test_16_incorrect_metric_opening": {
        "expected": "Rejected",
        "threat_model": "Commitment opener",
        "explanation": "A changed metric value does not match its commitment.",
    },
    "test_17_incorrect_salt": {
        "expected": "Rejected",
        "threat_model": "Commitment opener",
        "explanation": "A commitment opened with an incorrect salt does not match.",
    },
    "test_18_partial_opening": {
        "expected": "Rejected",
        "threat_model": "Commitment opener",
        "explanation": "Strict opening requires every committed metric exactly once.",
    },
    "test_19_malicious_server_forge": {
        "expected": "Rejected",
        "threat_model": "Malicious server without the trusted signing key",
        "explanation": "A fabricated PASS outcome cannot be substituted into a signed certificate.",
    },
    "test_20_unauthorized_certificate_modification": {
        "expected": "Rejected",
        "threat_model": "Unauthorized certificate modifier",
        "explanation": "Any changed certificate field invalidates the signed snapshot.",
    },
}


def _certificate(
    *,
    sequence: int = 1,
    event_id: str | None = None,
    timestamp: str | None = None,
) -> tuple[dict, str]:
    salt = bytes(range(32))
    salt_hex = salt.hex()
    metrics = {"retained_accuracy": 0.75, "forgetting_score": 0.1}
    certificate = {
        "schema_version": "2.0-protected",
        "event_id": event_id or f"{sequence:032x}",
        "event_sequence": sequence,
        "timestamp": timestamp
        or datetime(2026, 1, 1, tzinfo=timezone.utc).isoformat(),
        "method": "federaser",
        "model_version": "cifar10-cnn-v1",
        "client_commitment": commit_client_id(3, salt),
        "deletion_request_hash": "1" * 64,
        "original_model_hash": "2" * 64,
        "unlearned_model_hash": "3" * 64,
        "metric_commitments": {
            name: _metric_commitment(name, value, salt_hex)
            for name, value in metrics.items()
        },
        "verification_outcome": "PASS",
    }
    return certificate, salt_hex


def _signed_fixture():
    certificate, salt_hex = _certificate()
    private_key = Ed25519PrivateKey.generate()
    record = create_signature_record(certificate, private_key)
    return certificate, salt_hex, private_key, record


def _assert_rejected(certificate, record, public_key):
    with pytest.raises((ValueError, InvalidSignature)):
        verify_signature_record(certificate, record, public_key)


def test_01_modified_verification_outcome():
    certificate, _, key, record = _signed_fixture()
    altered = copy.deepcopy(certificate)
    altered["verification_outcome"] = "FAIL"
    _assert_rejected(altered, record, key.public_key())


def test_02_modified_client_commitment():
    certificate, _, key, record = _signed_fixture()
    altered = copy.deepcopy(certificate)
    altered["client_commitment"] = "f" * 64
    _assert_rejected(altered, record, key.public_key())


def test_03_modified_metric_commitment():
    certificate, _, key, record = _signed_fixture()
    altered = copy.deepcopy(certificate)
    altered["metric_commitments"]["retained_accuracy"] = "f" * 64
    _assert_rejected(altered, record, key.public_key())


def test_04_modified_event_id():
    certificate, _, key, record = _signed_fixture()
    altered = copy.deepcopy(certificate)
    altered["event_id"] = "f" * 32
    _assert_rejected(altered, record, key.public_key())


def test_05_modified_event_sequence():
    certificate, _, key, record = _signed_fixture()
    altered = copy.deepcopy(certificate)
    altered["event_sequence"] = 2
    _assert_rejected(altered, record, key.public_key())


def test_06_modified_timestamp():
    certificate, _, key, record = _signed_fixture()
    altered = copy.deepcopy(certificate)
    altered["timestamp"] = "2026-01-02T00:00:00+00:00"
    _assert_rejected(altered, record, key.public_key())


def test_07_modified_model_version():
    certificate, _, key, record = _signed_fixture()
    altered = copy.deepcopy(certificate)
    altered["model_version"] = "different-cnn"
    _assert_rejected(altered, record, key.public_key())


def test_08_wrong_hmac_key():
    certificate, salt_hex = _certificate()
    assert not verify_client_commitment(
        3, certificate["client_commitment"], b"x" * 32
    )
    assert salt_hex != (b"x" * 32).hex()


def test_09_wrong_ed25519_public_key():
    certificate, _, _, record = _signed_fixture()
    wrong_key = Ed25519PrivateKey.generate().public_key()
    with pytest.raises(ValueError, match="key identifier"):
        verify_signature_record(certificate, record, wrong_key)


def test_10_invalid_ed25519_signature():
    certificate, _, key, record = _signed_fixture()
    altered_record = dict(record)
    altered_record["signature_b64"] = base64.b64encode(b"\x00" * 64).decode("ascii")
    with pytest.raises(InvalidSignature):
        verify_signature_record(certificate, altered_record, key.public_key())


def test_signature_rejects_missing_required_field():
    certificate, _, key, record = _signed_fixture()
    del certificate["model_version"]

    with pytest.raises(ValueError, match="missing signed fields"):
        verify_signature_record(certificate, record, key.public_key())


def test_11_replayed_certificate():
    certificate, _ = _certificate()
    with pytest.raises(ValueError, match="Replayed"):
        ensure_certificate_freshness([certificate, certificate])


def test_12_duplicate_event_sequence():
    first, _ = _certificate(sequence=1)
    second, _ = _certificate(
        sequence=1,
        event_id="a" * 32,
        timestamp=(datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat(),
    )
    with pytest.raises(ValueError, match="Duplicate event_sequence"):
        ensure_certificate_freshness([first, second])


def test_13_deleted_registry_entry(tmp_path: Path):
    key = Ed25519PrivateKey.generate()
    log_path = tmp_path / "events.jsonl"
    records = []
    for sequence in range(1, 4):
        certificate, _ = _certificate(sequence=sequence)
        records.append(append_registry_event(log_path, certificate, key))
    log_path.write_text(
        json.dumps(records[0]) + "\n" + json.dumps(records[2]) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RegistryIntegrityError):
        verify_registry_log(
            log_path, key.public_key(), expected_head_hash=records[-1]["entry_hash"]
        )


def test_14_reordered_events(tmp_path: Path):
    key = Ed25519PrivateKey.generate()
    log_path = tmp_path / "events.jsonl"
    records = []
    for sequence in range(1, 4):
        certificate, _ = _certificate(sequence=sequence)
        records.append(append_registry_event(log_path, certificate, key))
    log_path.write_text(
        "\n".join(json.dumps(item) for item in reversed(records)) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RegistryIntegrityError):
        verify_registry_log(log_path, key.public_key())


def test_registry_checkpoint_detects_tail_deletion(tmp_path: Path):
    key = Ed25519PrivateKey.generate()
    log_path = tmp_path / "events.jsonl"
    checkpoint_path = tmp_path / "events.checkpoint.json"
    records = []
    for sequence in range(1, 4):
        certificate, _ = _certificate(sequence=sequence)
        records.append(append_registry_event(log_path, certificate, key))

    log_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records[:-1]),
        encoding="utf-8",
    )
    with pytest.raises(RegistryIntegrityError, match="checkpoint"):
        verify_registry_log(
            log_path, key.public_key(), checkpoint_path=checkpoint_path
        )


def test_registry_rejects_inserted_unsigned_entry(tmp_path: Path):
    key = Ed25519PrivateKey.generate()
    log_path = tmp_path / "events.jsonl"
    records = []
    for sequence in range(1, 3):
        certificate, _ = _certificate(sequence=sequence)
        records.append(append_registry_event(log_path, certificate, key))

    inserted = copy.deepcopy(records[1])
    log_path.write_text(
        "\n".join(
            json.dumps(record) for record in (records[0], inserted, records[1])
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RegistryIntegrityError):
        verify_registry_log(log_path, key.public_key())


def test_registry_rejects_certificate_digest_mismatch(tmp_path: Path):
    key = Ed25519PrivateKey.generate()
    log_path = tmp_path / "events.jsonl"
    certificate, _ = _certificate()
    record = append_registry_event(log_path, certificate, key)
    altered_certificate = copy.deepcopy(certificate)
    altered_certificate["verification_outcome"] = "FAIL"

    with pytest.raises(RegistryIntegrityError, match="digest"):
        verify_registry_log(
            log_path,
            key.public_key(),
            certificates_by_id={record["event_id"]: altered_certificate},
        )


def test_registry_append_rejects_malformed_event_id_without_writing(tmp_path: Path):
    key = Ed25519PrivateKey.generate()
    log_path = tmp_path / "events.jsonl"
    certificate, _ = _certificate(event_id="g" * 32)

    with pytest.raises(ValueError, match="lowercase hex"):
        append_registry_event(log_path, certificate, key)

    assert not log_path.exists()


def test_registry_append_rejects_reused_event_id_without_mutation(tmp_path: Path):
    key = Ed25519PrivateKey.generate()
    log_path = tmp_path / "events.jsonl"
    first, _ = _certificate(sequence=1, event_id="a" * 32)
    append_registry_event(log_path, first, key)
    initial_log = log_path.read_bytes()
    checkpoint_path = Path(f"{log_path}.checkpoint.json")
    initial_checkpoint = checkpoint_path.read_bytes()
    second, _ = _certificate(sequence=2, event_id="a" * 32)

    with pytest.raises(RegistryIntegrityError, match="identifier is reused"):
        append_registry_event(log_path, second, key)

    assert log_path.read_bytes() == initial_log
    assert checkpoint_path.read_bytes() == initial_checkpoint


def test_registry_rejects_stale_checkpoint(tmp_path: Path):
    key = Ed25519PrivateKey.generate()
    log_path = tmp_path / "events.jsonl"
    checkpoint_path = Path(f"{log_path}.checkpoint.json")
    first, _ = _certificate(sequence=1)
    append_registry_event(log_path, first, key)
    stale_checkpoint = checkpoint_path.read_bytes()
    second, _ = _certificate(sequence=2)
    append_registry_event(log_path, second, key)
    stale_path = tmp_path / "stale-checkpoint.json"
    stale_path.write_bytes(stale_checkpoint)

    with pytest.raises(RegistryIntegrityError, match="differs from signed head"):
        verify_registry_log(
            log_path, key.public_key(), checkpoint_path=stale_path
        )


def test_registry_signed_checkpoint_detects_suffix_truncation(tmp_path: Path):
    key = Ed25519PrivateKey.generate()
    log_path = tmp_path / "events.jsonl"
    first, _ = _certificate(sequence=1)
    second, _ = _certificate(sequence=2)
    append_registry_event(log_path, first, key)
    append_registry_event(log_path, second, key)
    checkpoint_path = Path(f"{log_path}.checkpoint.json")
    log_path.write_text(
        log_path.read_text(encoding="utf-8").splitlines()[0] + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RegistryIntegrityError, match="signed head checkpoint"):
        verify_registry_log(
            log_path, key.public_key(), checkpoint_path=checkpoint_path
        )


def test_registry_external_head_detects_rollback(tmp_path: Path):
    key = Ed25519PrivateKey.generate()
    trusted_log = tmp_path / "trusted.jsonl"
    first, _ = _certificate(sequence=1)
    second, _ = _certificate(sequence=2)
    append_registry_event(trusted_log, first, key)
    append_registry_event(trusted_log, second, key)
    trusted_head = verify_registry_log(
        trusted_log, key.public_key()
    )["head_hash"]

    rollback_log = tmp_path / "rollback.jsonl"
    append_registry_event(rollback_log, first, key)
    with pytest.raises(RegistryIntegrityError, match="trusted checkpoint"):
        verify_registry_log(
            rollback_log,
            key.public_key(),
            expected_head_hash=trusted_head,
        )


def test_registry_external_head_detects_valid_fork(tmp_path: Path):
    key = Ed25519PrivateKey.generate()
    prefix_path = tmp_path / "prefix.jsonl"
    first, _ = _certificate(sequence=1)
    append_registry_event(prefix_path, first, key)
    prefix_checkpoint = Path(f"{prefix_path}.checkpoint.json")
    trusted_branch = tmp_path / "trusted-branch.jsonl"
    forked_branch = tmp_path / "forked-branch.jsonl"
    trusted_checkpoint = Path(f"{trusted_branch}.checkpoint.json")
    forked_checkpoint = Path(f"{forked_branch}.checkpoint.json")
    for path in (trusted_branch, forked_branch):
        path.write_bytes(prefix_path.read_bytes())
        Path(f"{path}.checkpoint.json").write_bytes(
            prefix_checkpoint.read_bytes()
        )
    trusted_event, _ = _certificate(sequence=2, event_id="a" * 32)
    forked_event, _ = _certificate(sequence=2, event_id="b" * 32)
    append_registry_event(trusted_branch, trusted_event, key)
    append_registry_event(forked_branch, forked_event, key)
    trusted_head = verify_registry_log(
        trusted_branch,
        key.public_key(),
        checkpoint_path=trusted_checkpoint,
    )["head_hash"]

    with pytest.raises(RegistryIntegrityError, match="trusted checkpoint"):
        verify_registry_log(
            forked_branch,
            key.public_key(),
            checkpoint_path=forked_checkpoint,
            expected_head_hash=trusted_head,
        )


def test_registry_rejects_malformed_jsonl(tmp_path: Path):
    key = Ed25519PrivateKey.generate()
    log_path = tmp_path / "events.jsonl"
    log_path.write_text("{not-json}\n", encoding="utf-8")

    with pytest.raises(RegistryIntegrityError, match="Malformed"):
        verify_registry_log(log_path, key.public_key())


def test_registry_checkpoint_atomic_write_supports_long_windows_paths(
    tmp_path: Path,
):
    key = Ed25519PrivateKey.generate()
    parent = tmp_path / ("a" * 50) / ("b" * 50)
    checkpoint_name = "events.jsonl.checkpoint.json"
    component_length = (
        248 - len(str(parent)) - 1 - len(checkpoint_name)
    )
    long_dir = parent / ("c" * component_length)
    long_dir.mkdir(parents=True)
    log_path = long_dir / "events.jsonl"
    checkpoint_path = Path(f"{log_path}.checkpoint.json")
    certificate, _ = _certificate()

    assert 245 <= len(str(checkpoint_path)) < 260
    append_registry_event(log_path, certificate, key)

    assert verify_registry_checkpoint(
        checkpoint_path, key.public_key()
    )["entry_count"] == 1


def test_registry_checkpoint_replace_retries_transient_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import certificates.registry_integrity as registry_integrity

    key = Ed25519PrivateKey.generate()
    certificate, _ = _certificate()
    real_replace = registry_integrity.os.replace
    replace_calls = 0

    def replace_once_with_transient_error(source, destination):
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 1:
            raise PermissionError("transient file lock")
        return real_replace(source, destination)

    monkeypatch.setattr(
        registry_integrity.os, "replace", replace_once_with_transient_error
    )

    append_registry_event(tmp_path / "events.jsonl", certificate, key)

    assert replace_calls == 2


def test_registry_checkpoint_is_signed_and_binds_chain_head(tmp_path: Path):
    key = Ed25519PrivateKey.generate()
    log_path = tmp_path / "events.jsonl"
    certificate, _ = _certificate()
    record = append_registry_event(log_path, certificate, key)
    checkpoint_path = Path(f"{log_path}.checkpoint.json")
    checkpoint = verify_registry_checkpoint(checkpoint_path, key.public_key())

    assert checkpoint["entry_count"] == 1
    assert checkpoint["head_hash"] == record["entry_hash"]
    state = verify_registry_log(
        log_path,
        key.public_key(),
        checkpoint_path=checkpoint_path,
        certificates_by_id={certificate["event_id"]: certificate},
    )
    assert state["valid"]

    altered_checkpoint = copy.deepcopy(checkpoint)
    altered_checkpoint["head_hash"] = "f" * 64
    invalid_path = tmp_path / "invalid-checkpoint.json"
    invalid_path.write_text(json.dumps(altered_checkpoint), encoding="utf-8")
    with pytest.raises(RegistryIntegrityError, match="signature"):
        verify_registry_checkpoint(invalid_path, key.public_key())


def test_registry_checkpoint_rejects_unsupported_schema(tmp_path: Path):
    key = Ed25519PrivateKey.generate()
    log_path = tmp_path / "events.jsonl"
    certificate, _ = _certificate()
    append_registry_event(log_path, certificate, key)
    checkpoint_path = Path(f"{log_path}.checkpoint.json")
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["schema_version"] = "999"
    invalid_path = tmp_path / "unsupported-checkpoint.json"
    invalid_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    with pytest.raises(RegistryIntegrityError, match="Unsupported registry checkpoint schema"):
        verify_registry_checkpoint(invalid_path, key.public_key())


def test_15_incorrect_client_opening():
    certificate, salt_hex = _certificate()
    assert not verify_client_commitment(
        4, certificate["client_commitment"], bytes.fromhex(salt_hex)
    )


def test_16_incorrect_metric_opening():
    certificate, salt_hex = _certificate()
    result = open_metric_commitments(
        certificate, {"retained_accuracy": 0.5}, salt_hex
    )
    assert result == {"retained_accuracy": False}


def test_17_incorrect_salt():
    certificate, salt_hex = _certificate()
    assert not verify_metric_commitment(
        "retained_accuracy",
        0.75,
        certificate["metric_commitments"]["retained_accuracy"],
        "f" * 64 if salt_hex != "f" * 64 else "e" * 64,
    )


def test_18_partial_opening():
    certificate, salt_hex = _certificate()
    with pytest.raises(ValueError, match="incomplete"):
        open_metric_commitments(
            certificate,
            {"retained_accuracy": 0.75},
            salt_hex,
            require_complete=True,
        )


def test_19_malicious_server_forge():
    certificate, _, trusted_key, record = _signed_fixture()
    forged = copy.deepcopy(certificate)
    forged["verification_outcome"] = "PASS"
    forged["unlearned_model_hash"] = "f" * 64
    attacker_key = Ed25519PrivateKey.generate()
    forged_record = create_signature_record(forged, attacker_key)
    with pytest.raises(ValueError, match="key identifier"):
        verify_signature_record(forged, forged_record, trusted_key.public_key())
    _assert_rejected(forged, record, trusted_key.public_key())


def test_20_unauthorized_certificate_modification():
    certificate, _, key, record = _signed_fixture()
    altered = copy.deepcopy(certificate)
    altered["method"] = "retrain"
    _assert_rejected(altered, record, key.public_key())


def test_reference_verifier_requires_calibration():
    certificate, _ = _certificate()
    evidence = {
        "original_model_hash": certificate["original_model_hash"],
        "unlearned_model_hash": certificate["unlearned_model_hash"],
        "reference_model_hash": "4" * 64,
        "reference_metadata": {"seed": 1, "rounds": 10},
        "evidence_provenance_verified": True,
        "unlearned_retained_utility": 0.70,
        "reference_retained_utility": 0.71,
        "unlearned_to_reference_model_distance": 0.2,
    }
    result = verify_reference_evidence(evidence, None)
    assert result.status == "INCONCLUSIVE"
    assert "attestation" in result.limitations[0]


def test_reference_evidence_signature_binds_metadata_and_hashes():
    certificate, _ = _certificate()
    evaluator_key = Ed25519PrivateKey.generate()
    evidence = {
        "original_model_hash": certificate["original_model_hash"],
        "unlearned_model_hash": certificate["unlearned_model_hash"],
        "reference_model_hash": "4" * 64,
        "reference_metadata": {
            "dataset_sha256": "5" * 64,
            "target_client_commitment": "opaque-target",
            "seed": 5,
            "rounds": 10,
        },
        "unlearned_retained_utility": 0.70,
        "reference_retained_utility": 0.71,
        "unlearned_to_reference_model_distance": 0.1,
    }
    attestation = create_reference_attestation(evidence, evaluator_key)
    calibration = calibrate_reference_thresholds(
        retained_utility_gaps=[0.01, 0.02, 0.015, 0.025, 0.018],
        pairwise_reference_distances=[0.1, 0.2, 0.15, 0.12, 0.18],
        independent_seed_count=5,
    )
    result = verify_reference_evidence(
        evidence,
        calibration,
        provenance_attestation=attestation,
        provenance_public_key=evaluator_key.public_key(),
    )
    assert result.status == "VERIFIED"
    assert result.evidence_sha256 == attestation["evidence_sha256"]

    altered = copy.deepcopy(evidence)
    altered["reference_metadata"]["seed"] = 6
    rejected = verify_reference_evidence(
        altered,
        calibration,
        provenance_attestation=attestation,
        provenance_public_key=evaluator_key.public_key(),
    )
    assert rejected.status == "REJECTED"
    assert rejected.checks["provenance"] is False


def test_reference_calibration_uses_retraining_variability():
    calibration = calibrate_reference_thresholds(
        retained_utility_gaps=[0.01, 0.02, 0.015, 0.025, 0.018],
        pairwise_reference_distances=[0.1, 0.2, 0.15, 0.12, 0.18],
        independent_seed_count=5,
    )
    assert calibration.max_retained_utility_gap == 0.025
    assert calibration.max_reference_model_distance == 0.2


def test_reference_calibration_rejects_too_few_seeds():
    with pytest.raises(ValueError, match="five"):
        calibrate_reference_thresholds(
            retained_utility_gaps=[0.01] * 5,
            pairwise_reference_distances=[0.1] * 5,
            independent_seed_count=4,
        )


def test_forged_pass_claim_fails_reference_comparison():
    certificate, _, key, signature_record = _signed_fixture()
    evaluator_key = Ed25519PrivateKey.generate()
    calibration = calibrate_reference_thresholds(
        retained_utility_gaps=[0.01, 0.02, 0.015, 0.012, 0.018],
        pairwise_reference_distances=[0.1, 0.12, 0.11, 0.09, 0.13],
        independent_seed_count=5,
    )
    evidence = {
        "original_model_hash": certificate["original_model_hash"],
        "unlearned_model_hash": certificate["unlearned_model_hash"],
        "reference_model_hash": "4" * 64,
        "reference_metadata": {"seed": 7, "rounds": 10},
        "unlearned_retained_utility": 0.75,
        "reference_retained_utility": 0.75,
        "unlearned_to_reference_model_distance": 0.5,
    }
    attestation = create_reference_attestation(evidence, evaluator_key)

    verify_signature_record(certificate, signature_record, key.public_key())
    result = verify_reference_evidence(
        evidence,
        calibration,
        provenance_attestation=attestation,
        provenance_public_key=evaluator_key.public_key(),
    )
    assert certificate["verification_outcome"] == "PASS"
    assert result.status == "REJECTED"

    forged_certificate = copy.deepcopy(certificate)
    forged_certificate["unlearned_model_hash"] = "f" * 64
    with pytest.raises((ValueError, InvalidSignature)):
        verify_signature_record(
            forged_certificate, signature_record, key.public_key()
        )


def test_auditor_checkpoint_comparison_measures_distance_and_utility(
    tmp_path: Path,
):
    from models.cnn import get_model

    torch.manual_seed(7)
    reference = get_model()
    altered_state = copy.deepcopy(reference.state_dict())
    altered_state["classifier.0.bias"][0] += 0.5
    reference_path = tmp_path / "reference.pt"
    unlearned_path = tmp_path / "unlearned.pt"
    torch.save(reference.state_dict(), reference_path)
    torch.save(altered_state, unlearned_path)
    images = torch.zeros((2, 3, 32, 32))
    with torch.inference_mode():
        labels = reference(images).argmax(dim=1)
    dataset = TensorDataset(images, labels)

    comparison = compare_model_checkpoints(
        unlearned_path, reference_path, dataset, batch_size=2
    )
    assert comparison.state_l2_distance == pytest.approx(0.5)
    assert comparison.relative_state_l2_distance > 0
    assert comparison.state_scalar_count > 0
    assert 0 <= comparison.unlearned_test_accuracy <= 1
    assert comparison.reference_test_accuracy == pytest.approx(1.0)

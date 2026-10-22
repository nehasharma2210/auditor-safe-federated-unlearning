"""
tests/test_protected_certificate.py
-------------------------------------
Unit tests for certificates/protected_certificate.py.

Tests cover:
  - HMAC client commitment: determinism, sensitivity, constant-time verify
  - Metric commitment: determinism, sensitivity, verification
  - generate_protected_certificate: structure, required fields, no raw metrics
  - save/load protected certificate: roundtrip, overwrite protection
  - validate_protected_certificate: structural checks, reject raw metrics
  - open_metric_commitments: correct opening, tampered value rejected
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from models.cnn import get_model
from certificates.protected_certificate import (
    commit_client_id,
    verify_client_commitment,
    verify_metric_commitment,
    _metric_commitment,
    generate_protected_certificate,
    save_protected_certificate,
    load_protected_certificate,
    validate_protected_certificate,
    open_metric_commitments,
    PROTECTED_SCHEMA_VERSION,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_model(path: Path, seed: int = 0) -> None:
    torch.manual_seed(seed)
    torch.save(get_model(num_classes=10).state_dict(), path)


def _write_deletion_request(path: Path, client_id: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump({"client_id": client_id, "reason": "GDPR",
                   "timestamp": "2026-01-01T00:00:00+00:00"}, f)


# ---------------------------------------------------------------------------
# Client commitment tests
# ---------------------------------------------------------------------------

class TestClientCommitment(unittest.TestCase):

    def test_deterministic_with_same_salt(self):
        salt = bytes(32)   # all-zero salt for reproducibility
        c1 = commit_client_id(3, salt)
        c2 = commit_client_id(3, salt)
        self.assertEqual(c1, c2)

    def test_different_client_ids_different_commitments(self):
        salt = bytes(range(32))
        commitments = [commit_client_id(i, salt) for i in range(10)]
        self.assertEqual(len(set(commitments)), 10)

    def test_different_salts_different_commitments(self):
        import os
        salt1 = os.urandom(32)
        salt2 = os.urandom(32)
        c1 = commit_client_id(3, salt1)
        c2 = commit_client_id(3, salt2)
        self.assertNotEqual(c1, c2)

    def test_verify_correct_commitment(self):
        import os
        salt = os.urandom(32)
        commitment = commit_client_id(5, salt)
        self.assertTrue(verify_client_commitment(5, commitment, salt))

    def test_verify_wrong_client_id(self):
        import os
        salt = os.urandom(32)
        commitment = commit_client_id(5, salt)
        self.assertFalse(verify_client_commitment(6, commitment, salt))

    def test_verify_wrong_salt(self):
        import os
        salt1 = os.urandom(32)
        salt2 = os.urandom(32)
        commitment = commit_client_id(3, salt1)
        self.assertFalse(verify_client_commitment(3, commitment, salt2))

    def test_commitment_length_is_64(self):
        commitment = commit_client_id(0, bytes(32))
        self.assertEqual(len(commitment), 64)


# ---------------------------------------------------------------------------
# Metric commitment tests
# ---------------------------------------------------------------------------

class TestMetricCommitment(unittest.TestCase):

    def test_deterministic(self):
        c1 = _metric_commitment("accuracy", 0.67, "abc123")
        c2 = _metric_commitment("accuracy", 0.67, "abc123")
        self.assertEqual(c1, c2)

    def test_sensitive_to_value(self):
        c1 = _metric_commitment("accuracy", 0.67, "salt")
        c2 = _metric_commitment("accuracy", 0.68, "salt")
        self.assertNotEqual(c1, c2)

    def test_sensitive_to_salt(self):
        c1 = _metric_commitment("accuracy", 0.67, "salt1")
        c2 = _metric_commitment("accuracy", 0.67, "salt2")
        self.assertNotEqual(c1, c2)

    def test_sensitive_to_name(self):
        c1 = _metric_commitment("accuracy", 0.67, "salt")
        c2 = _metric_commitment("f1_score", 0.67, "salt")
        self.assertNotEqual(c1, c2)

    def test_verify_correct(self):
        salt_hex = "deadbeef" * 8
        commitment = _metric_commitment("roc_auc", 0.512345, salt_hex)
        self.assertTrue(verify_metric_commitment("roc_auc", 0.512345, commitment, salt_hex))

    def test_verify_tampered_value(self):
        salt_hex = "cafebabe" * 8
        commitment = _metric_commitment("adv", 0.1, salt_hex)
        self.assertFalse(verify_metric_commitment("adv", 0.2, commitment, salt_hex))


# ---------------------------------------------------------------------------
# generate_protected_certificate
# ---------------------------------------------------------------------------

class TestGenerateProtectedCertificate(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        d = Path(self._tmpdir.name)
        self.orig_path = d / "orig.pt"
        self.unl_path  = d / "unl.pt"
        self.del_path  = d / "dr.json"
        _write_model(self.orig_path, seed=42)
        _write_model(self.unl_path,  seed=77)
        _write_deletion_request(self.del_path, client_id=2)
        self.metrics = {
            "unlearned_global_accuracy": 0.67,
            "original_global_accuracy":  0.69,
            "roc_auc":                   0.52,
        }

    def tearDown(self):
        self._tmpdir.cleanup()

    def _gen(self):
        return generate_protected_certificate(
            client_id=2,
            deletion_request_path=self.del_path,
            original_model_path=self.orig_path,
            unlearned_model_path=self.unl_path,
            verification_metrics=self.metrics,
            method="federaser",
            event_sequence=1,
        )

    def test_returns_cert_and_salt(self):
        cert, salt_hex = self._gen()
        self.assertIsInstance(cert, dict)
        self.assertIsInstance(salt_hex, str)
        self.assertEqual(len(salt_hex), 64)   # 32 bytes → 64 hex chars

    def test_required_fields_present(self):
        cert, _ = self._gen()
        required = {
            "schema_version", "event_id", "event_sequence", "timestamp",
            "method", "client_commitment", "deletion_request_hash",
            "original_model_hash", "unlearned_model_hash",
            "metric_commitments", "verification_outcome",
        }
        for f in required:
            self.assertIn(f, cert, f"Missing: {f}")

    def test_no_raw_metrics_in_cert(self):
        """Raw metric values must NOT appear in the protected certificate."""
        cert, _ = self._gen()
        self.assertNotIn("verification_metrics", cert)

    def test_schema_version(self):
        cert, _ = self._gen()
        self.assertEqual(cert["schema_version"], PROTECTED_SCHEMA_VERSION)

    def test_metric_commitments_are_64_char_hex(self):
        cert, _ = self._gen()
        for name, val in cert["metric_commitments"].items():
            self.assertEqual(len(val), 64, f"Commitment for {name} has wrong length")
            self.assertTrue(all(c in "0123456789abcdef" for c in val))

    def test_client_commitment_is_64_char(self):
        cert, _ = self._gen()
        self.assertEqual(len(cert["client_commitment"]), 64)

    def test_different_salts_each_call(self):
        """Each call generates a different salt (OS-random)."""
        _, salt1 = self._gen()
        _, salt2 = self._gen()
        # With overwhelming probability salts differ
        self.assertNotEqual(salt1, salt2)

    def test_open_metric_commitments(self):
        """Auditor can verify revealed metrics against stored commitments."""
        cert, salt_hex = self._gen()
        revealed = {"unlearned_global_accuracy": 0.67, "roc_auc": 0.52}
        checks = open_metric_commitments(cert, revealed, salt_hex)
        for name, ok in checks.items():
            self.assertTrue(ok, f"Commitment for {name} failed")

    def test_open_metric_commitments_wrong_value(self):
        cert, salt_hex = self._gen()
        # Reveal wrong value for accuracy
        checks = open_metric_commitments(
            cert, {"unlearned_global_accuracy": 0.99}, salt_hex
        )
        self.assertFalse(checks["unlearned_global_accuracy"])

    def test_client_commitment_verifiable(self):
        cert, salt_hex = self._gen()
        salt_bytes = bytes.fromhex(salt_hex)
        self.assertTrue(verify_client_commitment(2, cert["client_commitment"], salt_bytes))

    def test_wrong_client_fails_commitment(self):
        cert, salt_hex = self._gen()
        salt_bytes = bytes.fromhex(salt_hex)
        self.assertFalse(verify_client_commitment(9, cert["client_commitment"], salt_bytes))


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

class TestProtectedCertificatePersistence(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        d = Path(self._tmpdir.name)
        orig = d / "orig.pt"
        unl  = d / "unl.pt"
        dr   = d / "dr.json"
        _write_model(orig, seed=1)
        _write_model(unl,  seed=2)
        _write_deletion_request(dr)
        self.cert, self.salt = generate_protected_certificate(
            client_id=0,
            deletion_request_path=dr,
            original_model_path=orig,
            unlearned_model_path=unl,
            verification_metrics={"accuracy": 0.67},
            method="retrain",
            event_sequence=1,
        )
        self.tmpdir = d

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_save_and_load_roundtrip(self):
        d = self.tmpdir
        cert_path = d / "cert.json"
        salt_path = d / "salt.json"
        save_protected_certificate(self.cert, cert_path, self.salt, salt_path)
        loaded = load_protected_certificate(cert_path)
        self.assertEqual(loaded["event_id"], self.cert["event_id"])
        self.assertEqual(loaded["metric_commitments"], self.cert["metric_commitments"])

    def test_save_raises_on_overwrite(self):
        d = self.tmpdir
        cert_path = d / "cert2.json"
        salt_path = d / "salt2.json"
        save_protected_certificate(self.cert, cert_path, self.salt, salt_path)
        with self.assertRaises(FileExistsError):
            save_protected_certificate(self.cert, cert_path, self.salt, salt_path)


# ---------------------------------------------------------------------------
# validate_protected_certificate
# ---------------------------------------------------------------------------

class TestValidateProtectedCertificate(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        d = Path(self._tmpdir.name)
        orig = d / "orig.pt"
        unl  = d / "unl.pt"
        dr   = d / "dr.json"
        _write_model(orig)
        _write_model(unl, seed=5)
        _write_deletion_request(dr)
        self.cert, self.salt = generate_protected_certificate(
            client_id=1,
            deletion_request_path=dr,
            original_model_path=orig,
            unlearned_model_path=unl,
            verification_metrics={"accuracy": 0.65, "f1": 0.64},
            method="federaser",
            event_sequence=2,
        )

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_valid_certificate(self):
        result = validate_protected_certificate(self.cert)
        self.assertTrue(result["valid"])
        self.assertEqual(result["errors"], [])

    def test_missing_field_invalid(self):
        bad = dict(self.cert)
        del bad["client_commitment"]
        result = validate_protected_certificate(bad)
        self.assertFalse(result["valid"])

    def test_wrong_outcome_invalid(self):
        bad = dict(self.cert)
        bad["verification_outcome"] = "UNKNOWN"
        result = validate_protected_certificate(bad)
        self.assertFalse(result["valid"])

    def test_raw_metrics_in_protected_cert_is_error(self):
        """If raw metrics accidentally added, validator must flag it."""
        bad = dict(self.cert)
        bad["verification_metrics"] = {"accuracy": 0.65}
        result = validate_protected_certificate(bad)
        self.assertFalse(result["valid"])
        self.assertTrue(any("verification_metrics" in e for e in result["errors"]))

    def test_wrong_length_commitment_invalid(self):
        bad = dict(self.cert)
        bad["metric_commitments"] = {"accuracy": "tooshort"}
        result = validate_protected_certificate(bad)
        self.assertFalse(result["valid"])


if __name__ == "__main__":
    unittest.main()

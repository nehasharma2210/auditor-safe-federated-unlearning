"""
tests/test_certificate.py
--------------------------
Unit tests for certificates/certificate.py.

Tests cover:
  - SHA-256 helpers: determinism, sensitivity to input
  - hash_model_file: hashes change when weights change, missing file raises
  - hash_deletion_request: determinism and sensitivity
  - hash_client_id: determinism
  - _check_thresholds: all threshold conditions
  - generate_certificate: structure, determinism, outcome field
  - save_certificate / load_certificate: roundtrip, overwrite protection
  - validate_certificate: structural checks, hash re-verification
  - Tamper detection: changing a weight → hash mismatch → validation fails
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from models.cnn import get_model
from certificates.certificate import (
    _sha256_bytes,
    _sha256_json,
    hash_model_file,
    hash_deletion_request,
    hash_client_id,
    _check_thresholds,
    generate_certificate,
    save_certificate,
    load_certificate,
    validate_certificate,
    DEFAULT_THRESHOLDS,
    CERTIFICATE_SCHEMA_VERSION,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_model(path: Path, seed: int = 0) -> None:
    """Write a fresh model state dict to *path* using a fixed seed."""
    torch.manual_seed(seed)
    model = get_model(num_classes=10)
    torch.save(model.state_dict(), path)


def _write_deletion_request(path: Path, client_id: int = 3) -> None:
    """Write a minimal deletion request JSON to *path*."""
    obj = {"client_id": client_id, "reason": "GDPR Article 17", "timestamp": "2026-01-01T00:00:00+00:00"}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f)


# ---------------------------------------------------------------------------
# Tests: SHA-256 helpers
# ---------------------------------------------------------------------------

class TestSHA256Helpers(unittest.TestCase):

    def test_sha256_bytes_deterministic(self):
        h1 = _sha256_bytes(b"hello")
        h2 = _sha256_bytes(b"hello")
        self.assertEqual(h1, h2)

    def test_sha256_bytes_length(self):
        h = _sha256_bytes(b"test")
        self.assertEqual(len(h), 64)   # 32 bytes → 64 hex chars

    def test_sha256_bytes_sensitive_to_input(self):
        h1 = _sha256_bytes(b"hello")
        h2 = _sha256_bytes(b"Hello")
        self.assertNotEqual(h1, h2)

    def test_sha256_json_deterministic_regardless_of_key_order(self):
        obj1 = {"b": 2, "a": 1}
        obj2 = {"a": 1, "b": 2}
        self.assertEqual(_sha256_json(obj1), _sha256_json(obj2))

    def test_sha256_json_sensitive_to_value(self):
        h1 = _sha256_json({"a": 1})
        h2 = _sha256_json({"a": 2})
        self.assertNotEqual(h1, h2)


# ---------------------------------------------------------------------------
# Tests: hash_model_file
# ---------------------------------------------------------------------------

class TestHashModelFile(unittest.TestCase):

    def test_deterministic_for_same_weights(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.pt"
            _write_model(p, seed=42)
            h1 = hash_model_file(p)
            h2 = hash_model_file(p)
        self.assertEqual(h1, h2)

    def test_different_seeds_different_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = Path(d) / "m1.pt"
            p2 = Path(d) / "m2.pt"
            _write_model(p1, seed=1)
            _write_model(p2, seed=2)
            self.assertNotEqual(hash_model_file(p1), hash_model_file(p2))

    def test_same_seed_same_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = Path(d) / "m1.pt"
            p2 = Path(d) / "m2.pt"
            _write_model(p1, seed=99)
            _write_model(p2, seed=99)
            self.assertEqual(hash_model_file(p1), hash_model_file(p2))

    def test_hash_changes_after_weight_modification(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.pt"
            _write_model(p, seed=7)
            h_before = hash_model_file(p)
            # Tamper: load, modify, re-save
            sd = torch.load(p, weights_only=True, map_location="cpu")
            first_key = next(iter(sd))
            sd[first_key] = sd[first_key] + 1.0
            torch.save(sd, p)
            h_after = hash_model_file(p)
        self.assertNotEqual(h_before, h_after)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            hash_model_file(Path("/nonexistent/model.pt"))

    def test_hash_is_64_hex_chars(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.pt"
            _write_model(p)
            h = hash_model_file(p)
        self.assertEqual(len(h), 64)
        self.assertTrue(all(c in "0123456789abcdef" for c in h))

    def test_generate_certificate_accepts_numpy_real_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            orig = Path(d) / "orig.pt"
            unl = Path(d) / "unl.pt"
            req = Path(d) / "req.json"
            _write_model(orig, seed=5)
            _write_model(unl, seed=6)
            _write_deletion_request(req, client_id=4)
            cert = generate_certificate(
                client_id=4,
                deletion_request_path=req,
                original_model_path=orig,
                unlearned_model_path=unl,
                verification_metrics={
                    "unlearned_global_accuracy": np.float64(0.67),
                    "original_global_accuracy": np.float64(0.69),
                    "weight_divergence_mean_l2": np.float32(0.1),
                },
                method="federaser",
                event_sequence=1,
            )
            self.assertIn("unlearned_global_accuracy", cert["verification_metrics"])
            self.assertEqual(cert["verification_metrics"]["unlearned_global_accuracy"], 0.67)


# ---------------------------------------------------------------------------
# Tests: hash_deletion_request
# ---------------------------------------------------------------------------

class TestHashDeletionRequest(unittest.TestCase):

    def test_deterministic(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "dr.json"
            _write_deletion_request(p)
            self.assertEqual(hash_deletion_request(p), hash_deletion_request(p))

    def test_sensitive_to_content(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = Path(d) / "dr1.json"
            p2 = Path(d) / "dr2.json"
            _write_deletion_request(p1, client_id=0)
            _write_deletion_request(p2, client_id=1)
            self.assertNotEqual(hash_deletion_request(p1), hash_deletion_request(p2))

    def test_independent_of_json_whitespace(self):
        """Re-serialising compactly should produce the same hash."""
        with tempfile.TemporaryDirectory() as d:
            p_pretty = Path(d) / "pretty.json"
            p_compact = Path(d) / "compact.json"
            obj = {"client_id": 5, "reason": "GDPR", "timestamp": "T"}
            with p_pretty.open("w") as f:
                json.dump(obj, f, indent=4)
            with p_compact.open("w") as f:
                json.dump(obj, f, separators=(",", ":"))
            # Both hash to the same value because hash_deletion_request re-serialises canonically
            self.assertEqual(hash_deletion_request(p_pretty), hash_deletion_request(p_compact))

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            hash_deletion_request(Path("/nonexistent/dr.json"))


# ---------------------------------------------------------------------------
# Tests: hash_client_id
# ---------------------------------------------------------------------------

class TestHashClientId(unittest.TestCase):

    def test_deterministic(self):
        self.assertEqual(hash_client_id(3), hash_client_id(3))

    def test_different_ids_different_hashes(self):
        hashes = [hash_client_id(i) for i in range(10)]
        self.assertEqual(len(set(hashes)), 10)

    def test_length(self):
        self.assertEqual(len(hash_client_id(0)), 64)


# ---------------------------------------------------------------------------
# Tests: _check_thresholds
# ---------------------------------------------------------------------------

class TestCheckThresholds(unittest.TestCase):

    def test_pass_when_all_satisfied(self):
        metrics = {"unlearned_global_accuracy": 0.65, "original_global_accuracy": 0.69}
        t = {"min_unlearned_global_accuracy": 0.50, "max_global_accuracy_drop": 0.10,
             "max_weight_divergence_l2": None, "max_prediction_agreement": None}
        self.assertEqual(_check_thresholds(metrics, t), "PASS")

    def test_fail_when_accuracy_too_low(self):
        metrics = {"unlearned_global_accuracy": 0.30}
        t = {"min_unlearned_global_accuracy": 0.50, "max_global_accuracy_drop": None,
             "max_weight_divergence_l2": None, "max_prediction_agreement": None}
        self.assertEqual(_check_thresholds(metrics, t), "FAIL")

    def test_fail_when_drop_too_large(self):
        metrics = {"original_global_accuracy": 0.80, "unlearned_global_accuracy": 0.60}
        t = {"min_unlearned_global_accuracy": None, "max_global_accuracy_drop": 0.10,
             "max_weight_divergence_l2": None, "max_prediction_agreement": None}
        self.assertEqual(_check_thresholds(metrics, t), "FAIL")

    def test_inconclusive_when_no_enabled_thresholds(self):
        metrics = {"unlearned_global_accuracy": 0.65}
        t = {k: None for k in DEFAULT_THRESHOLDS}
        self.assertEqual(_check_thresholds(metrics, t), "INCONCLUSIVE")

    def test_inconclusive_when_empty_metrics(self):
        t = {"min_unlearned_global_accuracy": 0.50, "max_global_accuracy_drop": None,
             "max_weight_divergence_l2": None, "max_prediction_agreement": None}
        self.assertEqual(_check_thresholds({}, t), "INCONCLUSIVE")

    def test_pass_l2_threshold(self):
        metrics = {"weight_divergence_mean_l2": 0.05}
        t = {k: None for k in DEFAULT_THRESHOLDS}
        t["max_weight_divergence_l2"] = 0.10
        self.assertEqual(_check_thresholds(metrics, t), "PASS")

    def test_fail_l2_threshold(self):
        metrics = {"weight_divergence_mean_l2": 0.20}
        t = {k: None for k in DEFAULT_THRESHOLDS}
        t["max_weight_divergence_l2"] = 0.10
        self.assertEqual(_check_thresholds(metrics, t), "FAIL")


# ---------------------------------------------------------------------------
# Tests: generate_certificate / save / load / validate
# ---------------------------------------------------------------------------

class TestGenerateCertificate(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        d = Path(self._tmpdir.name)
        self.original_path  = d / "orig.pt"
        self.unlearned_path = d / "unl.pt"
        self.deletion_path  = d / "dr.json"
        _write_model(self.original_path,  seed=42)
        _write_model(self.unlearned_path, seed=99)
        _write_deletion_request(self.deletion_path, client_id=3)
        self.metrics = {
            "unlearned_global_accuracy": 0.67,
            "original_global_accuracy":  0.69,
            "forgetting_score":          0.02,
            "weight_divergence_mean_l2": 0.12,
        }

    def tearDown(self):
        self._tmpdir.cleanup()

    def _gen(self, **kwargs):
        defaults = dict(
            client_id=3,
            deletion_request_path=self.deletion_path,
            original_model_path=self.original_path,
            unlearned_model_path=self.unlearned_path,
            verification_metrics=self.metrics,
            method="federaser",
            event_sequence=1,
        )
        defaults.update(kwargs)
        return generate_certificate(**defaults)

    def test_required_fields_present(self):
        cert = self._gen()
        required = {
            "schema_version", "event_id", "event_sequence", "timestamp",
            "method", "client_id_hash", "deletion_request_hash",
            "original_model_hash", "unlearned_model_hash",
            "verification_metrics", "thresholds", "verification_outcome",
        }
        for field in required:
            self.assertIn(field, cert, f"Missing field: {field}")

    def test_schema_version(self):
        cert = self._gen()
        self.assertEqual(cert["schema_version"], CERTIFICATE_SCHEMA_VERSION)

    def test_event_id_is_32_hex_chars(self):
        cert = self._gen()
        self.assertEqual(len(cert["event_id"]), 32)
        self.assertTrue(all(c in "0123456789abcdef" for c in cert["event_id"]))

    def test_deterministic_event_id(self):
        """Same (client_id, event_sequence, method) → same event_id."""
        c1 = self._gen()
        c2 = self._gen()
        self.assertEqual(c1["event_id"], c2["event_id"])

    def test_different_client_different_event_id(self):
        c1 = self._gen(client_id=0)
        c2 = self._gen(client_id=1)
        self.assertNotEqual(c1["event_id"], c2["event_id"])

    def test_verification_outcome_is_valid(self):
        cert = self._gen()
        self.assertIn(cert["verification_outcome"], {"PASS", "FAIL", "INCONCLUSIVE"})

    def test_metrics_are_float(self):
        cert = self._gen()
        for k, v in cert["verification_metrics"].items():
            self.assertIsInstance(v, float, f"Metric {k} is not float: {v}")

    def test_retrain_model_hash_when_provided(self):
        d = Path(self._tmpdir.name)
        retrain_path = d / "retrain.pt"
        _write_model(retrain_path, seed=77)
        cert = self._gen(retrain_model_path=retrain_path)
        self.assertIsNotNone(cert.get("retrain_model_hash"))
        self.assertEqual(len(cert["retrain_model_hash"]), 64)

    def test_retrain_model_hash_none_when_not_provided(self):
        cert = self._gen()
        self.assertIsNone(cert.get("retrain_model_hash"))

    def test_save_and_load_roundtrip(self):
        d = Path(self._tmpdir.name)
        cert = self._gen()
        path = d / "cert.json"
        save_certificate(cert, path)
        loaded = load_certificate(path)
        self.assertEqual(loaded["event_id"], cert["event_id"])
        self.assertEqual(loaded["verification_outcome"], cert["verification_outcome"])

    def test_save_raises_on_overwrite(self):
        d = Path(self._tmpdir.name)
        cert = self._gen()
        path = d / "cert2.json"
        save_certificate(cert, path)
        with self.assertRaises(FileExistsError):
            save_certificate(cert, path)

    def test_load_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_certificate(Path("/nonexistent/cert.json"))


# ---------------------------------------------------------------------------
# Tests: validate_certificate
# ---------------------------------------------------------------------------

class TestValidateCertificate(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        d = Path(self._tmpdir.name)
        self.original_path  = d / "orig.pt"
        self.unlearned_path = d / "unl.pt"
        self.deletion_path  = d / "dr.json"
        _write_model(self.original_path,  seed=42)
        _write_model(self.unlearned_path, seed=99)
        _write_deletion_request(self.deletion_path, client_id=3)
        self.metrics = {"unlearned_global_accuracy": 0.67, "original_global_accuracy": 0.69}

    def tearDown(self):
        self._tmpdir.cleanup()

    def _gen(self):
        return generate_certificate(
            client_id=3,
            deletion_request_path=self.deletion_path,
            original_model_path=self.original_path,
            unlearned_model_path=self.unlearned_path,
            verification_metrics=self.metrics,
            method="federaser",
            event_sequence=1,
        )

    def test_valid_certificate_passes(self):
        cert = self._gen()
        result = validate_certificate(cert)
        self.assertTrue(result["valid"])
        self.assertEqual(result["errors"], [])

    def test_unsupported_schema_version_is_rejected(self):
        cert = self._gen()
        cert["schema_version"] = "999.0"

        result = validate_certificate(cert)

        self.assertFalse(result["valid"])
        self.assertTrue(any("schema_version" in error for error in result["errors"]))

    def test_hash_recheck_passes_with_correct_files(self):
        cert = self._gen()
        result = validate_certificate(
            cert,
            original_model_path=self.original_path,
            unlearned_model_path=self.unlearned_path,
            deletion_request_path=self.deletion_path,
        )
        self.assertTrue(result["valid"])
        self.assertTrue(result["hash_checks"]["original"])
        self.assertTrue(result["hash_checks"]["unlearned"])
        self.assertTrue(result["hash_checks"]["deletion"])

    def test_tampered_model_detected(self):
        """Modifying a weight after cert generation → hash mismatch → invalid."""
        cert = self._gen()
        # Tamper with the unlearned model
        sd = torch.load(self.unlearned_path, weights_only=True, map_location="cpu")
        first_key = next(iter(sd))
        sd[first_key] = sd[first_key] + 999.0
        torch.save(sd, self.unlearned_path)

        result = validate_certificate(
            cert,
            unlearned_model_path=self.unlearned_path,
        )
        self.assertFalse(result["valid"])
        self.assertFalse(result["hash_checks"]["unlearned"])

    def test_missing_field_invalid(self):
        cert = self._gen()
        del cert["event_id"]
        result = validate_certificate(cert)
        self.assertFalse(result["valid"])
        self.assertTrue(any("event_id" in e for e in result["errors"]))

    def test_bad_outcome_value_invalid(self):
        cert = self._gen()
        cert["verification_outcome"] = "MAYBE"
        result = validate_certificate(cert)
        self.assertFalse(result["valid"])

    def test_bad_event_id_length_invalid(self):
        cert = self._gen()
        cert["event_id"] = "tooshort"
        result = validate_certificate(cert)
        self.assertFalse(result["valid"])

    def test_malformed_metrics_invalid(self):
        cert = self._gen()
        cert["verification_metrics"] = "not a dict"
        result = validate_certificate(cert)
        self.assertFalse(result["valid"])


if __name__ == "__main__":
    unittest.main()

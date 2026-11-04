"""
tests/test_attacks.py
----------------------
Unit tests for attacks/ package.

Covers:
  - membership_inference: metric helpers, loss computation,
    attack result structure, data-split reproducibility
  - contribution_inference: scenario A (cert-based), scenario B (model-based)
  - composition_attack: UnlearningEvent, L(n) curve shapes

All tests use synthetic/in-memory data so they run without
pre-trained model files.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np
from models.cnn import get_model
from data.partition import ClientPartition


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _write_model(path: Path, seed: int = 0) -> None:
    torch.manual_seed(seed)
    m = get_model(num_classes=10)
    torch.save(m.state_dict(), path)


def _make_partition(client_id: int, indices) -> ClientPartition:
    dist = {i: 0 for i in range(10)}
    return ClientPartition(
        client_id=client_id,
        indices=list(indices),
        num_samples=len(indices),
        class_distribution=dist,
    )


# ---------------------------------------------------------------------------
# MIA helpers
# ---------------------------------------------------------------------------

class TestMIAHelpers(unittest.TestCase):

    def test_roc_auc_perfect_separation(self):
        from attacks.membership_inference import _roc_auc_from_scores
        labels = np.array([1, 1, 1, 0, 0, 0])
        scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
        auc = _roc_auc_from_scores(labels, scores)
        self.assertAlmostEqual(auc, 1.0, places=5)

    def test_roc_auc_random(self):
        from attacks.membership_inference import _roc_auc_from_scores
        rng = np.random.RandomState(42)
        labels = rng.randint(0, 2, 200)
        scores = rng.randn(200)
        auc = _roc_auc_from_scores(labels, scores)
        # Random should be near 0.5 with high probability
        self.assertGreater(auc, 0.3)
        self.assertLess(auc, 0.7)

    def test_roc_auc_all_same_label(self):
        from attacks.membership_inference import _roc_auc_from_scores
        # Edge case: only one class — should return 0.5 gracefully
        labels = np.array([1, 1, 1])
        scores = np.array([0.9, 0.8, 0.7])
        auc = _roc_auc_from_scores(labels, scores)
        self.assertEqual(auc, 0.5)

    def test_classification_metrics_balanced(self):
        from attacks.membership_inference import _classification_metrics
        labels = np.array([1, 1, 0, 0])
        preds  = np.array([1, 1, 0, 0])
        m = _classification_metrics(labels, preds)
        self.assertAlmostEqual(m["accuracy"], 1.0)
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 1.0)

    def test_classification_metrics_all_wrong(self):
        from attacks.membership_inference import _classification_metrics
        labels = np.array([1, 1, 0, 0])
        preds  = np.array([0, 0, 1, 1])
        m = _classification_metrics(labels, preds)
        self.assertAlmostEqual(m["accuracy"], 0.0)
        self.assertEqual(m["tp"], 0)
        self.assertEqual(m["tn"], 0)

    def test_attack_advantage_range(self):
        from attacks.membership_inference import _classification_metrics
        import random
        rng = random.Random(0)
        for _ in range(10):
            n = 50
            labels = np.array([rng.randint(0, 1) for _ in range(n)])
            preds  = np.array([rng.randint(0, 1) for _ in range(n)])
            m = _classification_metrics(labels, preds)
            adv = 2.0 * abs(m["accuracy"] - 0.5)
            self.assertGreaterEqual(adv, 0.0)
            self.assertLessEqual(adv, 1.0)


class TestPublicOnlyStatusInference(unittest.TestCase):

    def test_status_inference_from_public_certificate_only(self):
        from attacks.contribution_inference import infer_unlearning_status
        result = infer_unlearning_status({"verification_outcome": "PASS"})
        self.assertEqual(result["status"], "likely_unlearned")
        self.assertTrue(result["feasible"])
        self.assertFalse(result["independent_private_fact"])
        self.assertIn("verification_outcome", result["public_signal_used"])
        self.assertIn("Certificate-only/public baseline", result["threat_model"])

    def test_status_inference_rejects_private_model_access_by_default(self):
        from attacks.contribution_inference import infer_unlearning_status
        with self.assertRaises(ValueError):
            infer_unlearning_status(
                {"verification_outcome": "PASS"},
                original_model_path=Path("models/saved/global_model_final.pt"),
            )

    def test_status_inference_allows_stronger_threat_model_when_explicit(self):
        from attacks.contribution_inference import infer_unlearning_status
        result = infer_unlearning_status(
            {"verification_outcome": "FAIL"},
            allow_model_access=True,
            original_model_path=Path("models/saved/global_model_final.pt"),
        )
        self.assertEqual(result["status"], "likely_not_unlearned")
        self.assertTrue(result["allowed_private_access"])


class TestCertificateComparisonVerification(unittest.TestCase):

    def setUp(self):
        self.baseline_cert = {
            "event_id": "event",
            "deletion_request_hash": "deletion",
            "original_model_hash": "original",
            "unlearned_model_hash": "unlearned",
            "verification_metrics": {
                "original_global_accuracy": 0.69,
                "unlearned_global_accuracy": 0.67,
            },
            "thresholds": {
                "min_unlearned_global_accuracy": 0.5,
                "max_global_accuracy_drop": 0.1,
                "max_weight_divergence_l2": None,
                "max_prediction_agreement": None,
            },
            "verification_outcome": "PASS",
        }
        self.protected_cert = {
            key: self.baseline_cert[key]
            for key in (
                "event_id",
                "deletion_request_hash",
                "original_model_hash",
                "unlearned_model_hash",
                "verification_outcome",
            )
        }
        from certificates.protected_certificate import (
            _metric_commitment,
            commit_client_id,
        )
        self.protected_salt_hex = "c" * 64
        salt_bytes = bytes.fromhex(self.protected_salt_hex)
        self.protected_cert["client_commitment"] = commit_client_id(1, salt_bytes)
        self.protected_cert["metric_commitments"] = {
            name: _metric_commitment(name, value, self.protected_salt_hex)
            for name, value in self.baseline_cert["verification_metrics"].items()
        }
        self.baseline_validation = {
            "valid": True,
            "hash_checks": {
                "original": True,
                "unlearned": True,
                "deletion": True,
            },
        }
        self.protected_validation = {"valid": True}

    def test_reports_pass_only_when_hashes_and_outcome_match(self):
        from scripts.compare_baseline_protected import _verification_results

        self.assertEqual(
            _verification_results(
                self.baseline_cert,
                self.protected_cert,
                self.baseline_validation,
                self.protected_validation,
            ),
            (True, True),
        )

    def test_rejects_changed_protected_model_hash(self):
        from scripts.compare_baseline_protected import _verification_results

        self.protected_cert["unlearned_model_hash"] = "tampered"
        self.assertEqual(
            _verification_results(
                self.baseline_cert,
                self.protected_cert,
                self.baseline_validation,
                self.protected_validation,
            ),
            (True, False),
        )

    def test_private_registry_pairs_different_public_event_ids(self):
        from scripts.compare_baseline_protected import _verification_results

        self.protected_cert["schema_version"] = "2.0-protected"
        self.protected_cert["event_id"] = "a" * 32
        self.assertEqual(
            _verification_results(
                self.baseline_cert,
                self.protected_cert,
                self.baseline_validation,
                self.protected_validation,
                expected_protected_event_id="a" * 32,
                paired_by_private_registry=True,
                expected_client_id=1,
                protected_salt_hex=self.protected_salt_hex,
            ),
            (True, True),
        )
        self.assertEqual(
            _verification_results(
                self.baseline_cert,
                self.protected_cert,
                self.baseline_validation,
                self.protected_validation,
            ),
            (True, False),
        )
        self.assertEqual(
            _verification_results(
                self.baseline_cert,
                self.protected_cert,
                self.baseline_validation,
                self.protected_validation,
                expected_protected_event_id="b" * 32,
                paired_by_private_registry=True,
                expected_client_id=1,
                protected_salt_hex=self.protected_salt_hex,
            ),
            (True, False),
        )
        self.protected_cert["metric_commitments"]["original_global_accuracy"] = (
            "0" * 64
        )
        self.assertEqual(
            _verification_results(
                self.baseline_cert,
                self.protected_cert,
                self.baseline_validation,
                self.protected_validation,
                expected_protected_event_id="a" * 32,
                paired_by_private_registry=True,
                expected_client_id=1,
                protected_salt_hex=self.protected_salt_hex,
            ),
            (True, False),
        )

    def test_private_registry_detects_client_commitment_and_metadata_tampering(self):
        from scripts.compare_baseline_protected import _verification_results
        from certificates.protected_certificate import commit_client_id

        self.protected_cert.update({
            "schema_version": "2.0-protected",
            "event_id": "a" * 32,
            "event_sequence": 1,
            "method": "federaser",
        })
        arguments = {
            "expected_protected_event_id": "a" * 32,
            "paired_by_private_registry": True,
            "expected_client_id": 1,
            "protected_salt_hex": self.protected_salt_hex,
        }
        self.protected_cert["client_commitment"] = "0" * 64
        self.assertEqual(
            _verification_results(
                self.baseline_cert,
                self.protected_cert,
                self.baseline_validation,
                self.protected_validation,
                **arguments,
            ),
            (True, False),
        )
        self.protected_cert["client_commitment"] = commit_client_id(
            1, bytes.fromhex(self.protected_salt_hex)
        )
        self.protected_cert["method"] = "retrain"
        self.assertEqual(
            _verification_results(
                self.baseline_cert,
                self.protected_cert,
                self.baseline_validation,
                self.protected_validation,
                **arguments,
            ),
            (True, False),
        )
        self.protected_cert["method"] = "federaser"
        self.protected_cert["schema_version"] = "1.0-protected"
        self.assertEqual(
            _verification_results(
                self.baseline_cert,
                self.protected_cert,
                self.baseline_validation,
                self.protected_validation,
                **arguments,
            ),
            (True, False),
        )

    def test_v2_certificate_without_private_registry_fails_closed(self):
        from scripts.compare_baseline_protected import _verification_results

        self.protected_cert["schema_version"] = "2.0-protected"
        self.protected_cert["event_id"] = "a" * 32
        self.assertEqual(
            _verification_results(
                self.baseline_cert,
                self.protected_cert,
                self.baseline_validation,
                self.protected_validation,
            ),
            (True, False),
        )

    def test_unmapped_v2_certificate_is_explicitly_detected(self):
        from scripts.compare_baseline_protected import _unmapped_v2_certificates

        with tempfile.TemporaryDirectory() as directory:
            protected_dir = Path(directory)
            path = protected_dir / "cert_event_opaque.json"
            path.write_text(
                json.dumps({
                    "schema_version": "2.0-protected",
                    "event_id": "a" * 32,
                }),
                encoding="utf-8",
            )
            self.assertEqual(
                _unmapped_v2_certificates(protected_dir, []), [path]
            )
            mapped = {
                "protected_certificate_path": str(path),
            }
            self.assertEqual(
                _unmapped_v2_certificates(protected_dir, [mapped]), []
            )

    def test_baseline_client_identity_tampering_is_detected(self):
        from scripts.compare_baseline_protected import _verification_results

        self.baseline_cert.update({
            "event_id": "d" * 32,
            "event_sequence": 1,
            "method": "federaser",
            "client_id_hash": "wrong",
        })
        self.assertEqual(
            _verification_results(
                self.baseline_cert,
                self.protected_cert,
                self.baseline_validation,
                self.protected_validation,
                expected_client_id=1,
            ),
            (False, False),
        )

    def test_private_registry_mapping_supplies_salt_only_to_verifier(self):
        from scripts.compare_baseline_protected import (
            _private_comparison_event,
            _verification_results,
        )

        self.protected_cert["schema_version"] = "2.0-protected"
        self.protected_cert["event_id"] = "a" * 32
        event = _private_comparison_event({
            "event_sequence": 2,
            "client_id": 1,
            "method": "federaser",
            "baseline_certificate_path": "baseline.json",
            "protected_certificate_path": "protected.json",
            "unlearned_model_path": "model.pt",
            "protected_event_id": "a" * 32,
            "salt_hex": self.protected_salt_hex,
        })
        self.assertEqual(
            _verification_results(
                self.baseline_cert,
                self.protected_cert,
                self.baseline_validation,
                self.protected_validation,
                expected_protected_event_id=event["private_event_id"],
                paired_by_private_registry=event["paired_by_private_registry"],
                expected_client_id=event["client_id"],
                protected_salt_hex=event["salt_hex"],
            ),
            (True, True),
        )
        self.assertNotIn("salt_hex", self.protected_cert)
        self.assertNotIn("client_id", self.protected_cert)

    def test_public_verification_log_contains_no_private_metrics(self):
        from scripts.generate_certificates import _public_verification_log_metrics

        public_metrics = _public_verification_log_metrics({
            "original_global_accuracy": 0.69,
            "unlearned_global_accuracy": 0.67,
            "forgetting_score": 0.8,
        })
        self.assertEqual(
            public_metrics, {"verification_metrics_recorded": True}
        )

    def test_rejects_inconsistent_outcome(self):
        from scripts.compare_baseline_protected import _verification_results

        self.baseline_cert["verification_outcome"] = "FAIL"
        self.assertEqual(
            _verification_results(
                self.baseline_cert,
                self.protected_cert,
                self.baseline_validation,
                self.protected_validation,
            ),
            (False, False),
        )


# ---------------------------------------------------------------------------
# MIA result structure
# ---------------------------------------------------------------------------

class TestMIAResultStructure(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        d = Path(self._tmpdir.name)

        # Write a small synthetic model
        self.unlearned_path = d / "unl.pt"
        _write_model(self.unlearned_path, seed=7)

        # Synthetic CIFAR-10-like datasets
        class _FakeDataset:
            def __init__(self, n, seed=0):
                torch.manual_seed(seed)
                self._x = torch.randn(n, 3, 32, 32)
                self._y = torch.randint(0, 10, (n,))
            def __len__(self): return len(self._x)
            def __getitem__(self, idx): return self._x[idx], self._y[idx]

        self.train_ds = _FakeDataset(200, seed=1)
        self.test_ds  = _FakeDataset(200, seed=2)

        # Partition using indices 0..99 for the forget client
        self.forget_partition = _make_partition(3, list(range(100)))

        self.cfg = {"batch_size": 32, "num_classes": 10, "seed": 42}

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_result_has_required_keys(self):
        from attacks.membership_inference import run_membership_inference_attack
        result = run_membership_inference_attack(
            unlearned_model_path=self.unlearned_path,
            forget_client_partition=self.forget_partition,
            train_dataset=self.train_ds,
            test_dataset=self.test_ds,
            config=self.cfg,
            seed=42,
        )
        for key in ("attack_advantage", "roc_auc", "accuracy", "precision",
                    "recall", "n_members", "threshold", "attack_type"):
            self.assertIn(key, result, f"Missing key: {key}")

    def test_result_metrics_in_valid_range(self):
        from attacks.membership_inference import run_membership_inference_attack
        result = run_membership_inference_attack(
            unlearned_model_path=self.unlearned_path,
            forget_client_partition=self.forget_partition,
            train_dataset=self.train_ds,
            test_dataset=self.test_ds,
            config=self.cfg,
            seed=42,
        )
        self.assertGreaterEqual(result["roc_auc"], 0.0)
        self.assertLessEqual(result["roc_auc"], 1.0)
        self.assertGreaterEqual(result["attack_advantage"], 0.0)
        self.assertLessEqual(result["attack_advantage"], 1.0)
        self.assertGreaterEqual(result["accuracy"], 0.0)
        self.assertLessEqual(result["accuracy"], 1.0)

    def test_result_reproducible_with_same_seed(self):
        from attacks.membership_inference import run_membership_inference_attack
        r1 = run_membership_inference_attack(
            self.unlearned_path, self.forget_partition,
            self.train_ds, self.test_ds, self.cfg, seed=42,
        )
        r2 = run_membership_inference_attack(
            self.unlearned_path, self.forget_partition,
            self.train_ds, self.test_ds, self.cfg, seed=42,
        )
        self.assertAlmostEqual(r1["roc_auc"],    r2["roc_auc"],    places=6)
        self.assertAlmostEqual(r1["accuracy"],   r2["accuracy"],   places=6)
        self.assertEqual(r1["n_members"], r2["n_members"])

    def test_save_and_load_attack_result(self):
        from attacks.membership_inference import (
            run_membership_inference_attack,
            save_attack_result, load_attack_result,
        )
        d = Path(self._tmpdir.name)
        result = run_membership_inference_attack(
            self.unlearned_path, self.forget_partition,
            self.train_ds, self.test_ds, self.cfg, seed=42,
        )
        path = d / "mia.json"
        save_attack_result(result, path)
        loaded = load_attack_result(path)
        self.assertAlmostEqual(loaded["roc_auc"], result["roc_auc"], places=5)

    def test_save_raises_on_overwrite(self):
        from attacks.membership_inference import (
            run_membership_inference_attack, save_attack_result,
        )
        d = Path(self._tmpdir.name)
        result = run_membership_inference_attack(
            self.unlearned_path, self.forget_partition,
            self.train_ds, self.test_ds, self.cfg, seed=42,
        )
        path = d / "mia2.json"
        save_attack_result(result, path)
        with self.assertRaises(FileExistsError):
            save_attack_result(result, path)


# ---------------------------------------------------------------------------
# Contribution Inference — Scenario A
# ---------------------------------------------------------------------------

class TestContributionInferenceScenarioA(unittest.TestCase):

    def test_feasible_when_metrics_present(self):
        from attacks.contribution_inference import certificate_metrics_attack
        cert = {
            "verification_metrics": {
                "original_forget_accuracy":  0.72,
                "unlearned_forget_accuracy": 0.68,
                "forget_client_id": 3.0,
            }
        }
        result = certificate_metrics_attack(cert)
        self.assertTrue(result["feasible"])
        self.assertTrue(result["has_forget_accuracy_field"])
        self.assertTrue(result["client_id_explicitly_disclosed"])
        self.assertTrue(result["raw_metrics_disclosed"])
        self.assertIsNone(result["prediction"])
        self.assertIsNone(result["top1_accuracy"])
        self.assertNotIn("true_client_id", result)

    def test_metric_disclosure_inventory_does_not_accept_ground_truth(self):
        from attacks.contribution_inference import certificate_metrics_attack

        with self.assertRaises(TypeError):
            certificate_metrics_attack(
                {"verification_metrics": {"unlearned_global_accuracy": 0.7}},
                true_forget_client_id=3,
            )

    def test_infeasible_when_metrics_absent(self):
        from attacks.contribution_inference import certificate_metrics_attack
        # Protected certificate — no verification_metrics key
        cert = {"verification_outcome": "PASS"}
        result = certificate_metrics_attack(cert)
        self.assertFalse(result["feasible"])
        self.assertIsNone(result["top1_accuracy"])

    def test_infeasible_when_metrics_empty_dict(self):
        from attacks.contribution_inference import certificate_metrics_attack
        # An empty dict is treated same as absent (no metrics = infeasible)
        cert = {"verification_metrics": {}}
        result = certificate_metrics_attack(cert)
        # `not {}` is True in Python → same code path as missing key → feasible=False
        self.assertFalse(result["feasible"])
        self.assertIsNone(result["top1_accuracy"])

    def test_result_has_scenario_label(self):
        from attacks.contribution_inference import certificate_metrics_attack
        cert = {"verification_metrics": {}}
        result = certificate_metrics_attack(cert)
        self.assertEqual(
            result["attack_scenario"], "certificate_assisted_metric_disclosure"
        )


# ---------------------------------------------------------------------------
# Contribution Inference — Scenario B
# ---------------------------------------------------------------------------

class TestContributionInferenceScenarioB(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        d = Path(self._tmpdir.name)
        self.orig_path = d / "orig.pt"
        self.unl_path  = d / "unl.pt"
        _write_model(self.orig_path, seed=42)
        _write_model(self.unl_path,  seed=99)

        class _FakeDataset:
            def __init__(self, n):
                torch.manual_seed(10)
                self._x = torch.randn(n, 3, 32, 32)
                self._y = torch.randint(0, 10, (n,))
            def __len__(self): return len(self._x)
            def __getitem__(self, idx): return self._x[idx], self._y[idx]

        self.train_ds = _FakeDataset(100)
        # 3 clients, each with 10 indices
        self.partitions = [
            _make_partition(i, list(range(i * 10, i * 10 + 10)))
            for i in range(3)
        ]
        self.cfg = {"batch_size": 32, "num_classes": 10, "seed": 42}

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_result_structure(self):
        from attacks.contribution_inference import model_access_attack
        result = model_access_attack(
            original_model_path=self.orig_path,
            unlearned_model_path=self.unl_path,
            all_partitions=self.partitions,
            train_dataset=self.train_ds,
            config=self.cfg,
            true_forget_client_id=1,
            seed=42,
        )
        self.assertIn("predicted_top1",       result)
        self.assertIn("top3_predictions",     result)
        self.assertIn("top1_accuracy",        result)
        self.assertIn("top3_accuracy",        result)
        self.assertIn("per_client_gap",       result)
        self.assertIn("random_top1_baseline", result)

    def test_random_baseline_correct(self):
        from attacks.contribution_inference import model_access_attack
        result = model_access_attack(
            self.orig_path, self.unl_path, self.partitions,
            self.train_ds, self.cfg, true_forget_client_id=0, seed=42,
        )
        # 3 clients → 1/3 random baseline
        self.assertAlmostEqual(result["random_top1_baseline"], 1/3, places=5)
        self.assertAlmostEqual(result["random_top3_baseline"], 1.0, places=5)

    def test_ranked_clients_length(self):
        from attacks.contribution_inference import model_access_attack
        result = model_access_attack(
            self.orig_path, self.unl_path, self.partitions,
            self.train_ds, self.cfg, true_forget_client_id=2, seed=42,
        )
        self.assertEqual(len(result["ranked_clients"]), 3)

    def test_top1_top3_binary_values(self):
        from attacks.contribution_inference import model_access_attack
        result = model_access_attack(
            self.orig_path, self.unl_path, self.partitions,
            self.train_ds, self.cfg, true_forget_client_id=1, seed=42,
        )
        self.assertIn(result["top1_correct"], [0, 1])
        self.assertIn(result["top3_correct"], [0, 1])


# ---------------------------------------------------------------------------
# Composition attack — L(n) curve
# ---------------------------------------------------------------------------

class TestCompositionAttack(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        d = Path(self._tmpdir.name)

        class _FakeDataset:
            def __init__(self, n, seed=0):
                torch.manual_seed(seed)
                self._x = torch.randn(n, 3, 32, 32)
                self._y = torch.randint(0, 10, (n,))
            def __len__(self): return len(self._x)
            def __getitem__(self, idx): return self._x[idx], self._y[idx]

        self.train_ds = _FakeDataset(300, seed=1)
        self.test_ds  = _FakeDataset(300, seed=2)
        self.cfg = {"batch_size": 32, "num_classes": 10, "seed": 42}

        from attacks.composition_attack import UnlearningEvent
        self.events = []
        self.partitions = {}
        for i in range(4):
            p = d / f"unl_{i}.pt"
            _write_model(p, seed=i * 7)
            partition = _make_partition(i, list(range(i * 30, i * 30 + 30)))
            self.partitions[i] = partition

            cert = {
                "schema_version": "1.0",
                "verification_metrics": {
                    "unlearned_global_accuracy": 0.65,
                    "original_global_accuracy":  0.69,
                },
                "verification_outcome": "PASS",
            }
            self.events.append(UnlearningEvent(
                client_id=i,
                unlearned_model_path=p,
                certificate=cert,
                event_index=i,
                seed=42 + i,
            ))

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_run_composition_returns_expected_keys(self):
        from attacks.composition_attack import run_composition_experiment
        result = run_composition_experiment(
            events=self.events,
            forget_partitions=self.partitions,
            train_dataset=self.train_ds,
            test_dataset=self.test_ds,
            config=self.cfg,
            n_values=[1, 2, 4],
        )
        self.assertIn("leakage_advantage_nonadaptive", result)
        self.assertIn("leakage_advantage_adaptive",    result)
        self.assertIn("leakage_auc_nonadaptive",       result)
        self.assertIn("leakage_auc_adaptive",          result)
        self.assertIn("per_event_nonadaptive",         result)
        self.assertIn("per_event_adaptive",            result)
        self.assertIn("contribution_inference",        result)
        self.assertEqual(result["threat_model"], "stronger_model_access")
        self.assertNotIn("client_id", result["per_event_nonadaptive"][0])
        self.assertNotIn("client_id", result["contribution_inference"][0])

    def test_n_values_subset(self):
        from attacks.composition_attack import run_composition_experiment
        result = run_composition_experiment(
            events=self.events,
            forget_partitions=self.partitions,
            train_dataset=self.train_ds,
            test_dataset=self.test_ds,
            config=self.cfg,
            n_values=[1, 2],
        )
        # Only n=1 and n=2 should be present in curves
        for key in ("1", "2"):
            self.assertIn(key, result["leakage_advantage_nonadaptive"])
        self.assertNotIn("4", result["leakage_advantage_nonadaptive"])

    def test_leakage_values_in_range(self):
        from attacks.composition_attack import run_composition_experiment
        result = run_composition_experiment(
            events=self.events,
            forget_partitions=self.partitions,
            train_dataset=self.train_ds,
            test_dataset=self.test_ds,
            config=self.cfg,
            n_values=[1, 4],
        )
        for n_key in ("1", "4"):
            bucket = result["leakage_advantage_nonadaptive"][n_key]
            self.assertGreaterEqual(bucket["mean"], 0.0)
            self.assertLessEqual(bucket["mean"], 1.0)
            self.assertGreaterEqual(bucket["std"], 0.0)

    def test_per_event_count_matches_events(self):
        from attacks.composition_attack import run_composition_experiment
        result = run_composition_experiment(
            events=self.events,
            forget_partitions=self.partitions,
            train_dataset=self.train_ds,
            test_dataset=self.test_ds,
            config=self.cfg,
        )
        self.assertEqual(len(result["per_event_nonadaptive"]), len(self.events))
        self.assertEqual(len(result["per_event_adaptive"]),    len(self.events))

    def test_opaque_event_results_omit_private_client_mapping(self):
        from attacks.composition_attack import run_composition_experiment

        event = self.events[0]
        event.include_client_id_in_results = False
        event.public_event_id = "a" * 32
        result = run_composition_experiment(
            events=[event],
            forget_partitions=self.partitions,
            train_dataset=self.train_ds,
            test_dataset=self.test_ds,
            config=self.cfg,
            n_values=[1],
        )
        self.assertNotIn("client_id", result["per_event_nonadaptive"][0])
        self.assertNotIn("client_id", result["contribution_inference"][0])
        self.assertEqual(result["per_event_nonadaptive"][0]["event_id"], "a" * 32)

    def test_empty_events_raises(self):
        from attacks.composition_attack import run_composition_experiment
        with self.assertRaises(ValueError):
            run_composition_experiment(
                events=[],
                forget_partitions={},
                train_dataset=self.train_ds,
                test_dataset=self.test_ds,
                config=self.cfg,
            )

    def test_save_and_load_composition_result(self):
        from attacks.composition_attack import (
            run_composition_experiment,
            save_composition_result, load_composition_result,
        )
        d = Path(self._tmpdir.name)
        result = run_composition_experiment(
            events=self.events[:2],
            forget_partitions=self.partitions,
            train_dataset=self.train_ds,
            test_dataset=self.test_ds,
            config=self.cfg,
            n_values=[1, 2],
        )
        path = d / "comp.json"
        save_composition_result(result, path)
        loaded = load_composition_result(path)
        self.assertEqual(
            loaded["leakage_advantage_nonadaptive"]["1"]["mean"],
            result["leakage_advantage_nonadaptive"]["1"]["mean"],
        )


if __name__ == "__main__":
    unittest.main()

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
            }
        }
        result = certificate_metrics_attack(cert, true_forget_client_id=3)
        self.assertTrue(result["feasible"])
        self.assertTrue(result["has_forget_accuracy_field"])
        self.assertTrue(result["information_leaked"])

    def test_infeasible_when_metrics_absent(self):
        from attacks.contribution_inference import certificate_metrics_attack
        # Protected certificate — no verification_metrics key
        cert = {"verification_outcome": "PASS"}
        result = certificate_metrics_attack(cert, true_forget_client_id=3)
        self.assertFalse(result["feasible"])
        self.assertIsNone(result["top1_accuracy"])

    def test_infeasible_when_metrics_empty_dict(self):
        from attacks.contribution_inference import certificate_metrics_attack
        # An empty dict is treated same as absent (no metrics = infeasible)
        cert = {"verification_metrics": {}}
        result = certificate_metrics_attack(cert, true_forget_client_id=5)
        # `not {}` is True in Python → same code path as missing key → feasible=False
        self.assertFalse(result["feasible"])
        self.assertIsNone(result["top1_accuracy"])

    def test_result_has_scenario_label(self):
        from attacks.contribution_inference import certificate_metrics_attack
        cert = {"verification_metrics": {}}
        result = certificate_metrics_attack(cert, true_forget_client_id=0)
        self.assertEqual(result["attack_scenario"], "A_certificate_metrics_only")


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

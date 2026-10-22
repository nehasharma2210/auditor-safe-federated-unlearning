"""
tests/test_verify_unlearning.py
---------------------------------
Unit tests for unlearning/verify_unlearning.py.

Tests cover:
  - _macro_f1: per-class F1 calculation, edge cases
  - append_verification_csv: CSV creation and appending
  - save_comparison_report: JSON persistence
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

# Make the project root importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from unlearning.verify_unlearning import (
    _macro_f1,
    save_comparison_report,
    append_verification_csv,
)


class TestMacroF1(unittest.TestCase):

    def test_perfect_binary(self):
        """Perfect classifier on 2 classes → F1 = 1.0."""
        labels = [0, 0, 1, 1]
        preds  = [0, 0, 1, 1]
        self.assertAlmostEqual(_macro_f1(labels, preds, num_classes=2), 1.0)

    def test_random_binary(self):
        """All predictions wrong → F1 near 0."""
        labels = [0, 0, 1, 1]
        preds  = [1, 1, 0, 0]
        f1 = _macro_f1(labels, preds, num_classes=2)
        self.assertLessEqual(f1, 0.1)

    def test_uniform_10_class(self):
        """Perfect 10-class classifier → F1 = 1.0."""
        labels = list(range(10)) * 5
        preds  = list(range(10)) * 5
        self.assertAlmostEqual(_macro_f1(labels, preds, num_classes=10), 1.0)

    def test_all_predicted_one_class(self):
        """Pathological: all predictions = class 0."""
        labels = [0, 1, 2]
        preds  = [0, 0, 0]
        f1 = _macro_f1(labels, preds, num_classes=3)
        # Class 0: tp=1, fp=2, fn=0 → prec=1/3, rec=1.0, f1=0.5
        # Class 1: tp=0, fp=0, fn=1 → prec=0, rec=0, f1=0
        # Class 2: same as class 1 → f1=0
        # macro = (0.5 + 0 + 0) / 3
        self.assertAlmostEqual(f1, 0.5 / 3, places=5)

    def test_missing_class_in_labels(self):
        """Class with zero support is excluded from macro average."""
        labels = [0, 0, 1, 1]   # class 2 never appears in labels
        preds  = [0, 0, 1, 1]
        f1_with_skip    = _macro_f1(labels, preds, num_classes=3)
        f1_without_skip = _macro_f1(labels, preds, num_classes=2)
        # Both should be 1.0 (perfect on classes that exist)
        self.assertAlmostEqual(f1_with_skip,    1.0)
        self.assertAlmostEqual(f1_without_skip, 1.0)

    def test_empty_lists(self):
        """Empty inputs return 0.0 gracefully."""
        f1 = _macro_f1([], [], num_classes=10)
        self.assertEqual(f1, 0.0)

    def test_single_sample(self):
        """Single sample handled without division errors."""
        f1_correct = _macro_f1([3], [3], num_classes=10)
        f1_wrong   = _macro_f1([3], [7], num_classes=10)
        self.assertAlmostEqual(f1_correct, 1.0)
        self.assertAlmostEqual(f1_wrong,   0.0)

    def test_output_range(self):
        """F1 is always in [0, 1]."""
        import random
        rng = random.Random(0)
        for _ in range(20):
            n = 50
            labels = [rng.randint(0, 9) for _ in range(n)]
            preds  = [rng.randint(0, 9) for _ in range(n)]
            f1 = _macro_f1(labels, preds, num_classes=10)
            self.assertGreaterEqual(f1, 0.0)
            self.assertLessEqual(f1, 1.0)


class TestSaveComparisonReport(unittest.TestCase):

    def test_roundtrip_json(self):
        """Report saved to JSON and loaded back is identical."""
        report = {
            "forget_client_id": 3,
            "original_global_accuracy": 0.69,
            "unlearned_global_accuracy": 0.67,
            "forgetting_score": 0.02,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report.json"
            save_comparison_report(report, path)
            with path.open("r") as f:
                loaded = json.load(f)
        self.assertEqual(loaded, report)

    def test_creates_parent_dirs(self):
        """Parent directories are created if missing."""
        report = {"k": 1}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "subdir" / "deep" / "r.json"
            save_comparison_report(report, path)
            self.assertTrue(path.exists())


class TestAppendVerificationCsv(unittest.TestCase):

    def _sample_report(self, client_id: int = 0, method: str = "federaser") -> dict:
        return {
            "forget_client_id":               client_id,
            "forget_client_num_samples":       5000,
            "method":                          method,
            "original_global_accuracy":        0.69,
            "original_global_loss":            0.87,
            "original_global_f1":              0.68,
            "unlearned_global_accuracy":       0.67,
            "unlearned_global_loss":           0.91,
            "unlearned_global_f1":             0.66,
            "original_forget_accuracy":        0.72,
            "original_forget_f1":              0.71,
            "unlearned_forget_accuracy":       0.70,
            "unlearned_forget_f1":             0.69,
            "forgetting_score":                0.02,
            "weight_divergence_mean_l2":       0.1234,
            "prediction_agreement_forget_set": 0.85,
        }

    def test_creates_csv_with_header(self):
        """First append creates CSV with correct header."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "out.csv"
            append_verification_csv(self._sample_report(), path)
            self.assertTrue(path.exists())
            with path.open(newline="") as f:
                reader = csv.reader(f)
                rows = list(reader)
            self.assertGreater(len(rows), 1)  # header + data
            header = rows[0]
            self.assertIn("forget_client_id", header)
            self.assertIn("forgetting_score", header)
            self.assertIn("original_global_f1", header)

    def test_appends_without_duplicate_header(self):
        """Appending a second report does not repeat the header row."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "out.csv"
            append_verification_csv(self._sample_report(0), path)
            append_verification_csv(self._sample_report(1), path)
            with path.open(newline="") as f:
                reader = csv.reader(f)
                rows = list(reader)
            # 1 header + 2 data rows
            self.assertEqual(len(rows), 3)

    def test_method_defaults_to_unknown(self):
        """Report without 'method' key writes 'unknown' in CSV."""
        report = self._sample_report()
        del report["method"]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "out.csv"
            append_verification_csv(report, path)
            with path.open(newline="") as f:
                reader = csv.DictReader(f)
                row = next(reader)
            self.assertEqual(row["method"], "unknown")

    def test_forgetting_score_value(self):
        """Forgetting score is written to CSV correctly."""
        report = self._sample_report()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "out.csv"
            append_verification_csv(report, path)
            with path.open(newline="") as f:
                reader = csv.DictReader(f)
                row = next(reader)
            self.assertAlmostEqual(float(row["forgetting_score"]), 0.02, places=5)


if __name__ == "__main__":
    unittest.main()

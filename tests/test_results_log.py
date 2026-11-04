import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.results_log import append_experiment_result, append_training_result


class TestAppendTrainingResult(unittest.TestCase):

    def test_creates_table_and_appends_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "results.md"
            result = {
                "method": "FedAvg",
                "phase": "training",
                "round_idx": "1",
                "train_loss": 1.25,
                "test_accuracy": 0.625,
                "test_loss": 1.5,
                "elapsed_sec": 12.3,
            }

            append_training_result(path, **result)
            append_training_result(path, **result)

            contents = path.read_text(encoding="utf-8")
            self.assertEqual(contents.count("| Timestamp (UTC) |"), 1)
            self.assertEqual(contents.count("| training | FedAvg | 1 |"), 2)
            self.assertIn("test_accuracy_percent=62.50%", contents)
            self.assertIn("test_loss=1.5000", contents)
            self.assertIn("train_loss=1.2500", contents)

    def test_records_unlearning_without_train_loss(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "results.md"

            append_training_result(
                path,
                method="FedEraser",
                phase="unlearning",
                round_idx="final",
                train_loss=None,
                test_accuracy=0.7,
                test_loss=0.9,
                elapsed_sec=3.2,
                details="forget_client=2",
            )

            contents = path.read_text(encoding="utf-8")
            self.assertIn("test_accuracy_percent=70.00%", contents)
            self.assertIn("test_loss=0.9000", contents)
            self.assertIn("notes=forget_client=2", contents)

    def test_records_multiple_pipeline_stages(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "results.md"

            append_experiment_result(
                path,
                stage="Attacks",
                method="MIA",
                event="client 2",
                metrics={"roc_auc": 0.61, "attack_advantage": 0.12},
                artifact="results/comparison_summary.json",
            )

            contents = path.read_text(encoding="utf-8")
            self.assertIn("| Attacks | MIA | client 2 |", contents)
            self.assertIn("roc_auc=0.6100; attack_advantage=0.1200", contents)
            self.assertIn("results/comparison_summary.json", contents)


if __name__ == "__main__":
    unittest.main()

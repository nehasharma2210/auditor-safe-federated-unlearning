import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis.leakage_analysis import plot_single_vs_composed


class TestPlotSingleVsComposed(unittest.TestCase):

    def test_plots_one_event_composition_result(self):
        result = {
            "leakage_advantage_nonadaptive": {"1": {"mean": 0.1, "std": 0.0}},
            "leakage_auc_nonadaptive": {"1": {"mean": 0.6, "std": 0.0}},
            "leakage_advantage_adaptive": {"1": {"mean": 0.1, "std": 0.0}},
            "leakage_auc_adaptive": {"1": {"mean": 0.6, "std": 0.0}},
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "single_vs_composed.png"

            plot_single_vs_composed(result, output)

            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()

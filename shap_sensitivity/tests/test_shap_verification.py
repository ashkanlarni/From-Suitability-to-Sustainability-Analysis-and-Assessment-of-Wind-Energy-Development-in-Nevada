"""Verification suite for the Nevada Wind-Farm Random Forest + SHAP sensitivity module."""

from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from openpyxl import load_workbook

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT / "src"))

from wind_shap_sensitivity import run_full_shap_pipeline

INPUT_XLSX = MODULE_ROOT / "data" / "WIND_FARM_SHAP_INPUT_DATA.xlsx"
EXPECTED_SHA256 = "5441dc8cd255f08c4c08106a2b52f8125e6e5afe91486ef84511990c1af57619"


class TestWindFarmShapVerification(unittest.TestCase):
    """Verify input integrity, exact numerical parity with manuscript run, additivity, and exports."""

    def test_input_workbook_checksum_and_full_pipeline_parity(self) -> None:
        self.assertTrue(INPUT_XLSX.is_file(), f"Missing input file: {INPUT_XLSX}")
        digest = hashlib.sha256(INPUT_XLSX.read_bytes()).hexdigest()
        self.assertEqual(digest, EXPECTED_SHA256)

        with tempfile.TemporaryDirectory() as tmp:
            res = run_full_shap_pipeline(input_excel=INPUT_XLSX, output_dir=Path(tmp), generate_plots=True)
            art = res["artifacts"]

            # 1. Dataset dimensions & split sizes
            self.assertEqual(art.cleaned_data.shape, (7526, 7))
            self.assertEqual(len(art.X_train), 6020)
            self.assertEqual(len(art.X_test), 1506)

            # 2. Exact parity with Random Forest metrics
            metrics = dict(zip(art.model_metrics["Metric"], art.model_metrics["Value"]))
            self.assertAlmostEqual(metrics["Training R2"], 0.8420, places=4)
            self.assertAlmostEqual(metrics["Testing R2"], 0.7756, places=4)
            self.assertAlmostEqual(metrics["RMSE"], 0.0769, places=4)
            self.assertAlmostEqual(metrics["MAE"], 0.0604, places=4)
            self.assertAlmostEqual(metrics["Out-of-bag R2"], 0.7662, places=4)
            self.assertAlmostEqual(metrics["Mean CV R2"], 0.6222, places=3)
            self.assertAlmostEqual(metrics["Shuffled 5-Fold CV R2 Mean"], 0.7696, places=4)

            # 3. Exact 6-decimal parity with Global Mean |SHAP| ranking
            expected_ranking = [
                ("Wind_Speed", 0.092623),
                ("Transmission", 0.023856),
                ("Elevation", 0.012113),
                ("Residential_Distance", 0.010362),
                ("Main_Road", 0.006913),
                ("Slope", 0.004081),
            ]
            actual_criteria = list(art.global_shap_importance["Criterion"])
            self.assertEqual(actual_criteria, [c for c, _ in expected_ranking])
            for (_, exp_val), act_val in zip(
                expected_ranking, art.global_shap_importance["Mean_Absolute_SHAP_Value"]
            ):
                self.assertAlmostEqual(float(act_val), exp_val, places=6)

            # 4. Exact TreeSHAP local additivity check & zero leaked figures
            shap_cols = [f"SHAP_{c}" for c in art.X_test.columns]
            recon = art.local_shap_table["Base_Value"] + art.local_shap_table[shap_cols].sum(axis=1)
            np.testing.assert_allclose(
                recon.to_numpy(),
                art.local_shap_table["Predicted_Suitability"].to_numpy(),
                rtol=0,
                atol=1e-12,
            )
            self.assertEqual(len(plt.get_fignums()), 0)

            # 5. Verify all 8 PNG plots and all 8 Excel sheets exist
            self.assertTrue(Path(res["summary_plot"]).is_file())
            self.assertTrue(Path(res["bar_plot"]).is_file())
            self.assertEqual(len(res["dependence_plots"]), 6)
            for _, p in res["dependence_plots"]:
                self.assertTrue(Path(p).is_file())

            wb = load_workbook(res["excel_path"], read_only=True)
            expected_sheets = [
                "Cleaned_Data",
                "Model_Metrics",
                "Predictions",
                "Global_SHAP_Ranking",
                "Local_SHAP_Values",
                "SHAP_Only_Values",
                "SHAP_Global_Figures",
                "SHAP_Dependence_Plots",
            ]
            self.assertEqual(wb.sheetnames, expected_sheets)
            wb.close()


if __name__ == "__main__":
    unittest.main()

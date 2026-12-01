#!/usr/bin/env python3
"""CLI runner for Wind-Farm Random Forest + SHAP Global & Local Sensitivity Analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT / "src"))

from wind_shap_sensitivity import run_full_shap_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Random Forest + TreeSHAP global and local sensitivity analysis for Nevada wind-farm suitability."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=MODULE_ROOT / "data" / "WIND_FARM_SHAP_INPUT_DATA.xlsx",
        help="Path to input Excel workbook (`WIND_FARM_SHAP_INPUT_DATA.xlsx`).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MODULE_ROOT / "outputs",
        help="Directory where `WIND_FARM_SHAP_RESULTS.xlsx` and `SHAP_Figures/` will be written.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Export numeric tables to Excel without rendering PNG figures.",
    )
    args = parser.parse_args()

    result = run_full_shap_pipeline(
        input_excel=args.input,
        output_dir=args.output_dir,
        generate_plots=not args.skip_plots,
    )
    artifacts = result["artifacts"]

    print("========== RANDOM FOREST + SHAP SENSITIVITY SUMMARY ==========")
    print(f"Cleaned samples: {len(artifacts.cleaned_data)} (train={len(artifacts.X_train)}, test={len(artifacts.X_test)})")
    print("\nModel Metrics:")
    print(artifacts.model_metrics.to_string(index=False))
    print("\nGlobal SHAP Ranking:")
    print(artifacts.global_shap_importance.to_string(index=False))
    print(f"\nResults workbook saved to: {result['excel_path']}")
    if not args.skip_plots:
        print(f"Figures saved to:          {result['figure_dir']}")


if __name__ == "__main__":
    main()

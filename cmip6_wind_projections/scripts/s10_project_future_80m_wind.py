"""Stage 10 (Step 3.5B-B + Notebook Cell 114): Project future 80-m wind speed rasters across Nevada.

Applies bilinearly interpolated 3-model CommonMask MME ratios (`V_future = V_current * Ratio_MME`):
  1. Projects onto `Nevada_Current_WindSpeed_Aligned_to_SuitabilityGrid.tif` producing
     `Step_3_5B_B_Nevada_Future_80m_WindSpeed_{scenario}_{period}_MME.tif`.
  2. If the full unmasked `Wind speed.tif` raster is available, also produces the continuous
     full-state rasters `Nevada_FULL_80m_Wind_{SCENARIO}_{PERIOD}.tif` preferred by the final map plot.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nevada_wind_cmip6.config import PipelineConfig, load_config
from nevada_wind_cmip6.constants import FUTURE_PANELS
from nevada_wind_cmip6.manifest import update_methods_manifest, write_step_log
from nevada_wind_cmip6.spatial import (
    apply_multiplicative_delta_ratio,
    reproject_ratio_to_baseline_grid,
    write_single_band_geotiff,
)


def project_future_80m_wind(cfg: PipelineConfig) -> dict[str, Path]:
    """Generate aligned future 80-m wind GeoTIFFs and summary CSV."""
    cfg.ensure_dirs()
    output_nodata = -9999.0
    baseline_suit_tif = cfg.resolve_input_file(cfg.current_suitability_wind_tif)

    try:
        baseline_full_tif: Path | None = cfg.resolve_input_file(cfg.current_full_wind_tif)
    except FileNotFoundError:
        baseline_full_tif = None

    summary_rows: list[dict[str, object]] = []
    generated: dict[str, Path] = {}

    for panel_key, scenario, period_key, _ in FUTURE_PANELS:
        ratio_tif = cfg.resolve_input_file(
            f"Step_3_5A_R_MME_{scenario}_{period_key}_Wind_Ratio_CommonMask.tif"
        )

        # 1. Suitability-grid future 80-m wind speed (Step 3.5B-B)
        cur_vals, cur_valid, aligned_ratio, profile = reproject_ratio_to_baseline_grid(
            ratio_tif=ratio_tif,
            baseline_tif=baseline_suit_tif,
            output_nodata=output_nodata,
        )

        aligned_ratio_out = (
            cfg.future_suitability_wind_dir
            / f"Step_3_5B_B_MME_{scenario}_{period_key}_Wind_Ratio_Aligned_to_SuitabilityGrid.tif"
        )
        write_single_band_geotiff(
            aligned_ratio_out,
            aligned_ratio,
            profile,
            dtype="float32",
            nodata=output_nodata,
            band_description="MME_wind_change_ratio",
        )

        fut_suit, stats = apply_multiplicative_delta_ratio(
            cur_vals, cur_valid, aligned_ratio, nodata_value=output_nodata
        )
        fut_suit_out = (
            cfg.future_suitability_wind_dir
            / f"Step_3_5B_B_Nevada_Future_80m_WindSpeed_{scenario}_{period_key}_MME.tif"
        )
        write_single_band_geotiff(
            fut_suit_out,
            fut_suit,
            profile,
            dtype="float32",
            nodata=output_nodata,
            band_description=f"Future_80m_wind_speed_{scenario}_{period_key}_MME",
        )
        generated[f"suitability_{panel_key}"] = fut_suit_out
        summary_rows.append(
            {
                "grid_domain": "suitability_grid",
                "scenario": scenario,
                "period": period_key,
                **stats,
                "output_file": fut_suit_out.name,
            }
        )

        # 2. Full-Nevada continuous 80-m wind speed (Notebook Cell 114, if unmasked baseline exists)
        if baseline_full_tif is not None:
            f_vals, f_valid, f_ratio, f_prof = reproject_ratio_to_baseline_grid(
                ratio_tif=ratio_tif,
                baseline_tif=baseline_full_tif,
                output_nodata=output_nodata,
            )
            fut_full, full_stats = apply_multiplicative_delta_ratio(
                f_vals, f_valid, f_ratio, nodata_value=output_nodata
            )
            fut_full_out = cfg.future_full_wind_dir / f"Nevada_FULL_80m_Wind_{panel_key}.tif"
            write_single_band_geotiff(
                fut_full_out,
                fut_full,
                f_prof,
                dtype="float32",
                nodata=output_nodata,
                band_description=f"Nevada_FULL_80m_Wind_{panel_key}",
            )
            generated[f"full_{panel_key}"] = fut_full_out
            summary_rows.append(
                {
                    "grid_domain": "full_nevada",
                    "scenario": scenario,
                    "period": period_key,
                    **full_stats,
                    "output_file": fut_full_out.name,
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = cfg.table_dir / "Step_3_5B_B_MME_Future_80m_WindSpeed_Summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    write_step_log(
        cfg.log_dir,
        "Step_3_5B_B_MME_Future_80m_WindSpeed_Generation.txt",
        "STEP 3.5B-B - FUTURE 80-m WIND-SPEED GENERATION",
        {"SUMMARY": summary_df},
    )
    update_methods_manifest(
        cfg.log_dir,
        "3.5B-B",
        {
            "Purpose": "Apply bilinearly interpolated CommonMask MME ratios to current Nevada 80-m wind baseline",
            "Formula": "V_future_80m(x,y) = V_current_80m(x,y) * MME_ratio(x,y)",
            "Primary_output": summary_csv.name,
        },
    )
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    args = parser.parse_args()
    project_future_80m_wind(load_config(args.config))


if __name__ == "__main__":
    main()

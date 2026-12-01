"""Stage 09 (Steps 3.5A + 3.5A-R): Statewide NEX-GDDP-CMIP6 wind change ratios & CommonMask MME.

Fixes the original Step 3.5A Earth Engine MME mask bug at the source:
  1. Exports the 12 individual GCM ratio rasters (`V_future / V_hist_1950_2014`) via Earth Engine / geemap
     (if `--export-gee` is passed or if individual GeoTIFFs are not yet on disk).
  2. Always constructs the 4 MME ratio rasters locally (`Step_3_5A_R_MME_*_Wind_Ratio_CommonMask.tif`)
     using the strict intersection of valid positive pixels across CanESM5, BCC-CSM2-MR, and GFDL-ESM4.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nevada_wind_cmip6.config import PipelineConfig, load_config
from nevada_wind_cmip6.constants import NEX_CRS, NEX_GEE_TRANSFORM
from nevada_wind_cmip6.manifest import update_methods_manifest, write_step_log
from nevada_wind_cmip6.spatial import compute_common_mask_mme_ratio, write_single_band_geotiff


def _model_ratio_filename(model: str, scenario: str, period: str) -> str:
    safe_model = model.replace("-", "_")
    return f"Step_3_5A_{safe_model}_{scenario}_{period}_Wind_Ratio.tif"


def export_individual_model_ratios_gee(cfg: PipelineConfig) -> list[Path]:
    """Export the 12 individual-model future/historical `sfcWind` ratio GeoTIFFs over Nevada."""
    import ee
    import geemap

    ee.Initialize(project=cfg.gee_project_id)
    cfg.ensure_dirs()

    nevada = ee.FeatureCollection("TIGER/2018/States").filter(ee.Filter.eq("NAME", "Nevada")).geometry()
    hist_end_excl = f"{int(cfg.nex_hist_end_date[:4]) + 1}-01-01"

    exported: list[Path] = []
    for model in cfg.models:
        hist_mean = (
            ee.ImageCollection(cfg.nex_collection)
            .filter(ee.Filter.eq("model", model))
            .filter(ee.Filter.eq("scenario", "historical"))
            .filterDate(cfg.nex_hist_start_date, hist_end_excl)
            .select("sfcWind")
            .mean()
            .clip(nevada)
        )
        for scenario in cfg.scenarios:
            for period_key, (f_start, f_end) in cfg.future_periods.items():
                f_end_excl = f"{int(f_end[:4]) + 1}-01-01"
                fut_mean = (
                    ee.ImageCollection(cfg.nex_collection)
                    .filter(ee.Filter.eq("model", model))
                    .filter(ee.Filter.eq("scenario", scenario))
                    .filterDate(f_start, f_end_excl)
                    .select("sfcWind")
                    .mean()
                    .clip(nevada)
                )
                ratio_img = fut_mean.divide(hist_mean).rename("wind_ratio")
                out_tif = cfg.raster_dir / _model_ratio_filename(model, scenario, period_key)
                geemap.ee_export_image(
                    ratio_img,
                    filename=str(out_tif),
                    crs=NEX_CRS,
                    crs_transform=NEX_GEE_TRANSFORM,
                    region=nevada,
                    file_per_band=False,
                )
                exported.append(out_tif)
    return exported


def assemble_common_mask_mme_rasters(cfg: PipelineConfig) -> dict[str, Path]:
    """Build the 4 CommonMask MME ratio rasters and inter-model spread statistics locally."""
    import rasterio

    cfg.ensure_dirs()
    mme_summary_rows: list[dict[str, object]] = []
    indiv_stats_rows: list[dict[str, object]] = []
    spread_rows: list[dict[str, object]] = []
    saved_mme: dict[str, Path] = {}

    for scenario in cfg.scenarios:
        for period_key in cfg.future_periods:
            model_arrays: dict[str, np.ndarray] = {}
            ref_profile = None

            for model in cfg.models:
                tif_path = cfg.resolve_input_file(_model_ratio_filename(model, scenario, period_key))
                with rasterio.open(tif_path) as src:
                    ma = src.read(1, masked=True)
                    arr = np.asarray(ma.filled(np.nan), dtype=np.float64)
                    if src.nodata is not None:
                        arr[arr == src.nodata] = np.nan
                    arr[arr <= 0.0] = np.nan
                    model_arrays[model] = arr
                    if ref_profile is None:
                        ref_profile = src.profile.copy()

                valid_m = arr[np.isfinite(arr)]
                indiv_stats_rows.append(
                    {
                        "model": model,
                        "scenario": scenario,
                        "period": period_key,
                        "valid_pixels": int(valid_m.size),
                        "ratio_min": float(np.min(valid_m)),
                        "ratio_mean": float(np.mean(valid_m)),
                        "ratio_max": float(np.max(valid_m)),
                        "ratio_std": float(np.std(valid_m, ddof=1)),
                        "mean_change_percent": float((np.mean(valid_m) - 1.0) * 100.0),
                    }
                )

            mme_arr, _, mme_stats = compute_common_mask_mme_ratio(model_arrays)
            out_name = f"Step_3_5A_R_MME_{scenario}_{period_key}_Wind_Ratio_CommonMask.tif"
            out_path = write_single_band_geotiff(
                cfg.raster_dir / out_name,
                mme_arr,
                ref_profile or {},
                dtype="float32",
                nodata=np.nan,
                band_description="MME_future_historical_wind_ratio",
            )
            saved_mme[f"{scenario}_{period_key}"] = out_path

            mme_summary_rows.append(
                {
                    "scenario": scenario,
                    "period": period_key,
                    **mme_stats,
                    "output_file": out_name,
                }
            )

            means = [float(np.nanmean(model_arrays[m])) for m in cfg.models]
            spread_rows.append(
                {
                    "scenario": scenario,
                    "period": period_key,
                    "min_model_mean_ratio": min(means),
                    "max_model_mean_ratio": max(means),
                    "inter_model_range_ratio": max(means) - min(means),
                    "inter_model_std_ratio": float(np.std(means, ddof=1)),
                }
            )

    indiv_df = pd.DataFrame(indiv_stats_rows)
    spread_df = pd.DataFrame(spread_rows)
    mme_df = pd.DataFrame(mme_summary_rows)

    indiv_csv = cfg.table_dir / "Step_3_5A_NEX_CMIP6_Wind_Ratio_Raster_Statistics.csv"
    spread_csv = cfg.table_dir / "Step_3_5A_Inter_Model_Wind_Change_Spread.csv"
    mme_csv = cfg.table_dir / "Step_3_5A_R_Corrected_MME_Wind_Ratio_Statistics.csv"

    indiv_df.to_csv(indiv_csv, index=False)
    spread_df.to_csv(spread_csv, index=False)
    mme_df.to_csv(mme_csv, index=False)

    write_step_log(
        cfg.log_dir,
        "Step_3_5A_Statewide_CommonMask_Wind_Ratios.txt",
        "STEPS 3.5A & 3.5A-R - STATEWIDE CMIP6 WIND RATIOS (COMMON VALID MASK)",
        {"MME COMMON-MASK SUMMARY": mme_df, "INTER-MODEL SPREAD": spread_df},
    )
    update_methods_manifest(
        cfg.log_dir,
        "3.5A-R",
        {
            "Purpose": "Compute statewide NEX-GDDP-CMIP6 future/historical wind ratios on strict 3-model CommonMask",
            "Historical_period": f"{cfg.nex_hist_start_date[:4]}-{cfg.nex_hist_end_date[:4]}",
            "Models": "; ".join(cfg.models),
            "Primary_output": mme_csv.name,
        },
    )
    return saved_mme


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--export-gee",
        action="store_true",
        help="Run Earth Engine exports for the 12 individual GCM ratio rasters before building CommonMask MME.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.export_gee:
        export_individual_model_ratios_gee(cfg)
    assemble_common_mask_mme_rasters(cfg)


if __name__ == "__main__":
    main()

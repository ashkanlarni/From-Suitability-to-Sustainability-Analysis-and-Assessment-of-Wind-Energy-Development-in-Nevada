"""Stage 12 (Notebook Cells 109 + 118 + 123): Future wind-farm suitability & 20-site evaluation.

Previously existed only inside `9aug wind .ipynb`:
  1. Updates current wind-farm suitability scores and 5-class suitability index maps under all 4 CMIP6
     scenarios using `wind_weight = 51` and the `< 5.0 m/s` restriction rule while keeping all non-wind
     criteria strictly unchanged.
  2. Extracts current and future 80-m wind speeds (center cell first, 3x3 valid-neighbor fallback for
     continuous rasters; center-only for categorical classes) across the 20 proposed Nevada wind-farm sites.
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
from nevada_wind_cmip6.constants import FUTURE_PANELS, get_proposed_locations_dataframe
from nevada_wind_cmip6.manifest import update_methods_manifest
from nevada_wind_cmip6.spatial import (
    classify_suitability_value,
    compute_future_suitability_arrays,
    sample_locations_from_geotiff,
    write_single_band_geotiff,
)


def evaluate_20_proposed_sites(cfg: PipelineConfig) -> Path:
    """Extract current & future 80-m wind speeds at the 20 proposed Nevada wind-farm sites."""
    cfg.ensure_dirs()
    locs = get_proposed_locations_dataframe()
    cur_tif = cfg.resolve_input_file(cfg.current_suitability_wind_tif)

    cur_df = sample_locations_from_geotiff(cur_tif, locs, allow_3x3_fallback=True).rename(
        columns={"value": "Current_80m_Wind_m_s", "method": "Current_Extraction_Method"}
    )[["Location_ID", "Longitude", "Latitude", "Current_80m_Wind_m_s", "Current_Extraction_Method"]]

    merged = cur_df.copy()
    for panel_key, scenario, period_key, _ in FUTURE_PANELS:
        fut_tif = cfg.resolve_input_file(
            f"Step_3_5B_B_Nevada_Future_80m_WindSpeed_{scenario}_{period_key}_MME.tif"
        )
        f_df = sample_locations_from_geotiff(fut_tif, locs, allow_3x3_fallback=True)
        merged[f"{panel_key}_Wind_m_s"] = f_df["value"].to_numpy()
        merged[f"{panel_key}_Change_Percent"] = (
            (merged[f"{panel_key}_Wind_m_s"] - merged["Current_80m_Wind_m_s"])
            / merged["Current_80m_Wind_m_s"]
            * 100.0
        )

    out_csv = cfg.table_dir / "Step_3_5C_20_Proposed_Locations_Current_and_Future_80m_WindSpeed.csv"
    merged.to_csv(out_csv, index=False)
    return out_csv


def generate_future_suitability_maps(cfg: PipelineConfig) -> dict[str, Path]:
    """Generate future suitability value & class GeoTIFFs and class-count summaries."""
    import rasterio
    from rasterio.warp import Resampling, reproject

    cfg.ensure_dirs()
    suit_val_tif = cfg.resolve_input_file(cfg.current_suitability_value_tif)
    wind_cls_tif = cfg.resolve_input_file(cfg.current_wind_class_tif)
    cur_wind_tif = cfg.resolve_input_file(cfg.current_suitability_wind_tif)

    with rasterio.open(suit_val_tif) as ref_src:
        ref_prof = ref_src.profile.copy()
        ref_crs = ref_src.crs
        ref_transform = ref_src.transform
        suit_ma = ref_src.read(1, masked=True)
        suit_arr = np.asarray(suit_ma.filled(np.nan), dtype=np.float32)

    def _align_to_ref(path: Path, resampling: Resampling) -> np.ndarray:
        with rasterio.open(path) as src:
            ma = src.read(1, masked=True)
            src_arr = np.asarray(ma.filled(np.nan), dtype=np.float32)
            dst_arr = np.full(suit_arr.shape, np.nan, dtype=np.float32)
            reproject(
                source=src_arr,
                destination=dst_arr,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=np.nan,
                dst_transform=ref_transform,
                dst_crs=ref_crs,
                dst_nodata=np.nan,
                resampling=resampling,
            )
            return dst_arr

    cur_wind_cls = _align_to_ref(wind_cls_tif, Resampling.nearest)
    cur_wind_spd = _align_to_ref(cur_wind_tif, Resampling.bilinear)

    out_dir = cfg.raster_dir / "FINAL_CMIP6_SUITABILITY_MAPS"
    out_dir.mkdir(parents=True, exist_ok=True)

    cur_eligible = np.isfinite(suit_arr) & np.isfinite(cur_wind_cls) & (cur_wind_spd >= cfg.wind_restriction_threshold_m_s)
    cur_val_clean = np.where(cur_eligible, suit_arr, np.nan)
    cur_idx = classify_suitability_value(cur_val_clean)

    class_labels = {
        0: "Restricted",
        1: "Moderately suitable (<300)",
        2: "Suitable (300-<350)",
        3: "Highly suitable (350-400)",
        4: "Most suitable (>400)",
    }

    summary_rows: list[dict[str, object]] = []
    for code, label in class_labels.items():
        summary_rows.append({"Scenario": "Current", "Class_Code": code, "Class_Name": label, "Pixel_Count": int(np.sum(cur_idx == code))})

    saved_paths: dict[str, Path] = {}
    for panel_key, scenario, period_key, _ in FUTURE_PANELS:
        fut_wind_tif = cfg.resolve_input_file(
            f"Step_3_5B_B_Nevada_Future_80m_WindSpeed_{scenario}_{period_key}_MME.tif"
        )
        fut_wind_spd = _align_to_ref(fut_wind_tif, Resampling.bilinear)
        fut_val, fut_idx = compute_future_suitability_arrays(
            current_suitability_value=suit_arr,
            current_wind_class=cur_wind_cls,
            future_wind_speed=fut_wind_spd,
            wind_weight=cfg.wind_suitability_weight,
            restriction_threshold_m_s=cfg.wind_restriction_threshold_m_s,
        )

        val_out = write_single_band_geotiff(
            out_dir / f"Nevada_Future_Suitability_Value_{panel_key}.tif",
            np.where(np.isfinite(fut_val), fut_val, -9999.0),
            ref_prof,
            dtype="float32",
            nodata=-9999.0,
            band_description=f"Future_Suitability_Value_{panel_key}",
        )
        idx_out = write_single_band_geotiff(
            out_dir / f"Nevada_Suitability_Index_{panel_key}.tif",
            fut_idx,
            ref_prof,
            dtype="uint8",
            nodata=255,
            band_description=f"Future_Suitability_Index_{panel_key}",
        )
        saved_paths[f"value_{panel_key}"] = val_out
        saved_paths[f"index_{panel_key}"] = idx_out

        for code, label in class_labels.items():
            summary_rows.append(
                {
                    "Scenario": panel_key,
                    "Class_Code": code,
                    "Class_Name": label,
                    "Pixel_Count": int(np.sum(fut_idx == code)),
                }
            )

    summary_csv = cfg.table_dir / "Nevada_CMIP6_Current_and_Future_Suitability_Class_Summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    saved_paths["summary_csv"] = summary_csv
    return saved_paths


def run_suitability_and_site_workflow(cfg: PipelineConfig, sites_only: bool = False) -> dict[str, Path]:
    """Run 20-site wind evaluation and (optionally) full future suitability map generation."""
    sites_csv = evaluate_20_proposed_sites(cfg)
    outputs: dict[str, Path] = {"sites_csv": sites_csv}
    if not sites_only:
        outputs.update(generate_future_suitability_maps(cfg))

    update_methods_manifest(
        cfg.log_dir,
        "3.5C-Suitability",
        {
            "Purpose": "Evaluate 20 proposed wind-farm sites and recalculate future CMIP6 suitability maps",
            "Wind_weight": cfg.wind_suitability_weight,
            "Wind_restriction_m_s": cfg.wind_restriction_threshold_m_s,
            "Primary_output": sites_csv.name,
        },
    )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    parser.add_argument("--sites-only", action="store_true", help="Only extract wind speeds at the 20 proposed sites.")
    args = parser.parse_args()
    run_suitability_and_site_workflow(load_config(args.config), sites_only=args.sites_only)


if __name__ == "__main__":
    main()

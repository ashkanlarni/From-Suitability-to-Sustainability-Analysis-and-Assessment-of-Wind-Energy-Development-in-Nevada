"""Stage 01 (Steps 2.3 + 3.1 + 3.3B): ERA5 10m/100m climatology & NEX-aligned wind-shear alpha.

Previously existed only inside `9aug wind .ipynb` (Cells 22, 36, 41).
Supports two modes:
  1. `--mode gee-export`: Exports 1980-2014 ERA5 V10 and V100 climatologies over Nevada via Earth Engine.
  2. `--mode align-local`: Aligns exported ERA5 V10/V100 rasters onto the native 0.25-deg NEX-GDDP-CMIP6
     grid, computes `alpha = ln(V100 / V10) / ln(10)` and `V80`, and crops to the exact NEX extent.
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
from nevada_wind_cmip6.constants import NEX_CRS, NEX_RES_DEG
from nevada_wind_cmip6.manifest import update_methods_manifest, write_step_log
from nevada_wind_cmip6.shear import compute_wind_shear_alpha, extrapolate_wind_power_law
from nevada_wind_cmip6.spatial import (
    crop_era5_to_nex_extent,
    snap_bounds_to_nex_grid,
    write_single_band_geotiff,
)


def export_era5_climatology_gee(cfg: PipelineConfig) -> pd.DataFrame:
    """Submit Earth Engine tasks for 1980-2014 ERA5 V10 and V100 climatologies over Nevada."""
    import ee

    ee.Initialize(project=cfg.gee_project_id)
    cfg.ensure_dirs()

    states = ee.FeatureCollection("TIGER/2018/States")
    nevada = states.filter(ee.Filter.eq("NAME", "Nevada")).geometry()

    def hourly_speed(img: "ee.Image") -> "ee.Image":
        u10 = img.select("u_component_of_wind_10m")
        v10 = img.select("v_component_of_wind_10m")
        u100 = img.select("u_component_of_wind_100m")
        v100 = img.select("v_component_of_wind_100m")
        v10_spd = u10.pow(2).add(v10.pow(2)).sqrt().rename("V10")
        v100_spd = u100.pow(2).add(v100.pow(2)).sqrt().rename("V100")
        return ee.Image.cat([v10_spd, v100_spd]).copyProperties(img, ["system:time_start"])

    end_exclusive = f"{int(cfg.eval_end_date[:4]) + 1}-01-01"
    era5_clim = (
        ee.ImageCollection(cfg.era5_collection)
        .filterDate(cfg.eval_start_date, end_exclusive)
        .filterBounds(nevada)
        .map(hourly_speed)
        .mean()
        .clip(nevada)
    )

    scale = era5_clim.select("V10").projection().nominalScale().getInfo()
    stats = era5_clim.reduceRegion(
        reducer=ee.Reducer.minMax().combine(reducer2=ee.Reducer.mean(), sharedInputs=True),
        geometry=nevada,
        scale=scale,
        maxPixels=1_000_000_000,
        bestEffort=True,
    ).getInfo()

    stats_df = pd.DataFrame(
        {
            "Period": ["1980-2014", "1980-2014"],
            "Height_m": [10, 100],
            "Minimum_m_s": [stats.get("V10_min"), stats.get("V100_min")],
            "Mean_m_s": [stats.get("V10_mean"), stats.get("V100_mean")],
            "Maximum_m_s": [stats.get("V10_max"), stats.get("V100_max")],
        }
    )
    stats_csv = cfg.table_dir / "Step_2_3_ERA5_1980_2014_Climatology_Statistics.csv"
    stats_df.to_csv(stats_csv, index=False)

    for band, prefix in (
        ("V10", "Step_2_3_ERA5_V10_Climatology_1980_2014_Nevada"),
        ("V100", "Step_2_3_ERA5_V100_Climatology_1980_2014_Nevada"),
    ):
        task = ee.batch.Export.image.toDrive(
            image=era5_clim.select(band),
            description=prefix,
            folder="03_Rasters",
            fileNamePrefix=prefix,
            region=nevada,
            crs=NEX_CRS,
            crsTransform=[0.25, 0.0, -180.125, 0.0, -0.25, 90.125],
            maxPixels=1_000_000_000,
            fileFormat="GeoTIFF",
        )
        task.start()

    write_step_log(
        cfg.log_dir,
        "Step_2_3_ERA5_1980_2014_Climatology.txt",
        "STEP 2.3 - ERA5 CLIMATOLOGICAL WIND SPEED",
        {"REFERENCE PERIOD": "1980-2014", "SUMMARY": stats_df},
    )
    return stats_df


def align_era5_and_compute_alpha_local(
    cfg: PipelineConfig,
    nex_reference_tif: Path | None = None,
) -> tuple[Path, Path]:
    """Resample ERA5 V10 & V100 onto the native NEX grid, compute `alpha` and `V80`, and match NEX extent."""
    import rasterio
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, reproject

    cfg.ensure_dirs()

    multiband = cfg.raster_dir / "Step_2_3_2_4_ERA5_V10_V100_ALPHA_V80_1980_2014_Nevada.tif"
    if multiband.is_file():
        with rasterio.open(multiband) as src:
            src_crs, src_transform, src_bounds = src.crs, src.transform, src.bounds
            v10_src = src.read(1, masked=True).filled(np.nan).astype(np.float32)
            v100_src = src.read(2, masked=True).filled(np.nan).astype(np.float32)
    else:
        v10_tif = cfg.resolve_input_file("Step_2_3_ERA5_V10_Climatology_1980_2014_Nevada.tif")
        v100_tif = cfg.resolve_input_file("Step_2_3_ERA5_V100_Climatology_1980_2014_Nevada.tif")
        with rasterio.open(v10_tif) as src10:
            src_crs, src_transform, src_bounds = src10.crs, src10.transform, src10.bounds
            v10_src = src10.read(1, masked=True).filled(np.nan).astype(np.float32)
        with rasterio.open(v100_tif) as src100:
            v100_src = src100.read(1, masked=True).filled(np.nan).astype(np.float32)

    left, bottom, right, top, dst_w, dst_h = snap_bounds_to_nex_grid(
        src_bounds.left, src_bounds.bottom, src_bounds.right, src_bounds.top
    )
    dst_transform = Affine(NEX_RES_DEG, 0.0, left, 0.0, -NEX_RES_DEG, top)

    v10_nex = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
    v100_nex = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
    for src_arr, dst_arr in ((v10_src, v10_nex), (v100_src, v100_nex)):
        reproject(
            source=src_arr,
            destination=dst_arr,
            src_transform=src_transform,
            src_crs=src_crs,
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs=NEX_CRS,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    alpha_nex = compute_wind_shear_alpha(v10_nex, v100_nex, z_low_m=10.0, z_high_m=100.0).astype(np.float32)
    v80_nex = extrapolate_wind_power_law(
        v10_nex, alpha_nex, z_ref_m=cfg.reference_height_m, z_target_m=cfg.target_height_m
    ).astype(np.float32)

    if nex_reference_tif is not None and nex_reference_tif.is_file():
        with rasterio.open(nex_reference_tif) as ref_src:
            alpha_nex = crop_era5_to_nex_extent(alpha_nex, ref_src.height, ref_src.width)
            v80_nex = crop_era5_to_nex_extent(v80_nex, ref_src.height, ref_src.width)
            dst_h, dst_w = ref_src.height, ref_src.width
            dst_transform = ref_src.transform

    profile = {
        "driver": "GTiff",
        "height": dst_h,
        "width": dst_w,
        "count": 1,
        "dtype": "float32",
        "crs": NEX_CRS,
        "transform": dst_transform,
        "nodata": np.nan,
    }
    alpha_out = write_single_band_geotiff(
        cfg.raster_dir / "Step_3_3B_ERA5_Alpha_Exact_NEX_Extent_1980_2014_Nevada.tif",
        alpha_nex,
        profile,
        dtype="float32",
        nodata=np.nan,
        band_description="ERA5_alpha_exact_NEX_extent",
    )
    v80_out = write_single_band_geotiff(
        cfg.raster_dir / "Step_3_3B_ERA5_V80_Exact_NEX_Extent_1980_2014_Nevada.tif",
        v80_nex,
        profile,
        dtype="float32",
        nodata=np.nan,
        band_description="ERA5_V80_exact_NEX_extent",
    )
    update_methods_manifest(
        cfg.log_dir,
        "3.3B",
        {
            "Purpose": "Align ERA5 V10/V100 to exact NEX grid and compute spatial alpha and V80",
            "Data_source": "ECMWF/ERA5/HOURLY",
            "Period": "1980-2014",
            "Primary_output": alpha_out.name,
        },
    )
    return alpha_out, v80_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--mode",
        choices=("gee-export", "align-local"),
        default="align-local",
        help="Run GEE climatology export or local NEX-grid alpha derivation.",
    )
    parser.add_argument("--nex-ref-tif", type=Path, default=None, help="Optional NEX reference GeoTIFF for exact extent crop.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.mode == "gee-export":
        export_era5_climatology_gee(cfg)
    else:
        align_era5_and_compute_alpha_local(cfg, nex_reference_tif=args.nex_ref_tif)


if __name__ == "__main__":
    main()

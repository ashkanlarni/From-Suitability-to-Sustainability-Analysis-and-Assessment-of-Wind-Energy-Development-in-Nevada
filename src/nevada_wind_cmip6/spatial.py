"""Spatial grid alignment, CommonMask MME assembly, delta-change projection, and suitability math.

Pure NumPy functions are separated from `rasterio`/`pyproj` wrappers so all mathematical
transformations can be unit-tested offline without GDAL installed.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .constants import NEX_ORIGIN_X, NEX_ORIGIN_Y, NEX_RES_DEG


# ============================================================================
# 1. PURE ARRAY / GEOMETRIC OPERATIONS (GDAL-FREE, UNIT-TESTABLE)
# ============================================================================

def snap_bounds_to_nex_grid(
    left: float,
    bottom: float,
    right: float,
    top: float,
    res_deg: float = NEX_RES_DEG,
    origin_x: float = NEX_ORIGIN_X,
    origin_y: float = NEX_ORIGIN_Y,
) -> tuple[float, float, float, float, int, int]:
    """Snap arbitrary geographic bounds outward to exact NEX-GDDP-CMIP6 cell edges."""
    snapped_left = origin_x + math.floor((left - origin_x) / res_deg) * res_deg
    snapped_right = origin_x + math.ceil((right - origin_x) / res_deg) * res_deg
    snapped_top = origin_y - math.floor((origin_y - top) / res_deg) * res_deg
    snapped_bottom = origin_y - math.ceil((origin_y - bottom) / res_deg) * res_deg

    width = int(round((snapped_right - snapped_left) / res_deg))
    height = int(round((snapped_top - snapped_bottom) / res_deg))
    return snapped_left, snapped_bottom, snapped_right, snapped_top, width, height


def crop_era5_to_nex_extent(
    arr: np.ndarray,
    target_height: int,
    target_width: int,
) -> np.ndarray:
    """Crop aligned ERA5 array to exact NEX export dimensions after verifying zero lost valid pixels."""
    if arr.shape[0] < target_height or arr.shape[1] < target_width:
        raise ValueError(
            f"Source array {arr.shape} is smaller than target ({target_height}, {target_width})."
        )
    extra_east = arr[:target_height, target_width:]
    extra_south = arr[target_height:, :]
    if np.isfinite(extra_east).any() or np.isfinite(extra_south).any():
        raise ValueError(
            "Outer cropped row/column contains finite Nevada pixels; refusing automatic crop."
        )
    return arr[:target_height, :target_width].copy()


def compute_common_mask_mme_ratio(
    model_ratios: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Compute equal-weight MME ratio strictly over the intersection of valid positive model pixels.

    Eliminates the original Step 3.5A Earth Engine export artifact where zero-filled edge pixels
    inflated the mask from 507 to 725 cells and caused an artificial ~32% statewide decrease.
    """
    if not model_ratios:
        raise ValueError("`model_ratios` cannot be empty.")

    names = list(model_ratios.keys())
    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in model_ratios.items()}
    ref_shape = arrays[names[0]].shape
    for k, arr in arrays.items():
        if arr.shape != ref_shape:
            raise ValueError(f"Shape mismatch for {k}: expected {ref_shape}, got {arr.shape}.")

    common_valid = np.ones(ref_shape, dtype=bool)
    for arr in arrays.values():
        common_valid &= np.isfinite(arr) & (arr > 0.0)

    common_count = int(np.sum(common_valid))
    if common_count == 0:
        raise ValueError("Zero common valid positive pixels across models.")

    stack = np.stack([arrays[k] for k in names], axis=0)
    mme = np.full(ref_shape, np.nan, dtype=np.float32)
    mme_f64 = np.mean(stack[:, common_valid], axis=0)
    mme[common_valid] = mme_f64.astype(np.float32)

    valid_vals = mme[common_valid].astype(np.float64)
    mme_mean = float(np.mean(valid_vals))
    expected_mean = float(np.mean([np.mean(arrays[k][common_valid]) for k in names]))
    consistency_diff = abs(mme_mean - expected_mean)
    if consistency_diff > 1e-5:
        raise ValueError(f"MME linearity check failed: diff={consistency_diff}")

    stats = {
        "common_valid_pixels": common_count,
        "MME_ratio_min": float(np.min(valid_vals)),
        "MME_ratio_mean": mme_mean,
        "MME_ratio_max": float(np.max(valid_vals)),
        "MME_ratio_std": float(np.std(valid_vals, ddof=1)) if common_count > 1 else 0.0,
        "MME_mean_change_percent": (mme_mean - 1.0) * 100.0,
        "MME_minimum_change_percent": (float(np.min(valid_vals)) - 1.0) * 100.0,
        "MME_maximum_change_percent": (float(np.max(valid_vals)) - 1.0) * 100.0,
        "mean_consistency_difference": consistency_diff,
    }
    return mme, common_valid, stats


def apply_multiplicative_delta_ratio(
    current_wind: np.ndarray,
    current_valid_mask: np.ndarray,
    aligned_ratio: np.ndarray,
    nodata_value: float = -9999.0,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Multiply baseline 80-m wind raster by bilinearly aligned MME ratio with full-coverage QC."""
    cur = np.asarray(current_wind, dtype=np.float64)
    valid = np.asarray(current_valid_mask, dtype=bool) & np.isfinite(cur)
    ratio = np.asarray(aligned_ratio, dtype=np.float64)

    ratio_valid = np.isfinite(ratio) & (ratio != nodata_value) & (ratio > 0.0)
    missing = int(np.sum(valid & ~ratio_valid))
    if missing != 0:
        raise RuntimeError(
            f"Interpolated MME ratio is missing over {missing} valid baseline wind pixels."
        )

    future = np.full(cur.shape, nodata_value, dtype=np.float32)
    fut_vals = cur[valid] * ratio[valid]
    future[valid] = fut_vals.astype(np.float32)

    cur_vals = cur[valid]
    fut_f64 = future[valid].astype(np.float64)
    diff = fut_f64 - cur_vals

    summary = {
        "valid_pixels": int(np.sum(valid)),
        "current_min_m_s": float(np.min(cur_vals)),
        "current_mean_m_s": float(np.mean(cur_vals)),
        "current_max_m_s": float(np.max(cur_vals)),
        "future_min_m_s": float(np.min(fut_f64)),
        "future_mean_m_s": float(np.mean(fut_f64)),
        "future_max_m_s": float(np.max(fut_f64)),
        "mean_delta_m_s": float(np.mean(diff)),
        "mean_relative_change_percent": float((np.mean(fut_f64) - np.mean(cur_vals)) / np.mean(cur_vals) * 100.0),
    }
    return future, summary


def classify_wind_speed_80m(wind_m_s: np.ndarray) -> np.ndarray:
    """Classify 80-m wind speed into integer suitability sub-classes (0 = restricted < 5.0 m/s)."""
    w = np.asarray(wind_m_s, dtype=np.float64)
    cls = np.zeros(w.shape, dtype=np.uint8)
    valid = np.isfinite(w)
    cls[valid & (w >= 5.0) & (w < 5.5)] = 1
    cls[valid & (w >= 5.5) & (w < 6.0)] = 2
    cls[valid & (w >= 6.0) & (w < 6.5)] = 3
    cls[valid & (w >= 6.5) & (w < 7.0)] = 4
    cls[valid & (w >= 7.0)] = 5
    return cls


def classify_suitability_value(
    suitability_value: np.ndarray,
    inside_nevada_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Classify weighted-sum suitability score (`0`=Restricted, `1..4`=Suitable, `255`=Outside NV)."""
    val = np.asarray(suitability_value, dtype=np.float64)
    out = np.zeros(val.shape, dtype=np.uint8)
    if inside_nevada_mask is not None:
        out[~np.asarray(inside_nevada_mask, dtype=bool)] = 255

    valid = np.isfinite(val)
    if inside_nevada_mask is not None:
        valid &= np.asarray(inside_nevada_mask, dtype=bool)

    out[valid & (val < 300.0)] = 1
    out[valid & (val >= 300.0) & (val < 350.0)] = 2
    out[valid & (val >= 350.0) & (val <= 400.0)] = 3
    out[valid & (val > 400.0)] = 4
    return out


def compute_future_suitability_arrays(
    current_suitability_value: np.ndarray,
    current_wind_class: np.ndarray,
    future_wind_speed: np.ndarray,
    wind_weight: float = 51.0,
    restriction_threshold_m_s: float = 5.0,
    inside_nevada_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Update suitability score & class while holding all non-wind criteria identically constant.

    Formula (Cell 118 / Cell 123):
        `non_wind = current_suitability - current_wind_class * 51`
        `future_suitability = non_wind + classify_wind(future_wind) * 51` (masked where `future_wind < 5.0`)
    """
    suit = np.asarray(current_suitability_value, dtype=np.float64)
    cur_cls = np.asarray(current_wind_class, dtype=np.float64)
    fut_w = np.asarray(future_wind_speed, dtype=np.float64)

    domain = np.isfinite(suit) & np.isfinite(cur_cls)
    non_wind = np.full(suit.shape, np.nan, dtype=np.float64)
    non_wind[domain] = suit[domain] - np.rint(cur_cls[domain]) * float(wind_weight)

    fut_cls = classify_wind_speed_80m(fut_w)
    eligible = domain & np.isfinite(fut_w) & (fut_w >= float(restriction_threshold_m_s))

    future_value = np.full(suit.shape, np.nan, dtype=np.float32)
    future_value[eligible] = (
        non_wind[eligible] + fut_cls[eligible].astype(np.float64) * float(wind_weight)
    ).astype(np.float32)

    future_index = classify_suitability_value(future_value, inside_nevada_mask=inside_nevada_mask)
    return future_value, future_index


def extract_grid_cell_or_3x3(
    array_2d: np.ndarray,
    valid_mask_2d: np.ndarray,
    row: int,
    col: int,
    allow_3x3_fallback: bool = True,
) -> dict[str, float | int | str]:
    """Extract center cell if valid; optionally fall back to 3x3 valid neighbor mean for continuous grids.

    Note: Set `allow_3x3_fallback=False` for categorical rasters (suitability classes are never averaged).
    """
    h, w = array_2d.shape
    in_bounds = (0 <= row < h) and (0 <= col < w)

    r0, r1 = max(0, row - 1), min(h, row + 2)
    c0, c1 = max(0, col - 1), min(w, col + 2)
    win_vals = array_2d[r0:r1, c0:c1]
    win_mask = valid_mask_2d[r0:r1, c0:c1] & np.isfinite(win_vals)
    valid_neighbors = win_vals[win_mask].astype(np.float64)

    n_valid = int(valid_neighbors.size)
    vmin = float(np.min(valid_neighbors)) if n_valid > 0 else np.nan
    vmax = float(np.max(valid_neighbors)) if n_valid > 0 else np.nan

    if in_bounds and valid_mask_2d[row, col] and np.isfinite(array_2d[row, col]):
        return {
            "value": float(array_2d[row, col]),
            "method": "center_cell",
            "valid_cells_3x3": n_valid,
            "min_3x3": vmin,
            "max_3x3": vmax,
        }

    if allow_3x3_fallback and n_valid > 0:
        return {
            "value": float(np.mean(valid_neighbors)),
            "method": "3x3_neighbor_mean",
            "valid_cells_3x3": n_valid,
            "min_3x3": vmin,
            "max_3x3": vmax,
        }

    return {
        "value": np.nan,
        "method": "nodata",
        "valid_cells_3x3": n_valid,
        "min_3x3": vmin,
        "max_3x3": vmax,
    }


# ============================================================================
# 2. RASTERIO I/O WRAPPERS (LAZY IMPORTS)
# ============================================================================

def reproject_ratio_to_baseline_grid(
    ratio_tif: Path,
    baseline_tif: Path,
    output_nodata: float = -9999.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Read baseline GeoTIFF and bilinearly warp a coarse CMIP6 ratio GeoTIFF onto its exact grid."""
    import rasterio
    from rasterio.warp import Resampling, reproject

    with rasterio.open(baseline_tif) as base_src:
        base_ma = base_src.read(1, masked=True)
        base_profile = base_src.profile.copy()
        base_crs = base_src.crs
        base_transform = base_src.transform
        base_vals = np.asarray(base_ma.filled(np.nan), dtype=np.float32)
        base_valid = ~np.ma.getmaskarray(base_ma) & np.isfinite(base_vals)

    with rasterio.open(ratio_tif) as ratio_src:
        ratio_ma = ratio_src.read(1, masked=True)
        src_vals = np.asarray(ratio_ma.filled(np.nan), dtype=np.float32)
        aligned_ratio = np.full(base_vals.shape, output_nodata, dtype=np.float32)
        reproject(
            source=src_vals,
            destination=aligned_ratio,
            src_transform=ratio_src.transform,
            src_crs=ratio_src.crs,
            src_nodata=np.nan,
            dst_transform=base_transform,
            dst_crs=base_crs,
            dst_nodata=output_nodata,
            resampling=Resampling.bilinear,
        )

    return base_vals, base_valid, aligned_ratio, base_profile


def write_single_band_geotiff(
    path: Path,
    array: np.ndarray,
    profile: Mapping[str, object],
    dtype: str = "float32",
    nodata: float | int | None = -9999.0,
    band_description: str | None = None,
) -> Path:
    """Write a compressed single-band GeoTIFF."""
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    out_prof = dict(profile)
    out_prof.update(
        count=1,
        dtype=dtype,
        nodata=nodata,
        compress="deflate",
    )
    with rasterio.open(path, "w", **out_prof) as dst:
        dst.write(array.astype(dtype), 1)
        if band_description:
            dst.set_band_description(1, band_description)
    return path


def sample_locations_from_geotiff(
    raster_path: Path,
    locations_df: pd.DataFrame,
    allow_3x3_fallback: bool = True,
) -> pd.DataFrame:
    """Extract values at `(Longitude, Latitude)` coordinates from any projected/geographic GeoTIFF."""
    import rasterio
    from pyproj import Transformer

    records: list[dict[str, object]] = []
    with rasterio.open(raster_path) as src:
        ma = src.read(1, masked=True)
        arr = np.asarray(ma.filled(np.nan), dtype=np.float64)
        valid = ~np.ma.getmaskarray(ma) & np.isfinite(arr)
        transformer = (
            None
            if (src.crs and src.crs.to_epsg() == 4326)
            else Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        )

        for _, pt in locations_df.iterrows():
            lon = float(pt["Longitude"])
            lat = float(pt["Latitude"])
            x, y = (lon, lat) if transformer is None else transformer.transform(lon, lat)
            r, c = src.index(x, y)
            res = extract_grid_cell_or_3x3(arr, valid, int(r), int(c), allow_3x3_fallback=allow_3x3_fallback)
            records.append(
                {
                    "Location_ID": int(pt["Location_ID"]),
                    "Longitude": lon,
                    "Latitude": lat,
                    **res,
                }
            )
    return pd.DataFrame(records)

"""Power-law vertical wind-shear extrapolation and geodesic helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_wind_shear_alpha(
    v_low: np.ndarray | float,
    v_high: np.ndarray | float,
    z_low_m: float = 10.0,
    z_high_m: float = 100.0,
) -> np.ndarray:
    """Compute Hellmann power-law exponent `alpha = ln(v_high / v_low) / ln(z_high / z_low)`.

    Pixels with non-finite or non-positive wind speeds return `np.nan`.
    """
    v1 = np.asarray(v_low, dtype=np.float64)
    v2 = np.asarray(v_high, dtype=np.float64)
    if z_low_m <= 0 or z_high_m <= 0 or z_low_m == z_high_m:
        raise ValueError("Reference heights must be positive and distinct.")

    alpha = np.full(np.broadcast(v1, v2).shape, np.nan, dtype=np.float64)
    v1_b, v2_b = np.broadcast_arrays(v1, v2)
    valid = np.isfinite(v1_b) & np.isfinite(v2_b) & (v1_b > 0.0) & (v2_b > 0.0)
    alpha[valid] = np.log(v2_b[valid] / v1_b[valid]) / np.log(z_high_m / z_low_m)
    return alpha


def extrapolate_wind_power_law(
    v_ref: np.ndarray | pd.Series | float,
    alpha: np.ndarray | pd.Series | float,
    z_ref_m: float = 10.0,
    z_target_m: float = 80.0,
) -> np.ndarray:
    """Extrapolate wind speed from `z_ref_m` to `z_target_m` via `V_target = V_ref * (z_target / z_ref)^alpha`."""
    if z_ref_m <= 0 or z_target_m <= 0:
        raise ValueError("Heights must be strictly positive.")
    ratio = float(z_target_m) / float(z_ref_m)
    return np.asarray(v_ref, dtype=np.float64) * np.power(ratio, np.asarray(alpha, dtype=np.float64))


def haversine_km(
    lat1_deg: np.ndarray | float,
    lon1_deg: np.ndarray | float,
    lat2_deg: np.ndarray | float,
    lon2_deg: np.ndarray | float,
) -> np.ndarray | float:
    """Great-circle distance in kilometers on a mean-radius sphere (R = 6371.0 km)."""
    earth_radius_km = 6371.0
    lat1 = np.radians(lat1_deg)
    lon1 = np.radians(lon1_deg)
    lat2 = np.radians(lat2_deg)
    lon2 = np.radians(lon2_deg)

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    dist = earth_radius_km * c
    return float(dist) if np.ndim(dist) == 0 else dist


def verify_relative_bias_invariance(
    df_80m: pd.DataFrame,
    models: list[str],
    tol_percent: float = 1e-6,
) -> pd.DataFrame:
    """Verify that constant station-level power-law scaling preserves station relative bias."""
    records: list[dict[str, object]] = []
    for (station_id, station_name), grp in df_80m.groupby(["station_id", "station_name"], sort=True):
        obs10 = float(grp["HadISD_10m_m_s"].mean())
        obs80 = float(grp["HadISD_80m_m_s"].mean())
        for model in models:
            mod10 = float(grp[f"NEX_10m_m_s_{model}"].mean())
            mod80 = float(grp[f"NEX_80m_m_s_{model}"].mean())
            rel10 = (mod10 - obs10) / obs10 * 100.0
            rel80 = (mod80 - obs80) / obs80 * 100.0
            diff = abs(rel80 - rel10)
            if diff > tol_percent:
                raise ValueError(
                    f"Relative-bias invariance violated for {station_name} / {model}: diff={diff:.3e}%"
                )
            records.append(
                {
                    "station_id": station_id,
                    "station_name": station_name,
                    "model": model,
                    "relative_bias_10m_percent": rel10,
                    "relative_bias_80m_percent": rel80,
                    "absolute_difference_percent": diff,
                }
            )
    return pd.DataFrame(records)

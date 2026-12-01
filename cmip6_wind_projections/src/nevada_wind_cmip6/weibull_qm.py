"""Monthly 2-parameter Weibull Quantile Mapping (method of moments, Ogunrinde et al.)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.special import gamma


def fit_weibull_mom(values: np.ndarray | pd.Series) -> dict[str, float | int]:
    """Fit 2-parameter Weibull `(k, c)` via method of moments (`ddof=1`).

    Formulas:
        `k = (mean / std)^1.086`
        `c = mean / Gamma(1 + 1 / k)`
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr >= 0.0)]
    n = int(arr.size)
    if n < 2:
        raise ValueError(f"At least 2 valid observations required to fit Weibull; got {n}.")

    mu = float(np.mean(arr))
    sigma = float(np.std(arr, ddof=1))
    if mu <= 0.0 or sigma <= 0.0:
        raise ValueError(f"Weibull MoM requires mean > 0 and std > 0 (got mean={mu}, std={sigma}).")

    k = float((mu / sigma) ** 1.086)
    c = float(mu / gamma(1.0 + 1.0 / k))
    return {
        "n": n,
        "mean_m_s": mu,
        "std_m_s": sigma,
        "weibull_k": k,
        "weibull_c_m_s": c,
    }


def transform_weibull_qm(
    raw_wind: np.ndarray,
    model_k: np.ndarray | float,
    model_c: np.ndarray | float,
    obs_k: np.ndarray | float,
    obs_c: np.ndarray | float,
    mode: Literal["cdf_clip", "exact"] = "cdf_clip",
    cdf_eps: float = 1.0e-10,
    clip_lower_bound: bool = True,
) -> np.ndarray:
    """Map modeled wind speeds from `Weibull(model_k, model_c)` to `Weibull(obs_k, obs_c)`.

    Modes:
      - `"cdf_clip"`: Evaluates `F = 1 - exp(-(w/c_m)^k_m)`, clips `F` into `[lower, 1 - cdf_eps]`,
        and inverts `c_obs * (-ln(1 - F))^(1/k_obs)`. Matches original Colab scripts bit-for-bit
        (`cdf_eps=1e-12` with `clip_lower_bound=False` matches Steps 3.4I-B / 3.4I-D-B;
         `cdf_eps=1e-10` with `clip_lower_bound=True` matches the final 8-station rerun).
      - `"exact"`: Uses the exact closed-form identity `c_obs * (w / c_m)**(k_m / k_obs)`,
        eliminating IEEE-754 float64 `1 - exp(-u)` catastrophic cancellation in extreme upper tails.
    """
    w = np.maximum(np.asarray(raw_wind, dtype=np.float64), 0.0)
    mk = np.asarray(model_k, dtype=np.float64)
    mc = np.asarray(model_c, dtype=np.float64)
    ok = np.asarray(obs_k, dtype=np.float64)
    oc = np.asarray(obs_c, dtype=np.float64)

    if mode == "exact":
        return oc * np.power(w / mc, mk / ok)

    if mode == "cdf_clip":
        cdf = 1.0 - np.exp(-np.power(w / mc, mk))
        low = cdf_eps if clip_lower_bound else 0.0
        cdf_clipped = np.clip(cdf, low, 1.0 - cdf_eps)
        return oc * np.power(-np.log(1.0 - cdf_clipped), 1.0 / ok)

    raise ValueError(f"Unsupported Weibull mapping mode: {mode!r}")


def fit_station_month_weibull_table(
    calibration_wide_df: pd.DataFrame,
    obs_col: str,
    model_cols: dict[str, str],
) -> pd.DataFrame:
    """Fit observed and modeled Weibull parameters for every `(station, month, model)` group."""
    obs_fits: dict[tuple[str, int], dict[str, object]] = {}
    for (station_id, station_name, month), grp in calibration_wide_df.groupby(
        ["station_id", "station_name", "month"], sort=True
    ):
        fit = fit_weibull_mom(grp[obs_col].to_numpy(dtype=np.float64))
        obs_fits[(str(station_id), int(month))] = {
            "station_name": str(station_name),
            **fit,
        }

    rows: list[dict[str, object]] = []
    for model_name, col_name in model_cols.items():
        for (station_id, station_name, month), grp in calibration_wide_df.groupby(
            ["station_id", "station_name", "month"], sort=True
        ):
            sid = str(station_id)
            m_int = int(month)
            o_fit = obs_fits[(sid, m_int)]
            m_fit = fit_weibull_mom(grp[col_name].to_numpy(dtype=np.float64))
            rows.append(
                {
                    "model": model_name,
                    "station_id": sid,
                    "station_name": str(station_name),
                    "month": m_int,
                    "n_days": int(m_fit["n"]),
                    "observed_mean_m_s": float(o_fit["mean_m_s"]),
                    "observed_std_m_s": float(o_fit["std_m_s"]),
                    "obs_k": float(o_fit["weibull_k"]),
                    "obs_c_m_s": float(o_fit["weibull_c_m_s"]),
                    "model_mean_m_s": float(m_fit["mean_m_s"]),
                    "model_std_m_s": float(m_fit["std_m_s"]),
                    "model_k": float(m_fit["weibull_k"]),
                    "model_c_m_s": float(m_fit["weibull_c_m_s"]),
                }
            )

    param_df = pd.DataFrame(rows)
    if param_df[["obs_k", "obs_c_m_s", "model_k", "model_c_m_s"]].isna().any().any():
        raise ValueError("NaN encountered in fitted Weibull parameter table.")
    return param_df


def apply_station_month_weibull_qm(
    target_wide_df: pd.DataFrame,
    param_df: pd.DataFrame,
    obs_col: str,
    model_cols: dict[str, str],
    mode: Literal["cdf_clip", "exact"] = "cdf_clip",
    cdf_eps: float = 1.0e-10,
    clip_lower_bound: bool = True,
    corrected_col_name: str = "bias_corrected_80m_m_s",
) -> pd.DataFrame:
    """Transform wide daily station-model table into long bias-corrected daily records."""
    long_parts: list[pd.DataFrame] = []
    base_cols = [c for c in ("station_id", "station_name", "date", "year", "month", obs_col) if c in target_wide_df.columns]

    for model_name, col_name in model_cols.items():
        part = target_wide_df[base_cols].copy()
        part["model"] = model_name
        part["raw_model_80m_m_s"] = target_wide_df[col_name].to_numpy(dtype=np.float64)
        long_parts.append(part)

    long_df = pd.concat(long_parts, ignore_index=True)
    merged = long_df.merge(
        param_df[["model", "station_id", "month", "obs_k", "obs_c_m_s", "model_k", "model_c_m_s"]],
        on=["model", "station_id", "month"],
        how="left",
        validate="many_to_one",
    )
    if merged[["obs_k", "obs_c_m_s", "model_k", "model_c_m_s"]].isna().any().any():
        raise ValueError("Missing station x month Weibull parameters during QM application.")

    merged[corrected_col_name] = transform_weibull_qm(
        raw_wind=merged["raw_model_80m_m_s"].to_numpy(dtype=np.float64),
        model_k=merged["model_k"].to_numpy(dtype=np.float64),
        model_c=merged["model_c_m_s"].to_numpy(dtype=np.float64),
        obs_k=merged["obs_k"].to_numpy(dtype=np.float64),
        obs_c=merged["obs_c_m_s"].to_numpy(dtype=np.float64),
        mode=mode,
        cdf_eps=cdf_eps,
        clip_lower_bound=clip_lower_bound,
    )
    return merged

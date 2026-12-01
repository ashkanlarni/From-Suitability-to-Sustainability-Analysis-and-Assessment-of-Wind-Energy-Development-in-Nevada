"""Validation, climatological, distributional quantile, and Taylor diagram metrics."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .constants import EVAL_QUANTILES


def _paired_clean(obs: Sequence[float] | np.ndarray, sim: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    o = np.asarray(obs, dtype=np.float64)
    s = np.asarray(sim, dtype=np.float64)
    valid = np.isfinite(o) & np.isfinite(s)
    return o[valid], s[valid]


def compute_raw_daily_metrics(obs: np.ndarray, sim: np.ndarray) -> dict[str, float | int]:
    """Full daily/pooled validation metrics matching Step 3.4G output schema."""
    o, s = _paired_clean(obs, sim)
    n = int(o.size)
    if n == 0:
        raise ValueError("No valid paired observations available for metric computation.")

    obs_mean = float(np.mean(o))
    sim_mean = float(np.mean(s))
    obs_std = float(np.std(o, ddof=1)) if n > 1 else np.nan
    sim_std = float(np.std(s, ddof=1)) if n > 1 else np.nan

    diff = s - o
    mbe = float(np.mean(diff))
    rel_bias = (mbe / obs_mean * 100.0) if obs_mean != 0 else np.nan
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    rrmse = (rmse / obs_mean * 100.0) if obs_mean != 0 else np.nan

    if n > 1 and obs_std > 0 and sim_std > 0:
        pearson_r = float(np.corrcoef(o, s)[0, 1])
    else:
        pearson_r = np.nan

    sd_ratio = (sim_std / obs_std) if (obs_std and obs_std > 0) else np.nan
    crmse = float(np.sqrt(np.mean(((s - sim_mean) - (o - obs_mean)) ** 2)))

    denom_nse = float(np.sum((o - obs_mean) ** 2))
    nse = float(1.0 - np.sum(diff**2) / denom_nse) if denom_nse > 0 else np.nan

    return {
        "n_pairs": n,
        "observed_mean_m_s": obs_mean,
        "model_mean_m_s": sim_mean,
        "observed_std_m_s": obs_std,
        "model_std_m_s": sim_std,
        "mean_bias_error_m_s": mbe,
        "relative_bias_percent": rel_bias,
        "absolute_relative_bias_percent": abs(rel_bias) if np.isfinite(rel_bias) else np.nan,
        "mean_absolute_error_m_s": mae,
        "rmse_m_s": rmse,
        "relative_rmse_percent": rrmse,
        "pearson_r": pearson_r,
        "standard_deviation_ratio": sd_ratio,
        "centered_rmse_m_s": crmse,
        "nash_sutcliffe_efficiency": nse,
    }


def compute_raw_climatology_metrics(obs: np.ndarray, sim: np.ndarray) -> dict[str, float | int]:
    """12-month climatological validation metrics matching Step 3.4H output schema."""
    o, s = _paired_clean(obs, sim)
    n = int(o.size)
    if n < 2:
        raise ValueError("At least 2 monthly pairs are required for climatology metrics.")

    obs_mean = float(np.mean(o))
    sim_mean = float(np.mean(s))
    obs_std = float(np.std(o, ddof=1))
    sim_std = float(np.std(s, ddof=1))

    diff = s - o
    mbe = float(np.mean(diff))
    rel_bias = (mbe / obs_mean * 100.0) if obs_mean != 0 else np.nan
    rmse = float(np.sqrt(np.mean(diff**2)))
    rrmse = (rmse / obs_mean * 100.0) if obs_mean != 0 else np.nan
    pearson_r = float(np.corrcoef(o, s)[0, 1]) if (obs_std > 0 and sim_std > 0) else np.nan
    sd_ratio = (sim_std / obs_std) if obs_std > 0 else np.nan
    crmse = float(np.sqrt(np.mean(((s - sim_mean) - (o - obs_mean)) ** 2)))

    return {
        "n_climatological_months": n,
        "observed_annual_mean_from_months_m_s": obs_mean,
        "model_annual_mean_from_months_m_s": sim_mean,
        "mean_bias_m_s": mbe,
        "relative_bias_percent": rel_bias,
        "absolute_relative_bias_percent": abs(rel_bias) if np.isfinite(rel_bias) else np.nan,
        "rmse_m_s": rmse,
        "relative_rmse_percent": rrmse,
        "pearson_r_monthly_climatology": pearson_r,
        "observed_monthly_cycle_std_m_s": obs_std,
        "model_monthly_cycle_std_m_s": sim_std,
        "standard_deviation_ratio": sd_ratio,
        "sd_ratio_distance_from_1": abs(sd_ratio - 1.0) if np.isfinite(sd_ratio) else np.nan,
        "centered_rmse_m_s": crmse,
    }


def compute_qm_evaluation_metrics(
    obs: np.ndarray,
    sim: np.ndarray,
    monthly_std_names: bool = False,
) -> dict[str, float | int]:
    """Post-QM daily or monthly climatology metrics (Pearson r omitted per study design).

    Matches exact column schemas of Steps 3.4I-B, 3.4I-C, and 3.4I-D-B.
    """
    o, s = _paired_clean(obs, sim)
    n = int(o.size)
    if n < 2:
        raise ValueError("At least 2 paired values are required.")

    obs_mean = float(np.mean(o))
    sim_mean = float(np.mean(s))
    obs_std = float(np.std(o, ddof=1))
    sim_std = float(np.std(s, ddof=1))

    diff = s - o
    mbe = float(np.mean(diff))
    rel_bias = (mbe / obs_mean * 100.0) if obs_mean != 0 else np.nan
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    rrmse = (rmse / obs_mean * 100.0) if obs_mean != 0 else np.nan
    sd_ratio = (sim_std / obs_std) if obs_std > 0 else np.nan
    crmse = float(np.sqrt(np.mean(((s - sim_mean) - (o - obs_mean)) ** 2)))

    result: dict[str, float | int] = {}
    if not monthly_std_names:
        result["n_pairs"] = n
    result.update(
        {
            "observed_mean_m_s": obs_mean,
            "modeled_mean_m_s": sim_mean,
            "mean_bias_error_m_s": mbe,
            "relative_bias_percent": rel_bias,
            "absolute_relative_bias_percent": abs(rel_bias) if np.isfinite(rel_bias) else np.nan,
            "mae_m_s": mae,
            "rmse_m_s": rmse,
            "relative_rmse_percent": rrmse,
        }
    )
    if monthly_std_names:
        result["observed_monthly_std_m_s"] = obs_std
        result["modeled_monthly_std_m_s"] = sim_std
    else:
        result["observed_std_m_s"] = obs_std
        result["modeled_std_m_s"] = sim_std

    result["standard_deviation_ratio"] = sd_ratio
    result["sd_ratio_distance_from_1"] = abs(sd_ratio - 1.0) if np.isfinite(sd_ratio) else np.nan
    result["centered_rmse_m_s"] = crmse
    return result


def compute_before_after_record(
    obs: np.ndarray,
    raw: np.ndarray,
    corrected: np.ndarray,
    monthly_std_names: bool = False,
) -> dict[str, float | int]:
    """Combine raw and bias-corrected metrics with percentage improvement fields."""
    m_raw = compute_qm_evaluation_metrics(obs, raw, monthly_std_names=monthly_std_names)
    m_cor = compute_qm_evaluation_metrics(obs, corrected, monthly_std_names=monthly_std_names)

    out: dict[str, float | int] = {"observed_mean_m_s": m_raw["observed_mean_m_s"]}
    if not monthly_std_names:
        out["n_pairs"] = m_raw["n_pairs"]

    for key, val in m_raw.items():
        if key not in ("n_pairs", "observed_mean_m_s"):
            out[f"raw_{key}"] = val
    for key, val in m_cor.items():
        if key not in ("n_pairs", "observed_mean_m_s"):
            out[f"corrected_{key}"] = val

    raw_abs_mbe = abs(float(m_raw["mean_bias_error_m_s"]))
    cor_abs_mbe = abs(float(m_cor["mean_bias_error_m_s"]))
    out["absolute_MBE_reduction_percent"] = (
        (raw_abs_mbe - cor_abs_mbe) / raw_abs_mbe * 100.0 if raw_abs_mbe > 0 else 0.0
    )

    raw_rmse = float(m_raw["rmse_m_s"])
    cor_rmse = float(m_cor["rmse_m_s"])
    out["RMSE_improvement_percent"] = (
        (raw_rmse - cor_rmse) / raw_rmse * 100.0 if raw_rmse > 0 else 0.0
    )
    return out


def compute_quantile_evaluation(
    df: pd.DataFrame,
    obs_col: str,
    raw_col: str,
    corrected_col: str,
    quantiles: Sequence[float] = EVAL_QUANTILES,
    validation_prefix: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute empirical quantile errors, station quantile summaries, and equal-station model summaries."""
    q_arr = np.asarray(quantiles, dtype=np.float64)
    obs_q_name = "observed_validation_quantile_m_s" if validation_prefix else "observed_quantile_m_s"
    raw_q_name = "raw_validation_quantile_m_s" if validation_prefix else "raw_quantile_m_s"
    cor_q_name = "corrected_validation_quantile_m_s" if validation_prefix else "corrected_quantile_m_s"

    q_rows: list[dict[str, object]] = []
    for (model, station_id, station_name), grp in df.groupby(
        ["model", "station_id", "station_name"], sort=True
    ):
        oq = np.quantile(grp[obs_col].to_numpy(dtype=np.float64), q_arr)
        rq = np.quantile(grp[raw_col].to_numpy(dtype=np.float64), q_arr)
        cq = np.quantile(grp[corrected_col].to_numpy(dtype=np.float64), q_arr)
        for q, o_val, r_val, c_val in zip(q_arr, oq, rq, cq):
            r_err = float(r_val - o_val)
            c_err = float(c_val - o_val)
            q_rows.append(
                {
                    "model": model,
                    "station_id": station_id,
                    "station_name": station_name,
                    "quantile": float(q),
                    obs_q_name: float(o_val),
                    raw_q_name: float(r_val),
                    cor_q_name: float(c_val),
                    "raw_quantile_error_m_s": r_err,
                    "corrected_quantile_error_m_s": c_err,
                    "raw_absolute_quantile_error_m_s": abs(r_err),
                    "corrected_absolute_quantile_error_m_s": abs(c_err),
                }
            )

    quantile_table = pd.DataFrame(q_rows)

    station_rows: list[dict[str, object]] = []
    for (model, station_id, station_name), grp in quantile_table.groupby(
        ["model", "station_id", "station_name"], sort=True
    ):
        r_err = grp["raw_quantile_error_m_s"].to_numpy(dtype=np.float64)
        c_err = grp["corrected_quantile_error_m_s"].to_numpy(dtype=np.float64)
        r_rmse = float(np.sqrt(np.mean(r_err**2)))
        c_rmse = float(np.sqrt(np.mean(c_err**2)))
        station_rows.append(
            {
                "model": model,
                "station_id": station_id,
                "station_name": station_name,
                "raw_quantile_RMSE_m_s": r_rmse,
                "corrected_quantile_RMSE_m_s": c_rmse,
                "quantile_RMSE_improvement_percent": (
                    (r_rmse - c_rmse) / r_rmse * 100.0 if r_rmse > 0 else 0.0
                ),
                "raw_quantile_MAE_m_s": float(np.mean(np.abs(r_err))),
                "corrected_quantile_MAE_m_s": float(np.mean(np.abs(c_err))),
            }
        )
    station_summary = pd.DataFrame(station_rows)

    model_summary = station_summary.groupby("model", as_index=False).agg(
        station_count=("station_id", "nunique"),
        raw_mean_quantile_RMSE_m_s=("raw_quantile_RMSE_m_s", "mean"),
        corrected_mean_quantile_RMSE_m_s=("corrected_quantile_RMSE_m_s", "mean"),
        mean_quantile_RMSE_improvement_percent=("quantile_RMSE_improvement_percent", "mean"),
        raw_mean_quantile_MAE_m_s=("raw_quantile_MAE_m_s", "mean"),
        corrected_mean_quantile_MAE_m_s=("corrected_quantile_MAE_m_s", "mean"),
    )
    return quantile_table, station_summary, model_summary


def compute_taylor_station_statistics(
    monthly_df: pd.DataFrame,
    obs_col: str = "observed_validation_mean_m_s",
    sim_col: str = "corrected_validation_mean_m_s",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact Taylor diagram statistics per station x model (`ddof=0` for cosine-law exactness).

    Uses population standard deviation (`ddof=0`) consistently with centered RMSE (`1/N`) so that
    `Normalized_CRMSE**2 == Normalized_SD_ratio**2 + 1 - 2 * Normalized_SD_ratio * Correlation`
    holds to machine precision (fixing the mixed `ddof=1` vs `1/N` pitfall).
    """
    rows: list[dict[str, object]] = []
    for (station_id, station_name, model), grp in monthly_df.groupby(
        ["station_id", "station_name", "model"], sort=True
    ):
        g = grp.sort_values("month").dropna(subset=[obs_col, sim_col])
        obs = g[obs_col].to_numpy(dtype=np.float64)
        sim = g[sim_col].to_numpy(dtype=np.float64)
        if len(obs) != 12:
            raise ValueError(
                f"Taylor statistics require all 12 calendar months; found {len(obs)} "
                f"for {station_name} / {model}."
            )

        obs_mean = float(np.mean(obs))
        sim_mean = float(np.mean(sim))
        obs_sd = float(np.std(obs, ddof=0))
        sim_sd = float(np.std(sim, ddof=0))
        if obs_sd <= 0:
            raise ValueError(f"Zero observed monthly standard deviation at {station_name}.")

        corr = float(np.corrcoef(obs, sim)[0, 1])
        norm_sd = sim_sd / obs_sd
        crmse = float(np.sqrt(np.mean(((sim - sim_mean) - (obs - obs_mean)) ** 2)))
        norm_crmse = crmse / obs_sd
        rmse = float(np.sqrt(np.mean((sim - obs) ** 2)))
        bias = float(np.mean(sim - obs))
        bias_pct = 100.0 * bias / obs_mean

        c_ok = corr >= 0.95
        sd_ok = 0.5 <= norm_sd <= 1.2
        e_ok = norm_crmse <= 0.5

        rows.append(
            {
                "station_id": station_id,
                "station_name": station_name,
                "model": model,
                "Number_of_monthly_pairs": 12,
                "Observed_mean_m_s": obs_mean,
                "Corrected_mean_m_s": sim_mean,
                "Observed_SD_m_s": obs_sd,
                "Corrected_SD_m_s": sim_sd,
                "Correlation": corr,
                "Normalized_SD_ratio": norm_sd,
                "CRMSE_m_s": crmse,
                "Normalized_CRMSE": norm_crmse,
                "RMSE_m_s": rmse,
                "Mean_bias_m_s": bias,
                "Mean_bias_percent": bias_pct,
                "Correlation_criterion": bool(c_ok),
                "SD_ratio_criterion": bool(sd_ok),
                "CRMSE_criterion": bool(e_ok),
                "Meets_all_three_criteria": bool(c_ok and sd_ok and e_ok),
            }
        )

    results = pd.DataFrame(rows).sort_values(["station_name", "model"]).reset_index(drop=True)

    summary = results.groupby("model", as_index=False).agg(
        Number_of_stations=("station_name", "nunique"),
        Mean_correlation=("Correlation", "mean"),
        Minimum_correlation=("Correlation", "min"),
        Maximum_correlation=("Correlation", "max"),
        Mean_normalized_SD=("Normalized_SD_ratio", "mean"),
        Minimum_normalized_SD=("Normalized_SD_ratio", "min"),
        Maximum_normalized_SD=("Normalized_SD_ratio", "max"),
        Mean_normalized_CRMSE=("Normalized_CRMSE", "mean"),
        Mean_RMSE_m_s=("RMSE_m_s", "mean"),
        Mean_bias_percent=("Mean_bias_percent", "mean"),
        Stations_meeting_all_criteria=("Meets_all_three_criteria", "sum"),
    )
    return results, summary

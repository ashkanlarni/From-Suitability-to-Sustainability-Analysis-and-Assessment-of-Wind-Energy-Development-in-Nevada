"""Stage 06 (Steps 3.4I-B + 3.4I-C): Full-period (1980-2014) 80-m Weibull QM & distributional validation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nevada_wind_cmip6.config import PipelineConfig, load_config
from nevada_wind_cmip6.constants import ALL_DATASETS, BATTLE_MOUNTAIN_ID
from nevada_wind_cmip6.manifest import update_methods_manifest, write_step_log
from nevada_wind_cmip6.plotting import (
    plot_before_after_station_bars,
    plot_monthly_climatology_comparison,
)
from nevada_wind_cmip6.stats import compute_before_after_record, compute_quantile_evaluation
from nevada_wind_cmip6.weibull_qm import apply_station_month_weibull_qm, fit_station_month_weibull_table


def run_historical_weibull_qm(cfg: PipelineConfig) -> dict[str, Path]:
    """Fit and evaluate station x month Weibull QM over the 1980-2014 historical control period."""
    cfg.ensure_dirs()
    in_path = cfg.resolve_input_file("Step_3_4I_A_HadISD_NEX_Three_Models_MME_80m_Daily_1980_2014.csv")
    df = pd.read_csv(in_path)
    df["station_id"] = df["station_id"].astype(str).str.strip()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["month"] = pd.to_datetime(df["date"]).dt.month
    df["year"] = pd.to_datetime(df["date"]).dt.year

    obs_col = "HadISD_80m_m_s"
    model_cols = {m: f"NEX_80m_m_s_{m}" for m in ALL_DATASETS}

    # Step 3.4I-B: Fit Weibull parameters & transform daily values (matching 1e-12 upper-clip parity)
    param_df = fit_station_month_weibull_table(df, obs_col=obs_col, model_cols=model_cols)
    corrected_long = apply_station_month_weibull_qm(
        df,
        param_df,
        obs_col=obs_col,
        model_cols=model_cols,
        mode=cfg.weibull_mapping_mode,  # type: ignore[arg-type]
        cdf_eps=1.0e-12 if cfg.weibull_mapping_mode == "cdf_clip" else cfg.weibull_cdf_eps,
        clip_lower_bound=False,
        corrected_col_name="bias_corrected_80m_m_s",
    )

    corrected_wide = df[["station_id", "station_name", "date", "year", "month", obs_col, *model_cols.values()]].copy()
    piv = corrected_long.pivot(
        index=["station_id", "date"], columns="model", values="bias_corrected_80m_m_s"
    ).reset_index()
    piv.columns.name = None
    piv = piv.rename(columns={m: f"BC_Weibull_80m_m_s_{m}" for m in ALL_DATASETS})
    corrected_wide = corrected_wide.merge(piv, on=["station_id", "date"], how="left", validate="one_to_one")

    daily_station_rows = []
    for (model, sid, sname), grp in corrected_long.groupby(["model", "station_id", "station_name"], sort=True):
        rec = compute_before_after_record(
            grp[obs_col].to_numpy(),
            grp["raw_model_80m_m_s"].to_numpy(),
            grp["bias_corrected_80m_m_s"].to_numpy(),
            monthly_std_names=False,
        )
        daily_station_rows.append({"model": model, "station_id": sid, "station_name": sname, **rec})
    daily_station_metrics = pd.DataFrame(daily_station_rows)
    daily_model_summary = daily_station_metrics.groupby("model", as_index=False).mean(numeric_only=True)

    pooled_rows = []
    for model, grp in corrected_long.groupby("model", sort=True):
        rec = compute_before_after_record(
            grp[obs_col].to_numpy(),
            grp["raw_model_80m_m_s"].to_numpy(),
            grp["bias_corrected_80m_m_s"].to_numpy(),
            monthly_std_names=False,
        )
        pooled_rows.append({"model": model, **rec})
    pooled_summary = pd.DataFrame(pooled_rows)

    monthly_bias = (
        corrected_long.groupby(["model", "month"], as_index=False)
        .agg(
            observed_mean_m_s=(obs_col, "mean"),
            raw_mean_m_s=("raw_model_80m_m_s", "mean"),
            corrected_mean_m_s=("bias_corrected_80m_m_s", "mean"),
        )
    )
    monthly_bias["raw_bias_m_s"] = monthly_bias["raw_mean_m_s"] - monthly_bias["observed_mean_m_s"]
    monthly_bias["corrected_bias_m_s"] = monthly_bias["corrected_mean_m_s"] - monthly_bias["observed_mean_m_s"]

    sens_all = daily_station_metrics.groupby("model", as_index=False).mean(numeric_only=True)
    sens_all["subset"] = "All_10_stations"
    sens_no_bm = (
        daily_station_metrics[daily_station_metrics["station_id"] != BATTLE_MOUNTAIN_ID]
        .groupby("model", as_index=False)
        .mean(numeric_only=True)
    )
    sens_no_bm["subset"] = "Exclude_Battle_Mountain_9_stations"
    bm_sensitivity = pd.concat([sens_all, sens_no_bm], ignore_index=True)

    # Step 3.4I-C: 12-Month Climatology & Distributional Quantile Validation
    monthly_clim = (
        corrected_long.groupby(["model", "station_id", "station_name", "month"], as_index=False)
        .agg(
            n_days=(obs_col, "count"),
            observed_monthly_mean_m_s=(obs_col, "mean"),
            raw_monthly_mean_m_s=("raw_model_80m_m_s", "mean"),
            corrected_monthly_mean_m_s=("bias_corrected_80m_m_s", "mean"),
        )
    )

    clim_station_rows = []
    for (model, sid, sname), grp in monthly_clim.groupby(["model", "station_id", "station_name"], sort=True):
        g = grp.sort_values("month")
        rec = compute_before_after_record(
            g["observed_monthly_mean_m_s"].to_numpy(),
            g["raw_monthly_mean_m_s"].to_numpy(),
            g["corrected_monthly_mean_m_s"].to_numpy(),
            monthly_std_names=True,
        )
        clim_station_rows.append({"model": model, "station_id": sid, "station_name": sname, **rec})
    clim_station_metrics = pd.DataFrame(clim_station_rows)
    clim_model_summary = clim_station_metrics.groupby("model", as_index=False).mean(numeric_only=True)

    statewide_monthly = (
        monthly_clim.groupby(["model", "month"], as_index=False)
        .agg(
            observed_monthly_mean_m_s=("observed_monthly_mean_m_s", "mean"),
            raw_monthly_mean_m_s=("raw_monthly_mean_m_s", "mean"),
            corrected_monthly_mean_m_s=("corrected_monthly_mean_m_s", "mean"),
        )
    )
    statewide_rows = []
    for model, grp in statewide_monthly.groupby("model", sort=True):
        g = grp.sort_values("month")
        rec = compute_before_after_record(
            g["observed_monthly_mean_m_s"].to_numpy(),
            g["raw_monthly_mean_m_s"].to_numpy(),
            g["corrected_monthly_mean_m_s"].to_numpy(),
            monthly_std_names=True,
        )
        statewide_rows.append({"model": model, **rec})
    statewide_metrics = pd.DataFrame(statewide_rows)

    quantile_table, quantile_station, quantile_summary = compute_quantile_evaluation(
        corrected_long,
        obs_col=obs_col,
        raw_col="raw_model_80m_m_s",
        corrected_col="bias_corrected_80m_m_s",
        validation_prefix=False,
    )

    # Save all CSVs & Figures matching exact original filenames
    paths = {
        "parameters": cfg.table_dir / "Step_3_4I_B_Monthly_Weibull_Parameters_10_Stations_4_Models.csv",
        "daily_long": cfg.table_dir / "Step_3_4I_B_Weibull_QM_Daily_Long_80m_1980_2014.csv",
        "daily_wide": cfg.table_dir / "Step_3_4I_B_Weibull_QM_Daily_Wide_80m_1980_2014.csv",
        "daily_by_station": cfg.table_dir / "Step_3_4I_B_Weibull_QM_Before_After_By_Station.csv",
        "daily_summary": cfg.table_dir / "Step_3_4I_B_Weibull_QM_Equal_Station_Model_Summary.csv",
        "pooled_summary": cfg.table_dir / "Step_3_4I_B_Weibull_QM_Pooled_Daily_Summary.csv",
        "monthly_bias": cfg.table_dir / "Step_3_4I_B_Weibull_QM_Monthly_Bias_Before_After.csv",
        "bm_sensitivity": cfg.table_dir / "Step_3_4I_B_Battle_Mountain_Sensitivity.csv",
        "clim_monthly": cfg.table_dir / "Step_3_4I_C_Monthly_Climatology_By_Station_Model.csv",
        "clim_by_station": cfg.table_dir / "Step_3_4I_C_Climatological_Before_After_By_Station.csv",
        "clim_summary": cfg.table_dir / "Step_3_4I_C_Equal_Station_Climatological_Summary.csv",
        "statewide_monthly": cfg.table_dir / "Step_3_4I_C_Nevada_Statewide_Monthly_Climatology.csv",
        "statewide_metrics": cfg.table_dir / "Step_3_4I_C_Nevada_Statewide_Before_After_Metrics.csv",
        "quantiles": cfg.table_dir / "Step_3_4I_C_Distribution_Quantiles_By_Station_Model.csv",
        "quantile_station": cfg.table_dir / "Step_3_4I_C_Quantile_Error_By_Station_Model.csv",
        "quantile_summary": cfg.table_dir / "Step_3_4I_C_Equal_Station_Quantile_Error_Summary.csv",
    }

    param_df.to_csv(paths["parameters"], index=False)
    corrected_long.to_csv(paths["daily_long"], index=False)
    corrected_wide.to_csv(paths["daily_wide"], index=False)
    daily_station_metrics.to_csv(paths["daily_by_station"], index=False)
    daily_model_summary.to_csv(paths["daily_summary"], index=False)
    pooled_summary.to_csv(paths["pooled_summary"], index=False)
    monthly_bias.to_csv(paths["monthly_bias"], index=False)
    bm_sensitivity.to_csv(paths["bm_sensitivity"], index=False)
    monthly_clim.to_csv(paths["clim_monthly"], index=False)
    clim_station_metrics.to_csv(paths["clim_by_station"], index=False)
    clim_model_summary.to_csv(paths["clim_summary"], index=False)
    statewide_monthly.to_csv(paths["statewide_monthly"], index=False)
    statewide_metrics.to_csv(paths["statewide_metrics"], index=False)
    quantile_table.to_csv(paths["quantiles"], index=False)
    quantile_station.to_csv(paths["quantile_station"], index=False)
    quantile_summary.to_csv(paths["quantile_summary"], index=False)

    plot_before_after_station_bars(
        daily_station_metrics,
        raw_col="raw_mean_bias_error_m_s",
        corrected_col="corrected_mean_bias_error_m_s",
        ylabel="Mean Bias Error (m/s)",
        title="MME Mean Bias Error Before and After Monthly Weibull Quantile Mapping",
        output_png=cfg.figure_dir / "Step_3_4I_B_MME_MBE_Before_After_Weibull_QM.png",
    )
    plot_before_after_station_bars(
        daily_station_metrics,
        raw_col="raw_rmse_m_s",
        corrected_col="corrected_rmse_m_s",
        ylabel="RMSE (m/s)",
        title="MME RMSE Before and After Monthly Weibull Quantile Mapping",
        output_png=cfg.figure_dir / "Step_3_4I_B_MME_RMSE_Before_After_Weibull_QM.png",
    )

    mme_state = statewide_monthly[statewide_monthly["model"] == "MME"].copy()
    plot_monthly_climatology_comparison(
        mme_state,
        cfg.figure_dir / "Step_3_4I_C_MME_Monthly_Climatology_Before_After_Weibull_QM.png",
        obs_col="observed_monthly_mean_m_s",
        series_cols={"Raw MME": "raw_monthly_mean_m_s", "Weibull-QM MME": "corrected_monthly_mean_m_s"},
        title="Nevada MME 80-m Monthly Climatology Before and After Weibull QM (1980–2014)",
    )

    write_step_log(
        cfg.log_dir,
        "Step_3_4I_B_C_Historical_Weibull_QM.txt",
        "STEPS 3.4I-B & 3.4I-C - HISTORICAL WEIBULL QM & VALIDATION",
        {"CLIMATOLOGICAL SUMMARY": clim_model_summary, "QUANTILE SUMMARY": quantile_summary},
    )
    update_methods_manifest(
        cfg.log_dir,
        "3.4I-B-C",
        {
            "Purpose": "Historical 1980-2014 80-m monthly Weibull quantile mapping and distributional validation",
            "Data_source": "HadISD + NEX-GDDP-CMIP6 (80 m)",
            "Period": "1980-2014",
            "Primary_output": paths["clim_summary"].name,
        },
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    args = parser.parse_args()
    run_historical_weibull_qm(load_config(args.config))


if __name__ == "__main__":
    main()

"""Stage 07 (Steps 3.4I-D-A + 3.4I-D-B + Notebook Cell 146): Out-of-sample temporal holdout validation.

Calibrates monthly Weibull QM strictly on `1980-1999` and validates out-of-sample on `2000-2014`:
  1. Writes temporal holdout station coverage tables (`Step_3_4I_D_A_*`).
  2. Writes 9-station holdout tables (`Step_3_4I_D_B_*`, Battle Mountain excluded).
  3. Writes the final 8-station Ely-removed manuscript outputs (`Weibull_QM_Rerun_8_Stations_Ely_Removed/*`).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nevada_wind_cmip6.config import PipelineConfig, load_config
from nevada_wind_cmip6.constants import (
    ALL_DATASETS,
    BATTLE_MOUNTAIN_ID,
    DESERT_ROCK_ID,
    ELY_STATION_ID,
)
from nevada_wind_cmip6.manifest import update_methods_manifest, write_step_log
from nevada_wind_cmip6.plotting import plot_monthly_climatology_comparison
from nevada_wind_cmip6.stats import compute_before_after_record, compute_quantile_evaluation
from nevada_wind_cmip6.weibull_qm import apply_station_month_weibull_qm, fit_station_month_weibull_table


def run_coverage_audit(df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """Audit station-year and station-month completeness across calibration and validation periods."""
    df_cov = df.copy()
    df_cov["period"] = "outside"
    cal_mask = df_cov["year"].between(cfg.calibration_start_year, cfg.calibration_end_year)
    val_mask = df_cov["year"].between(cfg.validation_start_year, cfg.validation_end_year)
    df_cov.loc[cal_mask, "period"] = f"calibration_{cfg.calibration_start_year}_{cfg.calibration_end_year}"
    df_cov.loc[val_mask, "period"] = f"validation_{cfg.validation_start_year}_{cfg.validation_end_year}"

    overall = (
        df_cov.groupby(["station_id", "station_name"], as_index=False)
        .agg(total_valid_days=("HadISD_80m_m_s", "count"), months_present=("month", "nunique"))
    )
    period_cov = (
        df_cov[df_cov["period"] != "outside"]
        .groupby(["station_id", "station_name", "period"], as_index=False)
        .agg(valid_days=("HadISD_80m_m_s", "count"), months_present=("month", "nunique"))
    )
    yearly_cov = (
        df_cov.groupby(["station_id", "station_name", "year"], as_index=False)
        .agg(valid_days=("HadISD_80m_m_s", "count"))
    )
    monthly_period = (
        df_cov[df_cov["period"] != "outside"]
        .groupby(["station_id", "station_name", "period", "month"], as_index=False)
        .agg(valid_days=("HadISD_80m_m_s", "count"))
    )

    overall.to_csv(cfg.table_dir / "Step_3_4I_D_A_Overall_Station_Coverage.csv", index=False)
    period_cov.to_csv(cfg.table_dir / "Step_3_4I_D_A_Calibration_Validation_Period_Coverage.csv", index=False)
    yearly_cov.to_csv(cfg.table_dir / "Step_3_4I_D_A_Yearly_Valid_Day_Coverage.csv", index=False)
    monthly_period.to_csv(cfg.table_dir / "Step_3_4I_D_A_Monthly_Coverage_By_Period.csv", index=False)

    piv = period_cov.pivot(
        index=["station_id", "station_name"], columns="period", values=["valid_days", "months_present"]
    )
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    decision_df = piv.reset_index().fillna(0)
    decision_df.to_csv(cfg.table_dir / "Step_3_4I_D_A_Temporal_Holdout_Coverage_Summary.csv", index=False)
    return decision_df


def _run_holdout_subset(
    df: pd.DataFrame,
    cfg: PipelineConfig,
    excluded_ids: set[str],
    cdf_eps: float,
    clip_lower: bool,
) -> dict[str, pd.DataFrame]:
    """Fit Weibull QM on calibration years only and evaluate strictly on independent validation years."""
    sub = df[~df["station_id"].isin(excluded_ids)].copy()
    cal_df = sub[sub["year"].between(cfg.calibration_start_year, cfg.calibration_end_year)].copy()
    val_df = sub[sub["year"].between(cfg.validation_start_year, cfg.validation_end_year)].copy()

    obs_col = "HadISD_80m_m_s"
    model_cols = {m: f"NEX_80m_m_s_{m}" for m in ALL_DATASETS}

    params = fit_station_month_weibull_table(cal_df, obs_col=obs_col, model_cols=model_cols)
    cal_corrected = apply_station_month_weibull_qm(
        cal_df,
        params,
        obs_col=obs_col,
        model_cols=model_cols,
        mode=cfg.weibull_mapping_mode,  # type: ignore[arg-type]
        cdf_eps=cdf_eps,
        clip_lower_bound=clip_lower,
        corrected_col_name="bias_corrected_80m_m_s",
    )
    val_corrected = apply_station_month_weibull_qm(
        val_df,
        params,
        obs_col=obs_col,
        model_cols=model_cols,
        mode=cfg.weibull_mapping_mode,  # type: ignore[arg-type]
        cdf_eps=cdf_eps,
        clip_lower_bound=clip_lower,
        corrected_col_name="bias_corrected_80m_m_s",
    )

    val_monthly = (
        val_corrected.groupby(["model", "station_id", "station_name", "month"], as_index=False)
        .agg(
            n_validation_days=(obs_col, "count"),
            observed_validation_mean_m_s=(obs_col, "mean"),
            raw_validation_mean_m_s=("raw_model_80m_m_s", "mean"),
            corrected_validation_mean_m_s=("bias_corrected_80m_m_s", "mean"),
        )
    )

    station_rows = []
    for (model, sid, sname), grp in val_monthly.groupby(["model", "station_id", "station_name"], sort=True):
        g = grp.sort_values("month")
        if len(g) != 12:
            raise ValueError(f"Expected 12 validation months for {sname} ({sid}), got {len(g)}.")
        rec = compute_before_after_record(
            g["observed_validation_mean_m_s"].to_numpy(),
            g["raw_validation_mean_m_s"].to_numpy(),
            g["corrected_validation_mean_m_s"].to_numpy(),
            monthly_std_names=True,
        )
        station_rows.append({"model": model, "station_id": sid, "station_name": sname, **rec})
    station_metrics = pd.DataFrame(station_rows)
    model_summary = station_metrics.groupby("model", as_index=False).mean(numeric_only=True)

    statewide_monthly = (
        val_monthly.groupby(["model", "month"], as_index=False)
        .agg(
            observed_validation_mean_m_s=("observed_validation_mean_m_s", "mean"),
            raw_validation_mean_m_s=("raw_validation_mean_m_s", "mean"),
            corrected_validation_mean_m_s=("corrected_validation_mean_m_s", "mean"),
        )
    )
    statewide_rows = []
    for model, grp in statewide_monthly.groupby("model", sort=True):
        g = grp.sort_values("month")
        rec = compute_before_after_record(
            g["observed_validation_mean_m_s"].to_numpy(),
            g["raw_validation_mean_m_s"].to_numpy(),
            g["corrected_validation_mean_m_s"].to_numpy(),
            monthly_std_names=True,
        )
        statewide_rows.append({"model": model, **rec})
    statewide_metrics = pd.DataFrame(statewide_rows)

    q_table, q_station, q_summary = compute_quantile_evaluation(
        val_corrected,
        obs_col=obs_col,
        raw_col="raw_model_80m_m_s",
        corrected_col="bias_corrected_80m_m_s",
        validation_prefix=True,
    )

    return {
        "params": params,
        "cal_corrected": cal_corrected,
        "val_corrected": val_corrected,
        "val_monthly": val_monthly,
        "station_metrics": station_metrics,
        "model_summary": model_summary,
        "statewide_monthly": statewide_monthly,
        "statewide_metrics": statewide_metrics,
        "q_table": q_table,
        "q_station": q_station,
        "q_summary": q_summary,
    }


def run_independent_holdout_validation(cfg: PipelineConfig) -> dict[str, Path]:
    """Execute coverage check, 9-station holdout (`Step 3.4I-D-B`), and final 8-station Ely-removed rerun."""
    cfg.ensure_dirs()
    in_path = cfg.resolve_input_file("Step_3_4I_A_HadISD_NEX_Three_Models_MME_80m_Daily_1980_2014.csv")
    df = pd.read_csv(in_path)
    df["station_id"] = df["station_id"].astype(str).str.strip()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    dt = pd.to_datetime(df["date"])
    df["year"] = dt.dt.year
    df["month"] = dt.dt.month

    run_coverage_audit(df, cfg)

    # 1. Step 3.4I-D-B (9 stations: Battle Mountain excluded; EPS=1e-12 upper clip)
    res_9 = _run_holdout_subset(
        df,
        cfg,
        excluded_ids={BATTLE_MOUNTAIN_ID},
        cdf_eps=1.0e-12 if cfg.weibull_mapping_mode == "cdf_clip" else cfg.weibull_cdf_eps,
        clip_lower=False,
    )

    sens_9 = res_9["station_metrics"].groupby("model", as_index=False).mean(numeric_only=True)
    sens_9["subset"] = "Primary_9_stations"
    sens_no_dr = (
        res_9["station_metrics"][res_9["station_metrics"]["station_id"] != DESERT_ROCK_ID]
        .groupby("model", as_index=False)
        .mean(numeric_only=True)
    )
    sens_no_dr["subset"] = "Exclude_Desert_Rock_8_stations"
    dr_sensitivity = pd.concat([sens_9, sens_no_dr], ignore_index=True)

    res_9["params"].to_csv(cfg.table_dir / "Step_3_4I_D_B_Calibration_1980_1999_Weibull_Parameters.csv", index=False)
    res_9["val_corrected"].to_csv(cfg.table_dir / "Step_3_4I_D_B_Independent_Validation_Daily_2000_2014.csv", index=False)
    val_monthly_9_path = cfg.table_dir / "Step_3_4I_D_B_Independent_Validation_Monthly_Climatology.csv"
    res_9["val_monthly"].to_csv(val_monthly_9_path, index=False)
    res_9["station_metrics"].to_csv(cfg.table_dir / "Step_3_4I_D_B_Independent_Validation_By_Station.csv", index=False)
    summary_9_path = cfg.table_dir / "Step_3_4I_D_B_Independent_Validation_Equal_Station_Model_Summary.csv"
    res_9["model_summary"].to_csv(summary_9_path, index=False)
    res_9["statewide_monthly"].to_csv(cfg.table_dir / "Step_3_4I_D_B_Nevada_9_Station_Validation_Monthly_Climatology.csv", index=False)
    res_9["statewide_metrics"].to_csv(cfg.table_dir / "Step_3_4I_D_B_Nevada_9_Station_Independent_Validation_Metrics.csv", index=False)
    res_9["q_table"].to_csv(cfg.table_dir / "Step_3_4I_D_B_Independent_Validation_Distribution_Quantiles.csv", index=False)
    res_9["q_station"].to_csv(cfg.table_dir / "Step_3_4I_D_B_Independent_Validation_Quantile_Error_By_Station.csv", index=False)
    res_9["q_summary"].to_csv(cfg.table_dir / "Step_3_4I_D_B_Independent_Validation_Quantile_Model_Summary.csv", index=False)
    dr_sensitivity.to_csv(cfg.table_dir / "Step_3_4I_D_B_Desert_Rock_Coverage_Sensitivity.csv", index=False)

    mme_9 = res_9["statewide_monthly"][res_9["statewide_monthly"]["model"] == "MME"].copy()
    plot_monthly_climatology_comparison(
        mme_9,
        cfg.figure_dir / "Step_3_4I_D_B_Independent_Validation_MME_Monthly_Climatology.png",
        obs_col="observed_validation_mean_m_s",
        series_cols={"Raw MME": "raw_validation_mean_m_s", "Weibull-QM MME": "corrected_validation_mean_m_s"},
        title="Nevada Independent Validation (2000–2014) MME 80-m Climatology",
    )

    # 2. Final Manuscript 8-Station Rerun (Cell 146: Battle Mountain + Ely excluded; EPS=1e-10)
    rerun_dir = cfg.table_dir / "Weibull_QM_Rerun_8_Stations_Ely_Removed"
    rerun_dir.mkdir(parents=True, exist_ok=True)
    excluded_final = set(cfg.holdout_excluded_station_ids) | {BATTLE_MOUNTAIN_ID, ELY_STATION_ID}

    df[df["station_id"].isin(excluded_final)].to_csv(
        rerun_dir / "00_Excluded_Station_Records.csv", index=False
    )

    res_8 = _run_holdout_subset(
        df,
        cfg,
        excluded_ids=excluded_final,
        cdf_eps=cfg.weibull_cdf_eps,
        clip_lower=True,
    )

    monthly_bias_8 = res_8["val_monthly"].copy()
    monthly_bias_8["raw_bias_m_s"] = (
        monthly_bias_8["raw_validation_mean_m_s"] - monthly_bias_8["observed_validation_mean_m_s"]
    )
    monthly_bias_8["corrected_bias_m_s"] = (
        monthly_bias_8["corrected_validation_mean_m_s"] - monthly_bias_8["observed_validation_mean_m_s"]
    )

    params_8_path = rerun_dir / "01_Calibration_1980_1999_Monthly_Weibull_Parameters.csv"
    cal_8_path = rerun_dir / "02_Calibration_Daily_Corrected_1980_1999.csv"
    val_8_path = rerun_dir / "03_Independent_Validation_Daily_Corrected_2000_2014.csv"
    metrics_8_path = rerun_dir / "04_Independent_Validation_Metrics_By_Station_Model.csv"
    clim_8_path = rerun_dir / "05_Independent_Validation_Monthly_Climatology.csv"
    bias_8_path = rerun_dir / "06_Monthly_Bias_Before_After.csv"
    xlsx_8_path = rerun_dir / "Weibull_QM_All_Results_8_Stations.xlsx"

    res_8["params"].to_csv(params_8_path, index=False)
    res_8["cal_corrected"].to_csv(cal_8_path, index=False)
    res_8["val_corrected"].to_csv(val_8_path, index=False)
    res_8["station_metrics"].to_csv(metrics_8_path, index=False)
    res_8["val_monthly"].to_csv(clim_8_path, index=False)
    monthly_bias_8.to_csv(bias_8_path, index=False)

    retained_stations_df = (
        res_8["val_monthly"][["station_id", "station_name"]]
        .drop_duplicates()
        .sort_values("station_id")
        .reset_index(drop=True)
    )
    with pd.ExcelWriter(xlsx_8_path) as writer:
        res_8["params"].to_excel(writer, sheet_name="Weibull parameters", index=False)
        res_8["station_metrics"].to_excel(writer, sheet_name="Validation metrics", index=False)
        res_8["val_monthly"].to_excel(writer, sheet_name="Monthly climatology", index=False)
        monthly_bias_8.to_excel(writer, sheet_name="Monthly bias", index=False)
        retained_stations_df.to_excel(writer, sheet_name="Retained stations", index=False)

    # Per-station 2x2 monthly validation panels (Cell 146)
    for _, st_row in retained_stations_df.iterrows():
        sid = str(st_row["station_id"])
        sname = str(st_row["station_name"])
        st_clim = res_8["val_monthly"][res_8["val_monthly"]["station_id"] == sid]
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), sharex=True, sharey=True)
        for ax, model in zip(axes.flat, ALL_DATASETS):
            mdata = st_clim[st_clim["model"] == model].sort_values("month")
            ax.plot(mdata["month"], mdata["observed_validation_mean_m_s"], "k-o", markersize=4, label="Observed")
            ax.plot(mdata["month"], mdata["raw_validation_mean_m_s"], "--s", markersize=4, label="Raw NEX")
            ax.plot(mdata["month"], mdata["corrected_validation_mean_m_s"], "-^", markersize=4, label="Weibull-QM corrected")
            ax.set_title(model, fontsize=11, fontweight="bold")
            ax.set_xticks(range(1, 13))
            ax.grid(alpha=0.25)
        axes[0, 0].legend(fontsize=8.5)
        fig.suptitle(f"{sname}: Independent Validation (2000–2014)", fontsize=13, fontweight="bold")
        fig.tight_layout()
        safe_name = re.sub(r"[^A-Za-z0-9]+", "_", sname).strip("_")
        fig.savefig(rerun_dir / f"Figure_Monthly_{safe_name}.png", dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(rerun_dir / f"Figure_Monthly_{safe_name}.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)

    write_step_log(
        cfg.log_dir,
        "Step_3_4I_D_Independent_Holdout_Validation.txt",
        "STEP 3.4I-D & 8-STATION FINAL HOLDOUT VALIDATION",
        {
            "8-STATION EQUAL-WEIGHT SUMMARY": res_8["model_summary"],
            "9-STATION LEGACY SUMMARY": res_9["model_summary"],
        },
    )
    update_methods_manifest(
        cfg.log_dir,
        "3.4I-D-B",
        {
            "Purpose": "Independent temporal holdout validation (1980-1999 cal, 2000-2014 val) of 80-m Weibull QM",
            "Validation_stations": f"{len(retained_stations_df)} final (Battle Mountain & Ely excluded)",
            "Primary_output": str(xlsx_8_path.relative_to(cfg.project_dir)),
        },
    )
    return {
        "val_monthly_9": val_monthly_9_path,
        "val_monthly_8": clim_8_path,
        "results_8_xlsx": xlsx_8_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    args = parser.parse_args()
    run_independent_holdout_validation(load_config(args.config))


if __name__ == "__main__":
    main()

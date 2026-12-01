"""Stage 04 (Steps 3.4D + 3.4F-B + 3.4G + 3.4H): Pair HadISD & NEX 10-m wind and run raw validation.

Consolidates four verbose Colab scripts (~6,025 lines) into a single deterministic pipeline step
producing identical paired databases, 3-model MME daily series, and daily/monthly validation CSVs.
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
from nevada_wind_cmip6.constants import ALL_DATASETS
from nevada_wind_cmip6.manifest import update_methods_manifest, write_step_log
from nevada_wind_cmip6.plotting import plot_monthly_climatology_comparison
from nevada_wind_cmip6.shear import haversine_km
from nevada_wind_cmip6.stats import compute_raw_climatology_metrics, compute_raw_daily_metrics


RAW_MODEL_CSVS = {
    "CanESM5": "Step_3_4C_CanESM5_Daily_sfcWind_10_Nevada_Stations_1980_2014.csv",
    "GFDL-ESM4": "Step_3_4C_GFDL_ESM4_Daily_sfcWind_10_Nevada_Stations_1980_2014.csv",
    "BCC-CSM2-MR": "Step_3_4F_A_BCC_CSM2_MR_Daily_sfcWind_10_Nevada_Stations_1980_2014.csv",
}


def pair_and_validate_10m(cfg: PipelineConfig) -> dict[str, Path]:
    """Pair HadISD daily 10-m observations with 3 GCMs + MME and compute raw daily/monthly skill."""
    cfg.ensure_dirs()
    obs_path = cfg.resolve_input_file("Step_3_4B_HadISD_All10_Daily_QC_1980_2014.csv")
    obs = pd.read_csv(obs_path)
    obs["date"] = pd.to_datetime(obs["date"]).dt.strftime("%Y-%m-%d")
    obs["station_id"] = obs["station_id"].astype(str).str.strip()
    obs["qc_pass_primary_8obs"] = obs["qc_pass_primary_8obs"].astype(str).str.lower().isin(("true", "1", "yes"))

    paired_by_model: dict[str, pd.DataFrame] = {}
    pixel_meta_rows: list[pd.DataFrame] = []

    for model_name in cfg.models:
        nex_csv = cfg.resolve_input_file(RAW_MODEL_CSVS[model_name])
        nex = pd.read_csv(nex_csv)
        nex["date"] = pd.to_datetime(nex["date"]).dt.strftime("%Y-%m-%d")
        nex["station_id"] = nex["station_id"].astype(str).str.strip()
        for col in ("nex_pixel_latitude", "nex_pixel_longitude", "nex_sfcWind_m_s"):
            nex[col] = pd.to_numeric(nex[col], errors="coerce")

        if nex.duplicated(subset=["station_id", "date"]).any():
            raise ValueError(f"Duplicate station-date records in {nex_csv}")

        merge_cols = ["station_id", "date", "model", "nex_pixel_latitude", "nex_pixel_longitude", "nex_sfcWind_m_s"]
        if "nex_image_id" in nex.columns:
            merge_cols.append("nex_image_id")

        paired = obs.merge(nex[merge_cols], on=["station_id", "date"], how="inner", validate="one_to_one")
        paired["valid_pair"] = paired["qc_pass_primary_8obs"] & paired["nex_sfcWind_m_s"].notna()
        paired["raw_bias_m_s"] = paired["nex_sfcWind_m_s"] - paired["wind_speed_qc_daily_mean_m_s"]
        paired_by_model[model_name] = paired

        px = (
            paired.groupby(["station_id", "station_name", "latitude", "longitude"], as_index=False)
            .agg(
                nex_pixel_latitude=("nex_pixel_latitude", "first"),
                nex_pixel_longitude=("nex_pixel_longitude", "first"),
            )
        )
        px["model"] = model_name
        px["station_to_pixel_center_km"] = haversine_km(
            px["latitude"].to_numpy(),
            px["longitude"].to_numpy(),
            px["nex_pixel_latitude"].to_numpy(),
            px["nex_pixel_longitude"].to_numpy(),
        )
        pixel_meta_rows.append(px)

    # Save legacy Step 3.4D & Step 3.4F-B paired tables
    two_model_path = cfg.table_dir / "Step_3_4D_MASTER_HadISD_NEX_Daily_Paired_Both_Models_1980_2014.csv"
    pd.concat([paired_by_model["CanESM5"], paired_by_model["GFDL-ESM4"]], ignore_index=True).to_csv(
        two_model_path, index=False
    )

    bcc_paired_path = cfg.table_dir / "Step_3_4F_B_BCC_CSM2_MR_HadISD_NEX_Daily_Paired_1980_2014.csv"
    paired_by_model["BCC-CSM2-MR"].to_csv(bcc_paired_path, index=False)

    grid_meta_path = cfg.table_dir / "Step_3_4D_Nevada_Station_to_NEX_Grid_Cell_Metadata.csv"
    pd.concat(pixel_meta_rows, ignore_index=True).to_csv(grid_meta_path, index=False)

    # Step 3.4G: Filter to valid QC station-days and construct 3-model MME
    valid_long = pd.concat(
        [
            df.loc[
                df["valid_pair"],
                ["station_id", "station_name", "date", "wind_speed_qc_daily_mean_m_s", "model", "nex_sfcWind_m_s"],
            ]
            for df in paired_by_model.values()
        ],
        ignore_index=True,
    )

    wide = valid_long.pivot(
        index=["station_id", "station_name", "date", "wind_speed_qc_daily_mean_m_s"],
        columns="model",
        values="nex_sfcWind_m_s",
    ).reset_index()
    wide.columns.name = None

    for m in cfg.models:
        if wide[m].isna().any():
            raise ValueError(f"Missing {m} values after wide pivot in Step 3.4G.")

    wide["MME"] = wide[list(cfg.models)].mean(axis=1)
    mme_daily_path = cfg.table_dir / "Step_3_4G_Three_Model_MME_Daily_HadISD_Paired_1980_2014.csv"
    wide.to_csv(mme_daily_path, index=False)

    mme_long = wide[["station_id", "station_name", "date", "wind_speed_qc_daily_mean_m_s", "MME"]].rename(
        columns={"MME": "nex_sfcWind_m_s"}
    )
    mme_long["model"] = "MME"
    all_four = pd.concat([valid_long, mme_long], ignore_index=True)
    all_four["month"] = pd.to_datetime(all_four["date"]).dt.month

    station_rows = []
    for (model, sid, sname), grp in all_four.groupby(["model", "station_id", "station_name"], sort=True):
        m = compute_raw_daily_metrics(
            grp["wind_speed_qc_daily_mean_m_s"].to_numpy(), grp["nex_sfcWind_m_s"].to_numpy()
        )
        station_rows.append({"model": model, "station_id": sid, "station_name": sname, **m})
    station_metrics = pd.DataFrame(station_rows)

    model_summary = (
        station_metrics.groupby("model", as_index=False)
        .mean(numeric_only=True)
    )

    pooled_rows = []
    for model, grp in all_four.groupby("model", sort=True):
        m = compute_raw_daily_metrics(
            grp["wind_speed_qc_daily_mean_m_s"].to_numpy(), grp["nex_sfcWind_m_s"].to_numpy()
        )
        pooled_rows.append({"model": model, **m})
    pooled_summary = pd.DataFrame(pooled_rows)

    monthly_rows = []
    for (model, month), grp in all_four.groupby(["model", "month"], sort=True):
        m = compute_raw_daily_metrics(
            grp["wind_speed_qc_daily_mean_m_s"].to_numpy(), grp["nex_sfcWind_m_s"].to_numpy()
        )
        monthly_rows.append({"model": model, "month": int(month), **m})
    monthly_metrics = pd.DataFrame(monthly_rows)

    station_metrics_path = cfg.table_dir / "Step_3_4G_Raw_Validation_Three_Models_and_MME_By_Station.csv"
    model_summary_path = cfg.table_dir / "Step_3_4G_Raw_Validation_Three_Models_and_MME_Model_Summary.csv"
    pooled_summary_path = cfg.table_dir / "Step_3_4G_Raw_Validation_Three_Models_and_MME_Pooled_Summary.csv"
    monthly_metrics_path = cfg.table_dir / "Step_3_4G_Raw_Validation_Three_Models_and_MME_Monthly_Metrics.csv"

    station_metrics.to_csv(station_metrics_path, index=False)
    model_summary.to_csv(model_summary_path, index=False)
    pooled_summary.to_csv(pooled_summary_path, index=False)
    monthly_metrics.to_csv(monthly_metrics_path, index=False)

    # Step 3.4H: 12-Month Climatological Validation
    wide["month"] = pd.to_datetime(wide["date"]).dt.month
    clim_cols = ["wind_speed_qc_daily_mean_m_s", *ALL_DATASETS]
    monthly_clim = wide.groupby(["station_id", "station_name", "month"], as_index=False)[clim_cols].mean()

    clim_station_rows = []
    for (sid, sname), grp in monthly_clim.groupby(["station_id", "station_name"], sort=True):
        g = grp.sort_values("month")
        obs_12 = g["wind_speed_qc_daily_mean_m_s"].to_numpy()
        for model in ALL_DATASETS:
            cm = compute_raw_climatology_metrics(obs_12, g[model].to_numpy())
            clim_station_rows.append({"model": model, "station_id": sid, "station_name": sname, **cm})
    clim_station_df = pd.DataFrame(clim_station_rows)
    clim_summary_df = clim_station_df.groupby("model", as_index=False).mean(numeric_only=True)

    statewide_clim = monthly_clim.groupby("month", as_index=False)[clim_cols].mean()
    statewide_rows = []
    obs_state = statewide_clim.sort_values("month")["wind_speed_qc_daily_mean_m_s"].to_numpy()
    for model in ALL_DATASETS:
        cm = compute_raw_climatology_metrics(obs_state, statewide_clim.sort_values("month")[model].to_numpy())
        statewide_rows.append({"model": model, **cm})
    statewide_metrics_df = pd.DataFrame(statewide_rows)

    clim_by_station_path = cfg.table_dir / "Step_3_4H_Monthly_Climatology_By_Station_1980_2014.csv"
    clim_val_station_path = cfg.table_dir / "Step_3_4H_Monthly_Climatology_Validation_By_Station.csv"
    clim_summary_path = cfg.table_dir / "Step_3_4H_Monthly_Climatology_Model_Summary.csv"
    statewide_clim_path = cfg.table_dir / "Step_3_4H_Nevada_Equal_Station_Monthly_Climatology.csv"
    statewide_metrics_path = cfg.table_dir / "Step_3_4H_Nevada_Statewide_Seasonal_Cycle_Metrics.csv"
    clim_fig_path = cfg.figure_dir / "Step_3_4H_Nevada_Monthly_Wind_Climatology_1980_2014.png"

    monthly_clim.to_csv(clim_by_station_path, index=False)
    clim_station_df.to_csv(clim_val_station_path, index=False)
    clim_summary_df.to_csv(clim_summary_path, index=False)
    statewide_clim.to_csv(statewide_clim_path, index=False)
    statewide_metrics_df.to_csv(statewide_metrics_path, index=False)

    plot_monthly_climatology_comparison(
        statewide_clim,
        clim_fig_path,
        obs_col="wind_speed_qc_daily_mean_m_s",
        series_cols={m: m for m in ALL_DATASETS},
        title="Nevada Equal-Station Monthly 10-m Wind Climatology (1980–2014)",
    )

    write_step_log(
        cfg.log_dir,
        "Step_3_4G_3_4H_Raw_10m_Validation.txt",
        "STEPS 3.4D-3.4H - RAW 10-m PAIRING AND VALIDATION",
        {"DAILY EQUAL-STATION SUMMARY": model_summary, "CLIMATOLOGICAL SUMMARY": clim_summary_df},
    )
    update_methods_manifest(
        cfg.log_dir,
        "3.4G-H",
        {
            "Purpose": "Pair HadISD with CanESM5, GFDL-ESM4, BCC-CSM2-MR and validate 3-model MME at 10 m",
            "Data_source": "HadISD + NASA/GDDP-CMIP6",
            "Period": "1980-2014",
            "Primary_output": mme_daily_path.name,
        },
    )
    return {
        "two_model_paired": two_model_path,
        "bcc_paired": bcc_paired_path,
        "mme_daily_10m": mme_daily_path,
        "clim_summary": clim_summary_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    args = parser.parse_args()
    pair_and_validate_10m(load_config(args.config))


if __name__ == "__main__":
    main()
